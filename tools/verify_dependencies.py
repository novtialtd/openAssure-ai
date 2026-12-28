"""Audit an isolated CPU build. Usage: python tools/verify_dependencies.py torch.json audit.json"""

import base64
import hashlib
from html.parser import HTMLParser
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit, unquote, urljoin

from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version
import requests

INDEX = "https://download.pytorch.org/whl/cpu/torch/"
HOSTS = {"download.pytorch.org", "download-r2.pytorch.org"}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.entries = set()

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            link = urlsplit(urljoin(INDEX, dict(attrs).get("href", "")))
            if link.scheme == "https" and link.netloc in HOSTS:
                self.entries.add((unquote(link.path), link.fragment))


def check(report, output):
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    versions = {}
    for dist in metadata.distributions():
        name = canonicalize_name(dist.name)
        if name in versions and versions[name] != dist.version:
            raise ValueError(f"Conflicting installed versions for {name}")
        versions[name] = dist.version
    if "pillow" in versions or "openassureai" not in versions:
        raise ValueError(
            "Expected a fresh OpenAssure reference environment without Pillow"
        )
    (record,) = [
        r
        for r in json.loads(report.read_bytes())["install"]
        if r["metadata"]["name"] == "torch"
    ]
    info = record["download_info"]
    url = urlsplit(info["url"])
    path = unquote(url.path)
    name, version, _, _ = parse_wheel_filename(Path(path).name)
    sha = info["archive_info"]["hashes"]["sha256"]
    if (
        url.scheme != "https"
        or url.netloc not in HOSTS
        or name != "torch"
        or version.local != "cpu"
        or version != Version(versions["torch"])
        or path != "/whl/cpu/" + Path(path).name
    ):
        raise ValueError("Expected the official CPU build and matching pip report")
    links = Links()
    response = requests.get(INDEX, timeout=45, allow_redirects=False)
    response.raise_for_status()
    links.feed(response.text)
    if (path, "sha256=" + sha) not in links.entries:
        raise ValueError("CPU digest absent from official index")
    count = 0
    for entry in metadata.distribution("torch").files or []:
        if not entry.hash and str(entry).endswith((".pyc", ".dist-info/RECORD")):
            continue
        if not entry.hash or entry.hash.mode != "sha256":
            raise ValueError(f"Missing hash for {entry}")
        h = hashlib.sha256()
        with entry.locate().open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                h.update(block)
        if (
            base64.urlsafe_b64encode(h.digest()).decode().rstrip("=")
            != entry.hash.value
        ):
            raise ValueError(f"RECORD mismatch for {entry}")
        count += 1
    if not count:
        raise ValueError("Missing RECORD")
    pins = dict(versions)
    pins.pop("openassureai")
    pins["torch"] = version.public
    with tempfile.TemporaryDirectory() as tmp:
        req = Path(tmp, "pins.txt")
        req.write_text("".join(f"{k}=={v}\n" for k, v in sorted(pins.items())))
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip_audit",
                "--disable-pip",
                "--no-deps",
                "-r",
                str(req),
                "-f",
                "json",
            ],
            stdout=subprocess.PIPE,
            timeout=600,
        )
        rows = json.loads(proc.stdout)["dependencies"]
    checked = {
        canonicalize_name(r["name"]): r["version"]
        for r in rows
        if r.get("vulns") == [] and not r.get("skip_reason")
    }
    passed = not proc.returncode and checked == pins and len(rows) == len(pins)
    output.write_text(
        json.dumps(
            dict(
                passed=passed,
                versions=versions,
                torch_index=INDEX,
                wheel=path,
                sha256=sha,
                verified_records=count,
                torch_upstream=version.public,
                third_party=len(pins),
                clean_lookups=len(checked),
                findings=[
                    r for r in rows if r.get("vulns") != [] or r.get("skip_reason")
                ],
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    if not passed:
        for r in rows:
            if r.get("vulns") != [] or r.get("skip_reason"):
                print(r["name"], r.get("version"), [v["id"] for v in r.get("vulns", [])] or r.get("skip_reason"))
        raise SystemExit("Failed or incomplete dependency check")
    print(f"PASS {len(checked)} lookups and {count} Torch hashes")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
