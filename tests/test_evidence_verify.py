"""Evidence signed by the commercial package verifies with only the open package."""
import json
from pathlib import Path

import pytest

pytest.importorskip("cryptography")
from openassureai import evidence

DATA = Path(__file__).with_name("data")


@pytest.fixture
def signed():
    record = json.loads((DATA / "signed_evidence.json").read_text(encoding="utf-8"))
    return record["bundle"], {record["key_id"]: record["public_key"].encode()}, record["checked_at"]


def test_verifies(signed):
    bundle, keys, now = signed
    assert evidence.verify_bundle(bundle, trusted_keys=keys, now=now)["manifest"]["gate_allowed"] is True


def test_tampering_rejected(signed):
    bundle, keys, now = signed
    bundle["manifest"]["model_version"] = "other"
    with pytest.raises(evidence.EvidenceBundleError):
        evidence.verify_bundle(bundle, trusted_keys=keys, now=now)


def test_unknown_signer_rejected(signed):
    bundle, _, now = signed
    with pytest.raises(evidence.EvidenceBundleError, match="Untrusted signer"):
        evidence.verify_bundle(bundle, trusted_keys={}, now=now)


def test_signing_not_in_open_package():
    assert not hasattr(evidence, "EvidenceSigner") and not hasattr(evidence, "sign_bundle")


def test_open_package_never_imports_enterprise():
    root = Path(evidence.__file__).parent
    assert not [p for p in root.rglob("*.py") if "openassureai_enterprise" in p.read_text(encoding="utf-8")]
