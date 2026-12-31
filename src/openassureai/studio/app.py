"""Local, single-user Studio over models registered in trusted Python code.

One user and no sign-in: Studio opens from a private link. Accounts, tenants, reviews, approvals and signed
evidence belong to the commercial package. Bind to loopback only.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
from importlib.resources import files
import logging
import re
import os
import secrets
import socket
import sqlite3
import sys
import threading
import time
import webbrowser

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..binding import TabularBinding
from ..views import CSS
from .decisions import Decisions, install_decisions
from .web import Counterfactual, Explain, Global, Metrics, _Boundary
from .workspace import install_workspace

LOG = logging.getLogger("openassure.studio")
_POLICY = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
           "img-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")


@dataclass(frozen=True)
class LocalUser:
    tenant: str = "local"
    principal: str = "analyst"
    scopes: frozenset = frozenset({"read", "explain", "ingest"})


def install_assets(app, *, local=False):
    """Serve the Studio page, script and stylesheet. A local Studio has no sign-in form."""
    def add(route, name, media):
        def asset():
            content = files("openassureai.studio").joinpath("ui", name).read_bytes()
            if local and name == "studio.html":
                content = content.replace(b"<title>", b'<meta name="openassure-local" content="yes"><title>', 1)
                content = content.replace(b'<section id="login"', b'<section hidden id="login"', 1)
            return Response(content, media_type=media, headers={"Content-Security-Policy": _POLICY})
        app.get(route, include_in_schema=False)(asset)
    add("/studio", "studio.html", "text/html")
    add("/studio/main.js", "studio.js", "application/javascript")
    add("/studio/decisions.js", "decisions.js", "application/javascript")
    add("/studio/main.css", "studio.css", "text/css")

    def plots():
        return Response(CSS, media_type="text/css", headers={"Content-Security-Policy": _POLICY})
    app.get("/studio/plots.css", include_in_schema=False)(plots)


def create_studio(models=(), *, token, decisions=None, change=(), studio_path=None, max_body=1024*1024, max_inflight=16):
    """Build the app. `models` is an iterable of trusted TabularBinding objects.

    Pass `decisions`, made with `explore_all`, to list the cases and open each one.
    Pass `studio_path` to keep saved cases and datasets in a private SQLite file.
    """
    models = list(models)
    registry = {}
    for model in models:
        if not isinstance(model, TabularBinding):
            raise TypeError("Expected TabularBinding")
        if (model.model_id, model.version) in registry:
            raise ValueError("Duplicate model version")
        registry[model.model_id, model.version] = model
    if not isinstance(token, str) or not 32 <= len(token) <= 512 or not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", token):
        raise ValueError("Use a randomly generated ASCII bearer secret of 32–512 characters")
    if decisions is not None:
        decisions = Decisions(decisions, models, change)
        if not registry:
            # The other tools can then use the same model.
            registry[decisions.form.model_id, decisions.form.version] = decisions.form
            decisions.covered.append([decisions.form.model_id, decisions.form.version])
    elif change:
        raise ValueError("change needs decisions")
    expected = hashlib.sha256(token.encode()).digest()
    user = LocalUser()
    app = FastAPI(title="OpenAssure AI Studio", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(_Boundary, metrics=Metrics(), max_body=max_body, max_inflight=max_inflight)

    def signed_in(request: Request):
        header = request.headers.get("authorization") or ""
        supplied = hashlib.sha256(header[7:].encode()).digest()
        if not header.startswith("Bearer ") or not hmac.compare_digest(supplied, expected):
            raise HTTPException(401, "authentication_required", headers={"WWW-Authenticate": "Bearer"})
        return user

    access = Depends(signed_in)

    def error(request, code, key, headers=None):
        return JSONResponse({"error": key, "request_id": request.state.request_id}, status_code=code, headers=headers)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc):
        return error(request, exc.status_code, exc.detail if isinstance(exc.detail, str) else "request_failed", exc.headers)

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(ValueError)
    async def invalid(request: Request, exc):
        return error(request, 422, "invalid_request")

    @app.exception_handler(sqlite3.Error)
    async def storage(request: Request, exc):
        return error(request, 503, "storage_unavailable")

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc):
        return error(request, 500, "execution_failed")

    def binding(tenant, model_id, version):
        try:
            return registry[model_id, version]
        except KeyError:
            raise HTTPException(404, "not_found") from None

    def log(p, operation, subject):
        LOG.info("%s %s", operation, subject)

    @app.get("/health/live")
    def live():
        return {"status": "live"}

    @app.get("/v1/control/overview")
    def overview(p=access):
        return {"edition": "community", "tenant": p.tenant, "principal": p.principal, "scopes": sorted(p.scopes),
                "models": [m.describe() for _, m in sorted(registry.items())],
                **({"decisions": decisions.describe()} if decisions else {})}

    @app.post("/v1/models/{model_id}/{version}/explain")
    def explain(model_id: str, version: str, body: Explain, request: Request, p=access):
        return binding(p.tenant, model_id, version).explain(**body.model_dump(), report_id=request.state.request_id)

    @app.post("/v1/models/{model_id}/{version}/global")
    def importance(model_id: str, version: str, body: Global, p=access):
        return binding(p.tenant, model_id, version).global_(**body.model_dump())

    @app.post("/v1/models/{model_id}/{version}/counterfactual")
    def counterfactual(model_id: str, version: str, body: Counterfactual, p=access):
        return binding(p.tenant, model_id, version).counterfactual(**body.model_dump())

    install_workspace(app, binding, log, studio_path, access, access, access)
    if decisions:
        install_decisions(app, decisions, access)
    install_assets(app, local=True)
    return app


def _open_when_ready(port, link):
    """Open the browser once Studio answers. A computer without a screen has only the printed link."""
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return
    for _ in range(300):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
        except OSError:
            time.sleep(.1)
        else:
            webbrowser.open(link)
            return


def serve_studio(models=(), *, decisions=None, change=(), port=8000, token=None, studio_path=None, open_browser=True):
    """Run Studio on this computer only and open it in the browser.

    It also prints the link. Only the link opens Studio, so other people on the same computer cannot see your data.

    Args:
        models: :class:`TabularBinding` objects, for the pages under **More tools**.
        decisions: The cases to list, from :func:`explore_all` with a ``limit``.
        change: The columns that can really change, for "What would flip the decision?".
        port: The port on this computer.
        token: The secret at the end of the link. Without it, a new one is made at each start.
        studio_path: A file that keeps saved work. Without it, nothing is saved.
        open_browser: Whether to open the browser. The link is printed either way.
    """
    import uvicorn
    token = token or secrets.token_urlsafe(32)
    app = create_studio(models, token=token, decisions=decisions, change=change, studio_path=studio_path)
    link = f"http://127.0.0.1:{port}/studio#{token}"
    print(f"OpenAssure AI Studio: {link}", flush=True)
    if open_browser:
        threading.Thread(target=_open_when_ready, args=(port, link), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)
