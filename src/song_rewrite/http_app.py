from __future__ import annotations

import os
from pathlib import Path

from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response

from .oauth import LocalOAuthProvider
from .paths import PROJECT_ROOT, load_dotenv
from .publish import mime_for, resolve_published_file, verify_artifact_signature
from .server import create_server
from .session import SessionError

load_dotenv()


def _public_url() -> str:
    return (os.environ.get("SONG_REWRITE_PUBLIC_URL") or "").rstrip("/")


def _oauth_password() -> str:
    password = (os.environ.get("SONG_REWRITE_OAUTH_PASSWORD") or "").strip()
    if len(password) < 8:
        raise RuntimeError("SONG_REWRITE_OAUTH_PASSWORD must be at least 8 characters.")
    return password


async def health(_: Request) -> Response:
    return JSONResponse({"ok": True, "service": "song-rewrite", "auth": "oauth"})


async def download_artifact(request: Request) -> Response:
    session_id = request.path_params["session_id"]
    signature = request.path_params["signature"]
    name = request.path_params["name"]
    if not verify_artifact_signature(session_id, name, signature):
        return PlainTextResponse("forbidden", status_code=403)
    try:
        path = resolve_published_file(session_id, name)
    except SessionError as exc:
        return PlainTextResponse(str(exc), status_code=404)
    return FileResponse(path, media_type=mime_for(name), filename=name)


def build_app():
    public_url = _public_url()
    if not public_url:
        raise RuntimeError("SONG_REWRITE_PUBLIC_URL is required for HTTP mode.")
    provider = LocalOAuthProvider(
        public_url=public_url,
        password=_oauth_password(),
        mcp_path="/mcp",
        state_db_path=Path(os.environ.get("SONG_REWRITE_OAUTH_STATE_DB", PROJECT_ROOT / "local" / "oauth_state.sqlite")),
    )
    mcp = create_server(provider)
    mcp.custom_route("/health", methods=["GET"])(health)
    mcp.custom_route("/files/{session_id}/{signature}/{name}", methods=["GET"])(download_artifact)
    # OAuth already authenticates MCP calls. ChatGPT and browsers need the public host.
    transport_security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    return mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        transport_security=transport_security,
        host="127.0.0.1",
    )


def main() -> None:
    import uvicorn

    os.environ.setdefault("SONG_REWRITE_REMOTE", "1")
    host = os.environ.get("SONG_REWRITE_HOST", "127.0.0.1")
    port = int(os.environ.get("SONG_REWRITE_PORT", "8770"))
    uvicorn.run(build_app(), host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
