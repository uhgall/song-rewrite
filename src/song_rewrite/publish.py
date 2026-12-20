from __future__ import annotations

import hashlib
import hmac
import mimetypes
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .paths import PROJECT_ROOT, SESSIONS_DIR
from .session import Session, SessionError, load_session

SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
TEXT_SUFFIXES = {".json", ".musicxml", ".xml", ".txt", ".mid"}
PUBLIC_SUFFIXES = {".json", ".musicxml", ".xml", ".txt", ".mid", ".wav", ".midi"}
KEY_PATH = Path(os.environ.get("SONG_REWRITE_SIGNING_KEY_FILE", PROJECT_ROOT / "local" / "signing.key"))


def public_base_url() -> str | None:
    value = (os.environ.get("SONG_REWRITE_PUBLIC_URL") or "").strip().rstrip("/")
    return value or None


def remote_mode() -> bool:
    return os.environ.get("SONG_REWRITE_REMOTE", "").strip() in {"1", "true", "yes"}


def signing_key() -> bytes:
    KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not KEY_PATH.exists():
        KEY_PATH.write_bytes(os.urandom(32))
        KEY_PATH.chmod(0o600)
    return KEY_PATH.read_bytes()


def artifact_signature(session_id: str, name: str) -> str:
    payload = f"{session_id}/{name}".encode("utf-8")
    return hmac.new(signing_key(), payload, hashlib.sha256).hexdigest()


def artifact_url(session_id: str, name: str) -> str | None:
    base = public_base_url()
    if not base:
        return None
    sig = artifact_signature(session_id, name)
    return f"{base}/files/{quote(session_id)}/{sig}/{quote(name)}"


def verify_artifact_signature(session_id: str, name: str, signature: str) -> bool:
    expected = artifact_signature(session_id, name)
    return hmac.compare_digest(expected, signature or "")


def mime_for(name: str) -> str:
    guessed, _ = mimetypes.guess_type(name)
    if name.endswith(".musicxml"):
        return "application/vnd.recordare.musicxml+xml"
    if name.endswith(".wav"):
        return "audio/wav"
    if name.endswith(".mid") or name.endswith(".midi"):
        return "audio/midi"
    return guessed or "application/octet-stream"


def safe_artifact_name(name: str) -> str:
    if not SAFE_NAME.fullmatch(name) or name.startswith("."):
        raise SessionError(f"Unsupported artifact name '{name}'.")
    suffix = Path(name).suffix.lower()
    if suffix not in PUBLIC_SUFFIXES:
        raise SessionError(f"Artifact '{name}' is not published.")
    return name


def resolve_published_file(session_id: str, name: str) -> Path:
    safe_artifact_name(name)
    session = load_session(session_id)
    path = (session.root / name).resolve()
    root = session.root.resolve()
    if root not in path.parents and path != root:
        raise SessionError("Artifact path is outside the session.")
    if not path.is_file():
        raise SessionError(f"Artifact '{name}' is not available.")
    return path


def list_public_artifacts(session: Session) -> dict[str, Any]:
    artifacts: dict[str, Any] = {}
    for path in sorted(session.root.glob("*")):
        if not path.is_file():
            continue
        try:
            safe_artifact_name(path.name)
        except SessionError:
            continue
        item: dict[str, Any] = {
            "name": path.name,
            "bytes": path.stat().st_size,
            "mime": mime_for(path.name),
        }
        url = artifact_url(session.id, path.name)
        if url:
            item["url"] = url
        artifacts[path.name] = item
    return artifacts


def publish_value(value: Any, session_id: str | None = None) -> Any:
    if isinstance(value, dict):
        return {key: publish_value(item, session_id) for key, item in value.items()}
    if isinstance(value, list):
        return [publish_value(item, session_id) for item in value]
    if isinstance(value, str):
        return publish_string(value, session_id)
    return value


def publish_string(value: str, session_id: str | None) -> str:
    if not remote_mode() and not public_base_url():
        return value
    path = Path(value)
    if not path.is_absolute():
        return value
    try:
        resolved = path.resolve()
    except OSError:
        return value
    sessions_root = SESSIONS_DIR.resolve()
    if sessions_root not in resolved.parents:
        if resolved == sessions_root:
            return value
        # Drop other local filesystem paths from remote results.
        if str(resolved).startswith(str(PROJECT_ROOT.resolve())):
            return resolved.name
        return value
    rel = resolved.relative_to(sessions_root)
    parts = rel.parts
    if len(parts) < 2:
        return value
    sid = session_id or parts[0]
    name = parts[-1]
    url = artifact_url(sid, name)
    return url or name


def _strip_local_paths(text: str) -> str:
    root = str(PROJECT_ROOT.resolve())
    sessions = str(SESSIONS_DIR.resolve())
    cleaned = text.replace(sessions + "/", "").replace(root + "/", "")
    return cleaned


def artifact_payload(session_id: str, name: str, include_text: bool = True) -> dict[str, Any]:
    path = resolve_published_file(session_id, name)
    payload: dict[str, Any] = {
        "session_id": session_id,
        "name": name,
        "bytes": path.stat().st_size,
        "mime": mime_for(name),
    }
    url = artifact_url(session_id, name)
    if url:
        payload["url"] = url
    suffix = path.suffix.lower()
    if include_text and suffix in {".json", ".musicxml", ".xml", ".txt"}:
        text = path.read_text(encoding="utf-8")
        payload["text"] = _strip_local_paths(text)
    elif suffix == ".wav":
        payload["hint"] = "Fetch the signed url to download or play the vocal WAV."
    return payload
