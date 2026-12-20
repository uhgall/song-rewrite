from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from .paths import SESSIONS_DIR

SESSION_ID_RE = re.compile(r"^[0-9a-f]{10,32}$")


class SessionError(RuntimeError):
    pass


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Session:
    def __init__(self, session_id: str, root: Path, data: dict[str, Any]):
        self.id = session_id
        self.root = root
        self.data = data

    @property
    def state_path(self) -> Path:
        return self.root / "session.json"

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.data["updated_at"] = _now()
        self.state_path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def artifact(self, name: str) -> Path:
        return self.root / name

    def mark(self, step: str, payload: dict[str, Any] | None = None) -> None:
        steps = self.data.setdefault("steps", {})
        steps[step] = {"at": _now(), **(payload or {})}
        self.save()

    def require(self, *keys: str) -> None:
        missing = [key for key in keys if not self.data.get(key)]
        if missing:
            raise SessionError(
                f"Session {self.id} is missing {', '.join(missing)}. "
                "Run the earlier pipeline steps first."
            )


def create_session(label: str | None = None) -> Session:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    session_id = uuid.uuid4().hex
    root = SESSIONS_DIR / session_id
    data = {
        "id": session_id,
        "label": label or session_id,
        "created_at": _now(),
        "updated_at": _now(),
        "language": "en",
        "steps": {},
    }
    session = Session(session_id, root, data)
    session.save()
    return session


def load_session(session_id: str) -> Session:
    if not SESSION_ID_RE.fullmatch(session_id or ""):
        raise SessionError(f"Unknown session '{session_id}'.")
    root = SESSIONS_DIR / session_id
    path = root / "session.json"
    if not path.exists():
        raise SessionError(f"Unknown session '{session_id}'.")
    data = json.loads(path.read_text(encoding="utf-8"))
    return Session(session_id, root, data)


def list_sessions() -> list[dict[str, Any]]:
    if not SESSIONS_DIR.exists():
        return []
    out = []
    for path in sorted(SESSIONS_DIR.glob("*/session.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        out.append(
            {
                "id": data.get("id"),
                "label": data.get("label"),
                "song": (data.get("score") or {}).get("title"),
                "updated_at": data.get("updated_at"),
                "steps": sorted((data.get("steps") or {}).keys()),
            }
        )
    return out
