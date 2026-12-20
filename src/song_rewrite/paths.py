from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ.get("SONG_REWRITE_ROOT", PACKAGE_DIR.parents[1]))
SONGS_DIR = PROJECT_ROOT / "songs"
ASSETS_DIR = PROJECT_ROOT / "assets"
SESSIONS_DIR = Path(os.environ.get("SONG_REWRITE_SESSIONS", PROJECT_ROOT / "sessions"))


def load_dotenv() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        os.environ.setdefault(key, value)
