#!/bin/zsh
set -euo pipefail
ROOT="/Users/ulrichgall/code/song-rewrite"
export SONG_REWRITE_ROOT="$ROOT"
export SONG_REWRITE_REMOTE=1
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f "$ROOT/local/.env" ]]; then
  set -a
  source "$ROOT/local/.env"
  set +a
fi
if [[ -x "$ROOT/.venv/bin/python" ]] && "$ROOT/.venv/bin/python" -c "import mcp, music21, uvicorn, starlette" >/dev/null 2>&1; then
  exec "$ROOT/.venv/bin/python" -m song_rewrite.http_app
fi
exec /opt/homebrew/opt/python@3.11/libexec/bin/python3 -m song_rewrite.http_app
