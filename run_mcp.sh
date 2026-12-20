#!/bin/zsh
set -euo pipefail
ROOT="/Users/ulrichgall/code/song-rewrite"
export SONG_REWRITE_ROOT="$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -x "$ROOT/.venv/bin/python" ]] && "$ROOT/.venv/bin/python" -c "import mcp, music21" >/dev/null 2>&1; then
  exec "$ROOT/.venv/bin/python" -m song_rewrite.server
fi
exec /opt/homebrew/opt/python@3.11/libexec/bin/python3 -m song_rewrite.server
