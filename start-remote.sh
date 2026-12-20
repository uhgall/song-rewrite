#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

LOCAL_DIR="$ROOT_DIR/local"
mkdir -p "$LOCAL_DIR"
chmod 700 "$LOCAL_DIR"

ENV_FILE="$LOCAL_DIR/.env"
if [[ ! -f "$ENV_FILE" ]]; then
  echo "ERROR: Missing $ENV_FILE" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

if [[ -z "${SONG_REWRITE_OAUTH_PASSWORD:-}" ]]; then
  echo "ERROR: Set SONG_REWRITE_OAUTH_PASSWORD in $ENV_FILE" >&2
  exit 1
fi
if [[ -z "${SONG_REWRITE_PUBLIC_URL:-}" ]]; then
  echo "ERROR: Set SONG_REWRITE_PUBLIC_URL in $ENV_FILE" >&2
  exit 1
fi
if [[ -z "${CLOUDFLARE_TUNNEL_TOKEN:-}" ]]; then
  echo "ERROR: Set CLOUDFLARE_TUNNEL_TOKEN in $ENV_FILE" >&2
  exit 1
fi
if ! command -v cloudflared >/dev/null 2>&1; then
  echo "ERROR: cloudflared not found" >&2
  exit 1
fi

PORT="${SONG_REWRITE_PORT:-8770}"
TUNNEL_PID=""
SERVER_PID=""

cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
  fi
  if [[ -n "$TUNNEL_PID" ]]; then
    kill "$TUNNEL_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

cloudflared tunnel --no-autoupdate run --token "$CLOUDFLARE_TUNNEL_TOKEN" \
  >"$LOCAL_DIR/cloudflared.log" 2>&1 &
TUNNEL_PID=$!
sleep 1
if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
  echo "ERROR: cloudflared exited. Check $LOCAL_DIR/cloudflared.log" >&2
  tail -n 30 "$LOCAL_DIR/cloudflared.log" >&2 || true
  exit 1
fi

"$ROOT_DIR/run_http.sh" >"$LOCAL_DIR/http.log" 2>&1 &
SERVER_PID=$!

echo "song-rewrite remote MCP"
echo "  MCP URL:  ${SONG_REWRITE_PUBLIC_URL%/}/mcp"
echo "  Auth:     OAuth 2.1 (passphrase approval)"
echo "  Health:   ${SONG_REWRITE_PUBLIC_URL%/}/health"
echo "  Local:    http://127.0.0.1:${PORT}/health"

wait "$SERVER_PID"
