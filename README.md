# Song Rewrite

MCP server that takes a public-domain song score, writes new English lyrics to the same meter and rhyme, and sings those lyrics on the original melody.

The calling agent runs the steps. Each step can be redone or overridden. The deliverable is `vocals.wav`. Accompaniment can be added later by another model.

## Pipeline

1. `create_session`
2. `load_score` — MusicXML with lyrics under the notes. No commercial recordings.
3. `extract_template` — syllable slots, stress, rhyme scheme
4. `set_brief` — topic, tone, names to mention
5. `write_lyrics` or `set_lyrics`
6. `check_lyrics` / `repair_lyrics`
7. `write_score` — new MusicXML, MIDI, SoulX metadata
8. `render_vocals` — SoulX-Singer, score-conditioned singing
9. `quality_gate`

`get_session` shows artifacts and suggested next steps.

## Why this shape

Suno Cover does not lock the tune, and its upload screening can reject a famous melody. ACE-Step is no longer on the ACE Music hosted API. ACE Music v1.1 can take an ABC score, but the docs say the melody may change.

This server keeps the melody deterministic: the score supplies the notes, and SoulX-Singer sings those notes. `render_vocals` fails if singing is unavailable. It does not return a hummed placeholder.

## Setup

```bash
cd /Users/ulrichgall/code/song-rewrite
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -e .
```

`run_mcp.sh` uses the venv when it can import the dependencies, otherwise the Homebrew Python 3.11 environment that already has them.

Local singing uses a separate Python 3.10 environment:

```bash
git clone --depth 1 https://github.com/Soul-AILab/SoulX-Singer.git vendor/SoulX-Singer
python3.10 -m venv vendor/soulx-venv
vendor/soulx-venv/bin/python -m pip install \
  'numpy<2' torch torchaudio soundfile omegaconf tqdm scipy \
  einops rotary_embedding_torch librosa ml_collections beartype \
  loralib accelerate transformers
hf download Soul-AILab/SoulX-Singer model.pt config.yaml \
  --local-dir vendor/SoulX-Singer/pretrained_models/SoulX-Singer
```

Optional:

- `OPENROUTER_API_KEY` for `write_lyrics` and `repair_lyrics`
- `OPENAI_API_KEY` for lyric transcription in `quality_gate`
- `HF_TOKEN` if the public SoulX Space is used and anonymous quota is exhausted
- `SOULX_DEVICE` to force `mps`, `cpu`, or `cuda`

Put keys in `.env` if the MCP host does not inherit the shell environment. Copy `.env.example` and `remote.env.example`; keep the real values in `.env` and `local/.env`. Those files stay off git.

## MCP

Local Cursor / Grok still use stdio:

```json
{
  "mcpServers": {
    "song-rewrite": {
      "command": "/Users/ulrichgall/code/song-rewrite/run_mcp.sh",
      "args": [],
      "cwd": "/Users/ulrichgall/code/song-rewrite"
    }
  }
}
```

Remote clients such as ChatGPT use the Cloudflare hostname. Tool results never include this Mac's filesystem paths. Scores are loaded by `song_id`, MusicXML text, or an `https` URL. Session files, including `vocals.wav`, are returned by `get_artifact` and by signed HTTPS URLs under `/files/`.

ChatGPT connector settings:

- Server URL: `https://song.foombloom.co/mcp`
- Authentication: OAuth

The first connection opens an approval page. Enter `SONG_REWRITE_OAUTH_PASSWORD` from `local/.env`. Unauthenticated MCP calls are rejected.

`start-remote.sh` keeps the HTTP server and Cloudflare tunnel running.

## First test song

`amazing_grace` — NEW BRITAIN, public domain, with slurred continuation notes.
