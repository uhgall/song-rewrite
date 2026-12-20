from __future__ import annotations

from functools import wraps
from typing import Any, Callable

from mcp.server.mcpserver import MCPServer
from starlette.requests import Request
from starlette.responses import Response

from .paths import load_dotenv
from . import pipeline
from .oauth import LocalOAuthProvider

load_dotenv()


def _safe(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    return wrapper


INSTRUCTIONS = (
    "Work in a session. Typical order: create_session, load_score, extract_template, "
    "set_brief, write_lyrics or set_lyrics, check_lyrics, repair_lyrics if needed, "
    "write_score, render_vocals, quality_gate. "
    "The deliverable is vocals.wav only. Another model can add accompaniment later. "
    "Any step can be rerun. Use set_lyrics to override the model. "
    "write_score refuses failing lyrics unless force=true. "
    "render_vocals fails if singing synthesis is unavailable; it does not return a hum. "
    "If render_vocals returns status=running, poll get_session until vocals.wav is ready. "
    "Fetch artifacts with get_artifact or the signed HTTPS urls in tool results. "
    "Do not ask for local filesystem paths. "
    "English only. Use public-domain scores, never commercial recordings."
)


def create_server(oauth_provider: LocalOAuthProvider | None = None) -> MCPServer:
    mcp = MCPServer(
        name="song-rewrite",
        title="Song Rewrite",
        description=(
            "Rewrite public-domain song lyrics to the original meter and rhyme, "
            "then render a melody-locked sung vocal."
        ),
        instructions=INSTRUCTIONS,
        auth_server_provider=oauth_provider,
        auth=oauth_provider.build_auth_settings() if oauth_provider else None,
    )

    @mcp.tool()
    @_safe
    def list_songs() -> dict[str, Any]:
        """List built-in public-domain songs that include a MusicXML score."""
        return pipeline.tool_list_songs()

    @mcp.tool()
    @_safe
    def create_session(label: str | None = None) -> dict[str, Any]:
        """Start a rewrite session. Later tools take the returned session id."""
        return pipeline.tool_create_session(label)

    @mcp.tool()
    @_safe
    def list_sessions() -> dict[str, Any]:
        """List rewrite sessions and the steps already completed."""
        return pipeline.tool_list_sessions()

    @mcp.tool()
    @_safe
    def get_session(session_id: str) -> dict[str, Any]:
        """Inspect a session: lyrics, checker result, artifacts, and suggested next steps."""
        return pipeline.tool_get_session(session_id)

    @mcp.tool()
    @_safe
    def load_score(
        session_id: str,
        song_id: str | None = "amazing_grace",
        score_musicxml: str | None = None,
        score_url: str | None = None,
        score_path: str | None = None,
        bpm: float | None = None,
    ) -> dict[str, Any]:
        """Load a MusicXML score. Use song_id, score_musicxml text, or an https score_url."""
        return pipeline.tool_load_score(
            session_id,
            song_id=song_id,
            score_path=score_path,
            score_musicxml=score_musicxml,
            score_url=score_url,
            bpm=bpm,
        )

    @mcp.tool()
    @_safe
    def extract_template(session_id: str) -> dict[str, Any]:
        """Extract syllable slots, stress, and rhyme scheme from the loaded score."""
        return pipeline.tool_extract_template(session_id)

    @mcp.tool()
    @_safe
    def regroup_lines(session_id: str, line_syllables: list[int]) -> dict[str, Any]:
        """Regroup syllable slots into lines, for example [8, 6, 8, 6] for common meter."""
        return pipeline.tool_regroup_lines(session_id, line_syllables)

    @mcp.tool()
    @_safe
    def set_brief(
        session_id: str,
        topic: str,
        tone: str | None = None,
        must_include: list[str] | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Set the lyric brief: topic, tone, names or phrases to include, and extra notes."""
        return pipeline.tool_set_brief(session_id, topic, tone=tone, must_include=must_include, notes=notes)

    @mcp.tool()
    @_safe
    def write_lyrics(session_id: str, model: str | None = None) -> dict[str, Any]:
        """Ask the OpenRouter lyric model to draft lines, then run the deterministic checker."""
        return pipeline.tool_write_lyrics(session_id, model=model)

    @mcp.tool()
    @_safe
    def set_lyrics(session_id: str, lines: list[str]) -> dict[str, Any]:
        """Replace the session lyrics with caller-written lines and check them."""
        return pipeline.tool_set_lyrics(session_id, lines)

    @mcp.tool()
    @_safe
    def check_lyrics(session_id: str, lines: list[str] | None = None) -> dict[str, Any]:
        """Check syllable counts, stress, and rhyme against the template."""
        return pipeline.tool_check_lyrics(session_id, lines=lines)

    @mcp.tool()
    @_safe
    def repair_lyrics(session_id: str, model: str | None = None) -> dict[str, Any]:
        """Ask the lyric model to repair failing lines, then recheck."""
        return pipeline.tool_repair_lyrics(session_id, model=model)

    @mcp.tool()
    @_safe
    def write_score(session_id: str, force: bool = False) -> dict[str, Any]:
        """Write accepted lyrics under the original notes and export MusicXML, MIDI, and SoulX metadata."""
        return pipeline.tool_write_score(session_id, force=force)

    @mcp.tool()
    @_safe
    def render_vocals(
        session_id: str,
        engine: str = "auto",
        seed: int = 12306,
        force: bool = False,
    ) -> dict[str, Any]:
        """Sing the rewritten lyrics on the original notes. Returns a signed vocals.wav URL when ready."""
        return pipeline.tool_render_vocals(session_id, engine=engine, seed=seed, force=force)

    @mcp.tool()
    @_safe
    def get_artifact(session_id: str, name: str) -> dict[str, Any]:
        """Return a session artifact as text and/or a signed download URL. Use this for vocals.wav, MusicXML, MIDI, and JSON."""
        return pipeline.tool_get_artifact(session_id, name)

    @mcp.tool()
    @_safe
    def quality_gate(session_id: str, max_median_cents: float = 80.0) -> dict[str, Any]:
        """Pitch-track the sung vocal against the score and optionally transcribe the lyrics."""
        return pipeline.tool_quality_gate(session_id, max_median_cents=max_median_cents)

    if oauth_provider is not None:

        @mcp.custom_route(oauth_provider.approve_path, methods=["GET", "POST"])
        async def oauth_approve(request: Request) -> Response:
            if request.method == "POST":
                return await oauth_provider.handle_approve_post(request)
            return await oauth_provider.handle_approve_get(request)

    return mcp


mcp = create_server()


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
