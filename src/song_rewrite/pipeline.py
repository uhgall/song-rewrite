from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .audio import quality_gate
from .lyrics import check_lyrics, repair_lyrics, write_lyrics
from .publish import artifact_payload, list_public_artifacts, publish_value, remote_mode
from .score import (
    apply_lyrics_to_slots,
    list_builtin_songs,
    load_score,
    regroup_lines,
    template_from_score,
    write_json,
    write_new_score,
)
from .session import Session, SessionError, create_session, list_sessions, load_session
from .soulx import build_target_metadata, render_soulx

_RENDER_LOCKS: dict[str, threading.Lock] = {}
_RENDER_THREADS: dict[str, threading.Thread] = {}
_RENDER_ERRORS: dict[str, str] = {}
_RENDER_GUARD = threading.Lock()
MAX_SCORE_BYTES = 2_000_000


def session_summary(session: Session) -> dict[str, Any]:
    render = session.data.get("render") or {}
    thread = _RENDER_THREADS.get(session.id)
    if thread and thread.is_alive():
        render = {**render, "status": "running"}
    elif session.artifact("vocals.wav").exists():
        render = {**render, "status": "ready"}
    elif _RENDER_ERRORS.get(session.id):
        render = {"status": "error", "error": _RENDER_ERRORS[session.id]}
    summary = {
        "id": session.id,
        "label": session.data.get("label"),
        "song": (session.data.get("score") or {}).get("title"),
        "brief": session.data.get("brief"),
        "lyrics": session.data.get("lyrics"),
        "check": session.data.get("check"),
        "steps": session.data.get("steps"),
        "render": render or None,
        "artifacts": list_public_artifacts(session),
        "next": suggest_next(session),
    }
    return publish_value(summary, session.id)


def suggest_next(session: Session) -> list[str]:
    steps = session.data.get("steps") or {}
    order = [
        "load_score",
        "extract_template",
        "set_brief",
        "write_lyrics",
        "check_lyrics",
        "write_score",
        "render_vocals",
        "quality_gate",
    ]
    missing = [name for name in order if name not in steps]
    if session.data.get("check") and not session.data["check"].get("ok"):
        return ["repair_lyrics", "set_lyrics", "check_lyrics"]
    return missing[:3]


def tool_create_session(label: str | None = None) -> dict[str, Any]:
    session = create_session(label)
    return session_summary(session)


def tool_get_session(session_id: str) -> dict[str, Any]:
    return session_summary(load_session(session_id))


def tool_list_sessions() -> dict[str, Any]:
    return {"sessions": list_sessions()}


def tool_list_songs() -> dict[str, Any]:
    return {"songs": list_builtin_songs()}


def _store_source_score(session: Session, source: Path) -> Path:
    dest = session.artifact("source.musicxml")
    if source.resolve() != dest.resolve():
        shutil.copy(source, dest)
    return dest


def _download_score(score_url: str, dest: Path) -> Path:
    parsed = urlparse(score_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise SessionError("score_url must be an https URL.")
    request = Request(score_url, headers={"User-Agent": "song-rewrite/0.1"})
    with urlopen(request, timeout=30) as response:
        data = response.read(MAX_SCORE_BYTES + 1)
    if len(data) > MAX_SCORE_BYTES:
        raise SessionError("score_url is larger than 2 MB.")
    dest.write_bytes(data)
    return dest


def tool_load_score(
    session_id: str,
    song_id: str | None = "amazing_grace",
    score_path: str | None = None,
    score_musicxml: str | None = None,
    score_url: str | None = None,
    bpm: float | None = None,
) -> dict[str, Any]:
    session = load_session(session_id)
    source = session.artifact("source.musicxml")
    if score_musicxml:
        encoded = score_musicxml.encode("utf-8")
        if len(encoded) > MAX_SCORE_BYTES:
            raise SessionError("score_musicxml is larger than 2 MB.")
        source.write_text(score_musicxml, encoding="utf-8")
        score = load_score(song_id=None, score_path=str(source), bpm=bpm)
    elif score_url:
        _download_score(score_url, source)
        score = load_score(song_id=None, score_path=str(source), bpm=bpm)
    elif score_path:
        if remote_mode():
            raise SessionError(
                "Remote clients cannot pass a local score_path. "
                "Use song_id, score_musicxml, or an https score_url."
            )
        score = load_score(song_id=song_id, score_path=score_path, bpm=bpm)
        _store_source_score(session, Path(score["path"]))
        score["path"] = str(session.artifact("source.musicxml"))
    else:
        score = load_score(song_id=song_id or "amazing_grace", bpm=bpm)
        _store_source_score(session, Path(score["path"]))
        score["path"] = str(session.artifact("source.musicxml"))
    score["path"] = "source.musicxml"
    write_json(session.artifact("score.json"), {**score, "path": "source.musicxml"})
    session.data["score"] = {
        "title": score["title"],
        "song_id": score["song_id"],
        "bpm": score["bpm"],
        "duration_sec": score["duration_sec"],
        "line_count": len(score["lines"]),
        "rhyme_scheme": score["rhyme_scheme"],
        "original_lyrics": score["original_lyrics"],
    }
    session.mark("load_score", {"title": score["title"]})
    return publish_value(
        {
            "session_id": session.id,
            "title": score["title"],
            "bpm": score["bpm"],
            "key": score["key"],
            "time_signature": score["time_signature"],
            "duration_sec": score["duration_sec"],
            "melody_part": score["melody_part"],
            "original_lyrics": score["original_lyrics"],
            "rhyme_scheme": score["rhyme_scheme"],
            "slot_count": len(score["slots"]),
            "artifacts": list_public_artifacts(session),
            "next": suggest_next(session),
        },
        session.id,
    )


def _score(session: Session) -> dict[str, Any]:
    path = session.artifact("score.json")
    if not path.exists():
        raise SessionError("Load a score first.")
    score = json.loads(path.read_text(encoding="utf-8"))
    source = session.artifact("source.musicxml")
    if source.exists():
        score["path"] = str(source)
    elif score.get("path") and not Path(str(score["path"])).is_absolute():
        score["path"] = str(session.artifact(str(score["path"])))
    return score


def tool_extract_template(session_id: str) -> dict[str, Any]:
    session = load_session(session_id)
    score = _score(session)
    template = template_from_score(score)
    write_json(session.artifact("template.json"), template)
    session.data["template"] = {
        "rhyme_scheme": template["rhyme_scheme"],
        "line_count": template["line_count"],
    }
    session.mark("extract_template")
    template["session_id"] = session.id
    template["next"] = suggest_next(session)
    return publish_value(template, session.id)


def tool_regroup_lines(session_id: str, line_syllables: list[int]) -> dict[str, Any]:
    session = load_session(session_id)
    score = regroup_lines(_score(session), line_syllables)
    write_json(session.artifact("score.json"), score)
    session.data["score"]["line_count"] = len(score["lines"])
    session.data["score"]["rhyme_scheme"] = score["rhyme_scheme"]
    session.data["score"]["original_lyrics"] = score["original_lyrics"]
    session.mark("regroup_lines", {"line_syllables": line_syllables})
    template = template_from_score(score)
    write_json(session.artifact("template.json"), template)
    template["session_id"] = session.id
    template["next"] = suggest_next(session)
    return publish_value(template, session.id)


def tool_set_brief(
    session_id: str,
    topic: str,
    tone: str | None = None,
    must_include: list[str] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    session = load_session(session_id)
    session.data["brief"] = {
        "topic": topic,
        "tone": tone or "singable and clear",
        "must_include": must_include or [],
        "notes": notes or "",
    }
    session.mark("set_brief", {"topic": topic})
    return {"session_id": session.id, "brief": session.data["brief"], "next": suggest_next(session)}


def tool_write_lyrics(session_id: str, model: str | None = None) -> dict[str, Any]:
    session = load_session(session_id)
    score = _score(session)
    brief = session.data.get("brief") or {"topic": "a new telling of the original theme"}
    result = write_lyrics(score, brief, model=model)
    session.data["lyrics"] = result["lines"]
    write_json(session.artifact("lyrics.json"), result)
    session.mark("write_lyrics", {"model": result["model"]})
    report = check_lyrics(score, result["lines"])
    session.data["check"] = report
    write_json(session.artifact("lyrics_check.json"), report)
    session.mark("check_lyrics", {"ok": report["ok"]})
    return {
        "session_id": session.id,
        "lines": result["lines"],
        "model": result["model"],
        "check": report,
        "next": suggest_next(session),
    }


def tool_set_lyrics(session_id: str, lines: list[str]) -> dict[str, Any]:
    session = load_session(session_id)
    score = _score(session)
    session.data["lyrics"] = lines
    write_json(session.artifact("lyrics.json"), {"lines": lines, "source": "caller"})
    session.mark("set_lyrics")
    report = check_lyrics(score, lines)
    session.data["check"] = report
    write_json(session.artifact("lyrics_check.json"), report)
    session.mark("check_lyrics", {"ok": report["ok"]})
    return {"session_id": session.id, "lines": lines, "check": report, "next": suggest_next(session)}


def tool_check_lyrics(session_id: str, lines: list[str] | None = None) -> dict[str, Any]:
    session = load_session(session_id)
    score = _score(session)
    use_lines = lines or session.data.get("lyrics")
    if not use_lines:
        raise SessionError("No lyrics to check. Call write_lyrics or set_lyrics first.")
    report = check_lyrics(score, use_lines)
    session.data["lyrics"] = use_lines
    session.data["check"] = report
    write_json(session.artifact("lyrics_check.json"), report)
    session.mark("check_lyrics", {"ok": report["ok"]})
    report["session_id"] = session.id
    report["next"] = suggest_next(session)
    return report


def tool_repair_lyrics(session_id: str, model: str | None = None) -> dict[str, Any]:
    session = load_session(session_id)
    score = _score(session)
    lines = session.data.get("lyrics")
    if not lines:
        raise SessionError("No lyrics to repair.")
    report = session.data.get("check") or check_lyrics(score, lines)
    brief = session.data.get("brief") or {}
    result = repair_lyrics(score, brief, lines, report, model=model)
    session.data["lyrics"] = result["lines"]
    write_json(session.artifact("lyrics.json"), result)
    session.mark("repair_lyrics", {"repaired": result["repaired"]})
    new_report = check_lyrics(score, result["lines"])
    session.data["check"] = new_report
    write_json(session.artifact("lyrics_check.json"), new_report)
    session.mark("check_lyrics", {"ok": new_report["ok"]})
    return {
        "session_id": session.id,
        "lines": result["lines"],
        "repaired": result["repaired"],
        "check": new_report,
        "next": suggest_next(session),
    }


def tool_write_score(session_id: str, force: bool = False) -> dict[str, Any]:
    session = load_session(session_id)
    score = _score(session)
    lines = session.data.get("lyrics")
    if not lines:
        raise SessionError("No lyrics to write into the score.")
    report = session.data.get("check") or check_lyrics(score, lines)
    if not report.get("ok") and not force:
        raise SessionError(
            "Lyrics failed the checker. Call repair_lyrics or set_lyrics, "
            "or pass force=true to write them anyway."
        )
    assigned = apply_lyrics_to_slots(score, lines)
    write_json(session.artifact("assigned_syllables.json"), assigned)
    xml_path = session.artifact("rewritten.musicxml")
    mid_path = session.artifact("rewritten.mid")
    write_new_score(score["path"], assigned, score, xml_path, mid_path)
    metadata = build_target_metadata(score, assigned)
    write_json(session.artifact("soulx_target.json"), metadata)
    session.data["assigned"] = True
    session.mark("write_score")
    return publish_value(
        {
            "session_id": session.id,
            "musicxml": artifact_payload(session.id, "rewritten.musicxml"),
            "midi": artifact_payload(session.id, "rewritten.mid", include_text=False),
            "soulx_metadata": artifact_payload(session.id, "soulx_target.json"),
            "lines": lines,
            "artifacts": list_public_artifacts(session),
            "next": suggest_next(session),
        },
        session.id,
    )


def _session_lock(session_id: str) -> threading.Lock:
    with _RENDER_GUARD:
        lock = _RENDER_LOCKS.get(session_id)
        if lock is None:
            lock = threading.Lock()
            _RENDER_LOCKS[session_id] = lock
        return lock


def _render_worker(session_id: str, engine: str, seed: int) -> None:
    try:
        session = load_session(session_id)
        score = _score(session)
        assigned = json.loads(session.artifact("assigned_syllables.json").read_text(encoding="utf-8"))
        dest = session.artifact("vocals.wav")
        result = render_soulx(
            score,
            assigned,
            dest,
            session.root / "soulx",
            seed=seed,
            engine=engine,
        )
        session = load_session(session_id)
        session.data["vocal"] = {
            "engine": result.get("engine"),
            "control": result.get("control"),
            "device": result.get("device"),
            "seed": result.get("seed"),
        }
        session.data["render"] = {"status": "ready", "engine": result.get("engine")}
        session.mark("render_vocals", {"engine": result.get("engine")})
        _RENDER_ERRORS.pop(session_id, None)
    except Exception as exc:
        _RENDER_ERRORS[session_id] = f"{type(exc).__name__}: {exc}"
        try:
            session = load_session(session_id)
            session.data["render"] = {"status": "error", "error": _RENDER_ERRORS[session_id]}
            session.save()
        except Exception:
            pass
    finally:
        with _RENDER_GUARD:
            _RENDER_THREADS.pop(session_id, None)


def tool_render_vocals(
    session_id: str,
    engine: str = "auto",
    seed: int = 12306,
    force: bool = False,
) -> dict[str, Any]:
    session = load_session(session_id)
    assigned_path = session.artifact("assigned_syllables.json")
    if not assigned_path.exists():
        raise SessionError("Write the new score first.")
    dest = session.artifact("vocals.wav")
    lock = _session_lock(session_id)
    with lock:
        thread = _RENDER_THREADS.get(session_id)
        if thread and thread.is_alive():
            return publish_value(
                {
                    "session_id": session.id,
                    "status": "running",
                    "hint": "Singing is still in progress. Call get_session until vocals.wav is ready.",
                    "next": ["get_session"],
                },
                session.id,
            )
        if dest.exists() and not force:
            return publish_value(
                {
                    "session_id": session.id,
                    "status": "ready",
                    "vocals": artifact_payload(session.id, "vocals.wav", include_text=False),
                    "artifacts": list_public_artifacts(session),
                    "next": suggest_next(session),
                },
                session.id,
            )
        if dest.exists() and force:
            dest.unlink()
        session.data["render"] = {"status": "running", "engine": engine, "seed": seed}
        session.save()
        worker = threading.Thread(
            target=_render_worker,
            args=(session_id, engine, seed),
            daemon=True,
            name=f"render-{session_id}",
        )
        with _RENDER_GUARD:
            _RENDER_THREADS[session_id] = worker
        worker.start()

    wait_s = 85.0 if remote_mode() else 1800.0
    worker.join(timeout=wait_s)
    session = load_session(session_id)
    if worker.is_alive():
        return publish_value(
            {
                "session_id": session.id,
                "status": "running",
                "hint": "Singing is still in progress. Call get_session until vocals.wav is ready.",
                "next": ["get_session"],
            },
            session.id,
        )
    error = _RENDER_ERRORS.get(session_id)
    if error:
        raise SessionError(error)
    if not session.artifact("vocals.wav").exists():
        raise SessionError("Singing finished without writing vocals.wav.")
    return publish_value(
        {
            "session_id": session.id,
            "status": "ready",
            "engine": (session.data.get("vocal") or {}).get("engine"),
            "vocals": artifact_payload(session.id, "vocals.wav", include_text=False),
            "artifacts": list_public_artifacts(session),
            "next": suggest_next(session),
        },
        session.id,
    )


def tool_quality_gate(session_id: str, max_median_cents: float = 80.0) -> dict[str, Any]:
    session = load_session(session_id)
    score = _score(session)
    vocal = session.artifact("vocals.wav")
    if not vocal.exists():
        raise SessionError("Render the vocals first.")
    lines = session.data.get("lyrics") or []
    report = quality_gate(
        vocal,
        score,
        lines,
        session.artifact("quality_gate.json"),
        max_median_cents=max_median_cents,
    )
    session.data["quality"] = {
        "ok": report["ok"],
        "median_abs_cents": report["median_abs_cents"],
        "lyric_overlap": report["lyric_overlap"],
    }
    session.mark("quality_gate", {"ok": report["ok"]})
    report["session_id"] = session.id
    report["next"] = ["render_vocals"] if not report["ok"] else []
    report["vocals"] = artifact_payload(session.id, "vocals.wav", include_text=False)
    return publish_value(report, session.id)


def tool_get_artifact(session_id: str, name: str) -> dict[str, Any]:
    load_session(session_id)
    return artifact_payload(session_id, name)
