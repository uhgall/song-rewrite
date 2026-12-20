import os
from pathlib import Path

from song_rewrite.pipeline import tool_create_session, tool_get_artifact, tool_load_score
from song_rewrite.publish import artifact_signature, verify_artifact_signature
from song_rewrite.session import SessionError


def _isolate(tmp_path, monkeypatch):
    sessions = tmp_path / "sessions"
    monkeypatch.setenv("SONG_REWRITE_REMOTE", "1")
    monkeypatch.setenv("SONG_REWRITE_PUBLIC_URL", "https://song.example.test")
    monkeypatch.setattr("song_rewrite.session.SESSIONS_DIR", sessions)
    monkeypatch.setattr("song_rewrite.publish.SESSIONS_DIR", sessions)
    monkeypatch.setattr("song_rewrite.publish.KEY_PATH", tmp_path / "signing.key")


def test_remote_load_rejects_local_path(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    session = tool_create_session("remote")
    try:
        tool_load_score(session["id"], score_path="/tmp/secret.musicxml")
        raise AssertionError("local score_path should be rejected")
    except SessionError as exc:
        assert "score_path" in str(exc)


def test_builtin_load_returns_signed_urls(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    session = tool_create_session("remote")
    loaded = tool_load_score(session["id"], song_id="amazing_grace")
    dumped = str(loaded)
    assert "/Users/" not in dumped
    assert "https://song.example.test/files/" in dumped
    artifact = tool_get_artifact(session["id"], "source.musicxml")
    assert "Amazing" in artifact["text"] or "amazing" in artifact["text"].lower()
    assert artifact["url"].startswith("https://song.example.test/files/")
    sig = artifact_signature(session["id"], "source.musicxml")
    assert verify_artifact_signature(session["id"], "source.musicxml", sig)
    assert not verify_artifact_signature(session["id"], "source.musicxml", "00" * 32)
