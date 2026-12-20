from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from music21 import converter, note, tempo

from .paths import ASSETS_DIR


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _envelope(n: int, sr: int, attack: float = 0.02, release: float = 0.05) -> np.ndarray:
    env = np.ones(n, dtype=np.float32)
    a = min(n, int(attack * sr))
    r = min(n, int(release * sr))
    if a > 0:
        env[:a] = np.linspace(0, 1, a, dtype=np.float32)
    if r > 0:
        env[-r:] = np.linspace(1, 0, r, dtype=np.float32)
    return env


def synth_note(freq: float, duration: float, sr: int, velocity: float = 0.2) -> np.ndarray:
    n = max(1, int(duration * sr))
    t = np.arange(n, dtype=np.float32) / sr
    wave = (
        0.60 * np.sin(2 * np.pi * freq * t)
        + 0.25 * np.sin(2 * np.pi * freq * 2 * t)
        + 0.10 * np.sin(2 * np.pi * freq * 3 * t)
        + 0.05 * np.sin(2 * np.pi * freq * 4 * t)
    )
    return (velocity * wave * _envelope(n, sr)).astype(np.float32)


def render_parts_numpy(
    score_path: str,
    dest_wav: Path,
    bpm: float,
    skip_melody: bool = True,
    sr: int = 24000,
) -> dict[str, Any]:
    parsed = converter.parse(score_path)
    melody = parsed.parts[0]
    for part in parsed.parts:
        name = (part.partName or "").lower()
        if any(token in name for token in ("soprano", "melody", "voice", "vocal")):
            melody = part
            break
    seconds_per_quarter = 60.0 / bpm
    duration = float(parsed.highestTime) * seconds_per_quarter + 0.25
    audio = np.zeros(int(duration * sr) + 1, dtype=np.float32)
    rendered = 0
    for part in parsed.parts:
        if skip_melody and part is melody:
            continue
        for element in part.flatten().notes:
            pitches = element.pitches if hasattr(element, "pitches") else [element.pitch]
            start = int(float(element.offset) * seconds_per_quarter * sr)
            dur = float(element.quarterLength) * seconds_per_quarter
            for pitch in pitches:
                tone = synth_note(midi_to_hz(pitch.midi), dur, sr, velocity=0.12)
                end = min(len(audio), start + len(tone))
                audio[start:end] += tone[: end - start]
                rendered += 1
    peak = np.max(np.abs(audio)) or 1.0
    audio = 0.85 * audio / peak
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest_wav), audio, sr)
    return {"engine": "numpy-additive", "wav": str(dest_wav), "notes": rendered, "sr": sr}


def render_accompaniment(
    score_path: str,
    dest_wav: Path,
    dest_mid: Path,
    bpm: float,
) -> dict[str, Any]:
    parsed = converter.parse(score_path)
    melody = parsed.parts[0]
    for part in parsed.parts:
        name = (part.partName or "").lower()
        if any(token in name for token in ("soprano", "melody", "voice", "vocal")):
            melody = part
            break
    accompaniment = converter.parse(score_path)
    # Drop the melody part from the MIDI export when possible.
    keep = []
    for part in list(accompaniment.parts):
        name = (part.partName or "").lower()
        if part is accompaniment.parts[0] and any(
            token in name for token in ("soprano", "melody", "voice", "vocal", "")
        ):
            if len(accompaniment.parts) > 1:
                accompaniment.remove(part)
                continue
        keep.append(part)
    dest_mid.parent.mkdir(parents=True, exist_ok=True)
    accompaniment.write("midi", fp=str(dest_mid))

    fluidsynth = shutil.which("fluidsynth")
    soundfont = _find_soundfont()
    if fluidsynth and soundfont:
        cmd = [
            fluidsynth,
            "-ni",
            "-g",
            "0.7",
            "-F",
            str(dest_wav),
            "-r",
            "24000",
            str(soundfont),
            str(dest_mid),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and dest_wav.exists():
            return {
                "engine": "fluidsynth",
                "wav": str(dest_wav),
                "midi": str(dest_mid),
                "soundfont": str(soundfont),
            }
    return render_parts_numpy(score_path, dest_wav, bpm=bpm, skip_melody=True)


def _find_soundfont() -> Path | None:
    candidates = [
        Path("/opt/homebrew/share/soundfonts/default.sf2"),
        Path("/opt/homebrew/Cellar/fluid-synth"),
        Path("/usr/local/share/soundfonts/default.sf2"),
        Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
        Path("/usr/share/soundfonts/default.sf2"),
    ]
    for path in candidates:
        if path.is_file():
            return path
        if path.is_dir():
            found = list(path.rglob("*.sf2"))
            if found:
                return found[0]
    # pretty_midi ships TimGM6mb.sf2
    try:
        import pretty_midi

        pkg = Path(pretty_midi.__file__).resolve().parent
        bundled = pkg / "TimGM6mb.sf2"
        if bundled.exists():
            return bundled
    except Exception:
        pass
    extra = list(ASSETS_DIR.glob("*.sf2"))
    return extra[0] if extra else None


def load_mono(path: Path, sr: int = 24000) -> tuple[np.ndarray, int]:
    audio, file_sr = sf.read(str(path), always_2d=True)
    mono = audio.mean(axis=1).astype(np.float32)
    if file_sr != sr:
        duration = len(mono) / file_sr
        target_n = max(1, int(round(duration * sr)))
        x_old = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_n, endpoint=False)
        mono = np.interp(x_new, x_old, mono).astype(np.float32)
    return mono, sr


def mix_tracks(
    vocal_path: Path,
    accompaniment_path: Path,
    dest_wav: Path,
    vocal_gain: float = 1.0,
    accompaniment_gain: float = 0.55,
    sr: int = 24000,
) -> dict[str, Any]:
    vocal, _ = load_mono(vocal_path, sr)
    acc, _ = load_mono(accompaniment_path, sr)
    n = max(len(vocal), len(acc))
    mix = np.zeros(n, dtype=np.float32)
    mix[: len(acc)] += accompaniment_gain * acc
    mix[: len(vocal)] += vocal_gain * vocal
    peak = np.max(np.abs(mix)) or 1.0
    if peak > 0.99:
        mix = 0.99 * mix / peak
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest_wav), mix, sr)
    mp3 = dest_wav.with_suffix(".mp3")
    ffmpeg = shutil.which("ffmpeg")
    mp3_ok = False
    if ffmpeg:
        proc = subprocess.run(
            [ffmpeg, "-y", "-i", str(dest_wav), "-codec:a", "libmp3lame", "-q:a", "3", str(mp3)],
            capture_output=True,
            text=True,
        )
        mp3_ok = proc.returncode == 0 and mp3.exists()
    return {
        "wav": str(dest_wav),
        "mp3": str(mp3) if mp3_ok else None,
        "duration_sec": n / sr,
        "sr": sr,
    }


def render_guide_fallback(score: dict[str, Any], assigned: list[dict[str, Any]], dest_wav: Path) -> dict[str, Any]:
    """Deterministic hummed guide on the exact notes if SoulX is unavailable."""
    sr = 24000
    duration = score["duration_sec"] + 0.2
    audio = np.zeros(int(duration * sr) + 1, dtype=np.float32)
    assigned_by_slot = {item["slot"]: item for item in assigned}
    for slot in score["slots"]:
        lyric = assigned_by_slot[slot["index"]]
        for event_index in slot["event_indexes"]:
            event = score["events"][event_index]
            start = int(event["start_sec"] * sr)
            tone = synth_note(midi_to_hz(event["pitch"]), event["duration_sec"], sr, velocity=0.22)
            # Crude formant tilt so different vowels are slightly distinct.
            phones = "".join(lyric.get("phones") or [])
            if "IY" in phones or "IH" in phones:
                tone = np.convolve(tone, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")
            end = min(len(audio), start + len(tone))
            audio[start:end] += tone[: end - start]
    peak = np.max(np.abs(audio)) or 1.0
    audio = 0.9 * audio / peak
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest_wav), audio, sr)
    return {
        "engine": "local-guide-fallback",
        "wav": str(dest_wav),
        "warning": "SoulX-Singer was unavailable, so this is a note-exact hummed guide, not a sung lyric.",
    }


def pitch_track(path: Path, sr: int = 24000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Autocorrelation pitch tracker. Good enough to catch melody drift."""
    audio, _ = load_mono(path, sr)
    hop = int(0.02 * sr)
    win = int(0.04 * sr)
    fmin, fmax = 65.0, 1000.0
    min_lag = int(sr / fmax)
    max_lag = int(sr / fmin)
    times = []
    f0 = []
    voiced = []
    for start in range(0, max(1, len(audio) - win), hop):
        frame = audio[start : start + win]
        times.append((start + win / 2) / sr)
        if np.max(np.abs(frame)) < 0.01:
            f0.append(np.nan)
            voiced.append(False)
            continue
        frame = frame - np.mean(frame)
        corr = np.correlate(frame, frame, mode="full")[win - 1 :]
        corr[:min_lag] = 0
        lag = int(np.argmax(corr[min_lag:max_lag]) + min_lag)
        peak = corr[lag]
        if peak < 0.3 * (corr[0] + 1e-9):
            f0.append(np.nan)
            voiced.append(False)
        else:
            f0.append(sr / lag)
            voiced.append(True)
    return np.array(times), np.array(f0, dtype=np.float64), np.array(voiced)


def hz_to_midi(hz: np.ndarray) -> np.ndarray:
    out = np.full_like(hz, np.nan, dtype=np.float64)
    mask = np.isfinite(hz) & (hz > 0)
    out[mask] = 69 + 12 * np.log2(hz[mask] / 440.0)
    return out


def quality_gate(
    vocal_path: Path,
    score: dict[str, Any],
    lyrics_lines: list[str],
    dest_json: Path,
    max_median_cents: float = 80.0,
) -> dict[str, Any]:
    times, f0, voiced = pitch_track(vocal_path)
    midi = hz_to_midi(f0)
    deviations = []
    note_reports = []
    for event in score["events"]:
        if event["kind"] != "note":
            continue
        start = event["start_sec"]
        end = start + event["duration_sec"]
        mask = (times >= start) & (times < end) & np.isfinite(midi)
        if not np.any(mask):
            note_reports.append(
                {
                    "start_sec": start,
                    "expected_midi": event["pitch"],
                    "observed_midi": None,
                    "cents": None,
                    "voiced_frames": 0,
                }
            )
            continue
        observed = float(np.nanmedian(midi[mask]))
        cents = abs(observed - event["pitch"]) * 100.0
        deviations.append(cents)
        note_reports.append(
            {
                "start_sec": start,
                "expected_midi": event["pitch"],
                "observed_midi": observed,
                "cents": cents,
                "voiced_frames": int(np.sum(mask)),
            }
        )
    median_cents = float(np.median(deviations)) if deviations else None
    pitch_ok = median_cents is not None and median_cents <= max_median_cents

    asr = transcribe(vocal_path)
    lyric_text = " ".join(lyrics_lines)
    lyric_ok = None
    overlap = None
    if asr.get("text"):
        overlap = _token_overlap(lyric_text, asr["text"])
        lyric_ok = overlap >= 0.45

    report = {
        "ok": bool(pitch_ok and (lyric_ok is not False)),
        "pitch_ok": pitch_ok,
        "median_abs_cents": median_cents,
        "max_median_cents": max_median_cents,
        "notes_compared": len(deviations),
        "lyric_ok": lyric_ok,
        "lyric_overlap": overlap,
        "asr": asr,
        "notes": note_reports,
    }
    dest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _token_overlap(expected: str, heard: str) -> float:
    exp = {t.lower() for t in expected.replace("'", "").split() if t.isalpha() or t[:-1].isalpha()}
    got = {t.lower().strip(".,!?;:") for t in heard.split()}
    if not exp:
        return 0.0
    return len(exp & got) / len(exp)


def transcribe(path: Path) -> dict[str, Any]:
    local = _transcribe_local(path)
    if local.get("text"):
        return local
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return local if local.get("error") else {"engine": None, "text": None, "error": "OPENAI_API_KEY not set"}
    try:
        import httpx

        with path.open("rb") as handle:
            files = {"file": (path.name, handle, "audio/wav")}
            data = {"model": "whisper-1"}
            headers = {"Authorization": f"Bearer {api_key}"}
            with httpx.Client(timeout=120) as client:
                response = client.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers=headers,
                    data=data,
                    files=files,
                )
        if response.status_code >= 400:
            return {
                "engine": "openai-whisper",
                "text": None,
                "error": f"{response.status_code}: {response.text[:300]}",
            }
        payload = response.json()
        return {"engine": "openai-whisper", "text": payload.get("text"), "error": None}
    except Exception as exc:
        return {"engine": "openai-whisper", "text": None, "error": str(exc)}


def _transcribe_local(path: Path) -> dict[str, Any]:
    """Transcribe with a local Whisper checkpoint when one is already cached."""
    python = Path(__file__).resolve().parents[2] / "vendor" / "soulx-venv" / "bin" / "python"
    if not python.exists():
        return {"engine": None, "text": None, "error": "local Whisper environment missing"}
    script = r"""
import json, sys
import numpy as np
import soundfile as sf
import torch
from transformers import pipeline

wav = sys.argv[1]
audio, sr = sf.read(wav)
if getattr(audio, "ndim", 1) > 1:
    audio = audio.mean(axis=1)
device = "mps" if torch.backends.mps.is_available() else "cpu"
asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", device=device)
out = asr({"array": np.asarray(audio, dtype=np.float32), "sampling_rate": sr}, generate_kwargs={"language": "english", "task": "transcribe"})
print(json.dumps({"text": out.get("text")}))
"""
    try:
        proc = subprocess.run(
            [str(python), "-c", script, str(path)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[-500:]
            return {"engine": "local-whisper", "text": None, "error": err}
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        return {"engine": "local-whisper", "text": payload.get("text"), "error": None}
    except Exception as exc:
        return {"engine": "local-whisper", "text": None, "error": str(exc)}


def ace_music_generate(
    caption: str,
    lyrics: str,
    dest_dir: Path,
    abc: str | None = None,
    duration_sec: float | None = None,
) -> dict[str, Any]:
    """Optional hosted restyle. Melody is only a soft ABC guide."""
    import time
    import uuid

    import httpx

    key = os.environ.get("ACE_API_KEY")
    if not key:
        raise RuntimeError("ACE_API_KEY is not set. Hosted ACE Music generation is optional.")
    dest_dir.mkdir(parents=True, exist_ok=True)
    headers = {
        "Authorization": f"Bearer {key}",
        "Idempotency-Key": str(uuid.uuid4()),
        "Content-Type": "application/json",
    }
    params: dict[str, Any] = {
        "model": "acemusic1.1-preview" if abc else "acemusic1.0",
        "caption": caption,
        "lyrics": lyrics,
        "formats": ["mp3", "wav"],
    }
    if abc:
        params["abc"] = abc
    if duration_sec:
        params["duration_sec"] = max(30, min(360, int(round(duration_sec))))
    with httpx.Client(timeout=120) as client:
        submit = client.post(
            "https://api.acemusic.ai/v1/tasks",
            headers=headers,
            json={"capability": "song_generate", "params": params},
        )
        submit.raise_for_status()
        task_id = submit.json()["task_id"]
        deadline = time.time() + 600
        task = {"status": "queued"}
        while time.time() < deadline:
            poll = client.get(
                f"https://api.acemusic.ai/v1/tasks/{task_id}",
                headers={"Authorization": f"Bearer {key}"},
            )
            poll.raise_for_status()
            task = poll.json()
            if task.get("status") in {"succeeded", "failed"}:
                break
            time.sleep(5)
        if task.get("status") != "succeeded":
            raise RuntimeError(json.dumps(task.get("error") or task)[:800])
        song = task["result"]["songs"][0]
        saved = {}
        for field, name in (("wav_url", "ace_song.wav"), ("audio_url", "ace_song.mp3")):
            url = song.get(field)
            if not url:
                continue
            audio = client.get(url)
            audio.raise_for_status()
            path = dest_dir / name
            path.write_bytes(audio.content)
            saved[name] = str(path)
    return {"engine": "ace-music", "task_id": task_id, "files": saved, "warning": "ACE Music treats ABC as a soft guide; the melody may drift."}
