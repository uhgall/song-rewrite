from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .paths import ASSETS_DIR, PROJECT_ROOT
from .phonetics import soulx_phone_token

SPACE_ID = "Soul-AILab/SoulX-Singer"
SOULX_ROOT = PROJECT_ROOT / "vendor" / "SoulX-Singer"
SOULX_PYTHON = PROJECT_ROOT / "vendor" / "soulx-venv" / "bin" / "python"
SOULX_MODEL = SOULX_ROOT / "pretrained_models" / "SoulX-Singer" / "model.pt"
SOULX_CONFIG = SOULX_ROOT / "soulxsinger" / "config" / "soulxsinger.yaml"
SOULX_PHONESET = SOULX_ROOT / "soulxsinger" / "utils" / "phoneme" / "phone_set.json"


def build_target_metadata(score: dict[str, Any], assigned: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build SoulX-Singer score metadata from the template slots and new syllables."""
    events = score["events"]
    assigned_by_slot = {item["slot"]: item for item in assigned}

    tokens_text: list[str] = []
    tokens_phone: list[str] = []
    tokens_dur: list[str] = []
    tokens_pitch: list[str] = []
    tokens_type: list[str] = []

    def add(text: str, phone: str, dur: float, pitch: int, ntype: int) -> None:
        tokens_text.append(text)
        tokens_phone.append(phone)
        tokens_dur.append(f"{dur:.3f}")
        tokens_pitch.append(str(int(pitch)))
        tokens_type.append(str(int(ntype)))

    slot_i = 0
    event_i = 0
    slots = score["slots"]
    while event_i < len(events):
        event = events[event_i]
        if event["kind"] == "rest":
            add("<SP>", "<SP>", event["duration_sec"], 0, 1)
            event_i += 1
            continue
        slot = slots[slot_i]
        lyric = assigned_by_slot[slot["index"]]
        sung = lyric["text"] if lyric["text"] != "_" else lyric["word"]
        phone = lyric.get("soulx_phoneme") or soulx_phone_token(lyric["phones"])
        first = True
        for idx in slot["event_indexes"]:
            note_event = events[idx]
            add(
                sung,
                phone,
                note_event["duration_sec"],
                note_event["pitch"],
                2 if first else 3,
            )
            first = False
            event_i = idx + 1
        slot_i += 1

    start_ms = 0
    end_ms = int(round(score["duration_sec"] * 1000))
    return [
        {
            "index": f"vocal_{start_ms}_{end_ms}",
            "language": "English",
            "time": [start_ms, end_ms],
            "duration": " ".join(tokens_dur),
            "text": " ".join(tokens_text),
            "phoneme": " ".join(tokens_phone),
            "note_pitch": " ".join(tokens_pitch),
            "note_type": " ".join(tokens_type),
        }
    ]


def write_placeholder_wav(path: Path, duration_sec: float, sample_rate: int = 24000) -> None:
    import numpy as np
    import soundfile as sf

    n = max(1, int(duration_sec * sample_rate))
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(n, dtype=np.float32), sample_rate)


def local_soulx_ready() -> bool:
    return SOULX_PYTHON.exists() and SOULX_MODEL.exists() and SOULX_CONFIG.exists()


def _prepare_prompt(
    work_dir: Path,
    prompt_audio: str | None,
) -> tuple[Path, Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    prompt_meta_src = ASSETS_DIR / "en_prompt.json"
    prompt_wav = Path(prompt_audio) if prompt_audio else ASSETS_DIR / "en_prompt.wav"
    if not prompt_wav.exists():
        raise FileNotFoundError(
            f"Reference singing audio missing: {prompt_wav}. "
            "Place a short dry English singing clip there."
        )
    prompt_meta = work_dir / "prompt_metadata.json"
    shutil.copy(prompt_meta_src, prompt_meta)
    return prompt_wav, prompt_meta, prompt_meta_src


def _local_device() -> str:
    override = os.environ.get("SOULX_DEVICE")
    if override:
        return override
    probe = subprocess.run(
        [
            str(SOULX_PYTHON),
            "-c",
            "import torch; print('mps' if torch.backends.mps.is_available() else 'cpu')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    device = (probe.stdout or "").strip()
    return device if device in {"mps", "cpu", "cuda"} else "cpu"


def render_soulx_local(
    score: dict[str, Any],
    assigned: list[dict[str, Any]],
    dest_wav: Path,
    work_dir: Path,
    prompt_audio: str | None = None,
) -> dict[str, Any]:
    if not local_soulx_ready():
        raise RuntimeError(
            "Local SoulX-Singer is not installed. Expected "
            f"{SOULX_PYTHON} and {SOULX_MODEL}."
        )
    metadata = build_target_metadata(score, assigned)
    meta_path = work_dir / "target_metadata.json"
    work_dir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    prompt_wav, prompt_meta, _ = _prepare_prompt(work_dir, prompt_audio)
    save_dir = work_dir / "local"
    save_dir.mkdir(parents=True, exist_ok=True)
    device = _local_device()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SOULX_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    cmd = [
        str(SOULX_PYTHON),
        "-m",
        "cli.inference",
        "--device",
        device,
        "--model_path",
        str(SOULX_MODEL),
        "--config",
        str(SOULX_CONFIG),
        "--prompt_wav_path",
        str(prompt_wav),
        "--prompt_metadata_path",
        str(prompt_meta),
        "--target_metadata_path",
        str(meta_path),
        "--phoneset_path",
        str(SOULX_PHONESET),
        "--save_dir",
        str(save_dir),
        "--pitch_shift",
        "0",
        "--control",
        "score",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(SOULX_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    generated = save_dir / "generated.wav"
    if proc.returncode != 0 or not generated.exists():
        detail = (proc.stderr or proc.stdout or "").strip()[-2000:]
        raise RuntimeError(
            f"Local SoulX-Singer failed on {device} (exit {proc.returncode}). {detail}"
        )
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(generated, dest_wav)
    return {
        "engine": "soulx-singer-local",
        "wav": str(dest_wav),
        "metadata": str(meta_path),
        "control": "score",
        "device": device,
    }


def render_soulx_space(
    score: dict[str, Any],
    assigned: list[dict[str, Any]],
    dest_wav: Path,
    work_dir: Path,
    seed: int = 12306,
    prompt_audio: str | None = None,
) -> dict[str, Any]:
    from gradio_client import Client, handle_file

    metadata = build_target_metadata(score, assigned)
    meta_path = work_dir / "target_metadata.json"
    work_dir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    prompt_wav, prompt_meta, _ = _prepare_prompt(work_dir, prompt_audio)

    # The Space still expects a target waveform even when metadata is supplied.
    from .audio import render_guide_fallback

    target_guide = work_dir / "target_guide.wav"
    render_guide_fallback(score, assigned, target_guide)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    client = Client(SPACE_ID, token=token, httpx_kwargs={"timeout": 300.0})
    result = client.predict(
        handle_file(str(prompt_wav)),
        handle_file(str(target_guide)),
        handle_file(str(prompt_meta)),
        handle_file(str(meta_path)),
        "score",
        False,
        0,
        seed,
        "English",
        "English",
        False,
        False,
        api_name="/synthesis_function",
    )
    generated = result[0] if result else None
    if not generated:
        raise RuntimeError(
            "SoulX-Singer Space returned no audio. Anonymous ZeroGPU quota may be exhausted. "
            "Install local SoulX-Singer or set HF_TOKEN."
        )
    src = Path(generated if isinstance(generated, str) else generated.get("path") or generated)
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dest_wav)
    returned_meta = result[2] if len(result) > 2 else None
    if returned_meta:
        try:
            shutil.copy(returned_meta, work_dir / "returned_target_metadata.json")
        except Exception:
            pass
    return {
        "engine": "soulx-singer-space",
        "wav": str(dest_wav),
        "metadata": str(meta_path),
        "control": "score",
        "seed": seed,
    }


def render_soulx(
    score: dict[str, Any],
    assigned: list[dict[str, Any]],
    dest_wav: Path,
    work_dir: Path,
    seed: int = 12306,
    prompt_audio: str | None = None,
    engine: str = "auto",
) -> dict[str, Any]:
    if engine not in {"auto", "local", "space"}:
        raise ValueError("engine must be auto, local, or space")
    errors: list[str] = []
    if engine in {"auto", "local"}:
        if local_soulx_ready():
            try:
                return render_soulx_local(
                    score, assigned, dest_wav, work_dir, prompt_audio=prompt_audio
                )
            except Exception as exc:
                if engine == "local":
                    raise
                errors.append(f"local: {exc}")
        elif engine == "local":
            raise RuntimeError(
                "Local SoulX-Singer is not installed. Expected "
                f"{SOULX_PYTHON} and {SOULX_MODEL}."
            )
    if engine in {"auto", "space"}:
        try:
            return render_soulx_space(
                score,
                assigned,
                dest_wav,
                work_dir,
                seed=seed,
                prompt_audio=prompt_audio,
            )
        except Exception as exc:
            errors.append(f"space: {exc}")
            raise RuntimeError(
                "Sung vocal synthesis failed. " + " | ".join(errors)
            ) from exc
    raise RuntimeError("Sung vocal synthesis failed. " + " | ".join(errors))
