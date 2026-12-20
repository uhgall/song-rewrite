from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from .phonetics import last_word, line_syllables, rhyme_key, rhymes, tokenize_line
from .score import template_from_score

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = os.environ.get("SONG_REWRITE_MODEL", "google/gemini-4-neon")
# Claude Sonnet 5.5 is geo-blocked on this account; Gemini 4 Neon answered.


class LyricsError(RuntimeError):
    pass


def _api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise LyricsError(
            "OPENROUTER_API_KEY is not set. Set it in the environment or in "
            "the project .env file, or call set_lyrics with your own lines."
        )
    return key


def chat(messages: list[dict[str, str]], model: str | None = None, temperature: float = 0.8) -> str:
    payload = {
        "model": model or DEFAULT_MODEL,
        "temperature": temperature,
        "messages": messages,
    }
    headers = {
        "Authorization": f"Bearer {_api_key()}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://localhost/song-rewrite",
        "X-Title": "song-rewrite",
    }
    with httpx.Client(timeout=120) as client:
        response = client.post(OPENROUTER_URL, headers=headers, json=payload)
        if response.status_code >= 400:
            raise LyricsError(f"OpenRouter error {response.status_code}: {response.text[:500]}")
        data = response.json()
    try:
        return data["choices"][0]["message"]["content"]
    except Exception as exc:
        raise LyricsError(f"Unexpected OpenRouter response: {data}") from exc


def parse_lines(text: str, expected: int) -> list[str]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json|text)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "lines" in parsed:
            parsed = parsed["lines"]
        if isinstance(parsed, list):
            lines = [str(item).strip() for item in parsed if str(item).strip()]
            if len(lines) == expected:
                return lines
    except json.JSONDecodeError:
        pass
    lines = []
    for line in raw.splitlines():
        cleaned = re.sub(r"^\s*\d+[\).\:-]\s*", "", line).strip()
        if cleaned:
            lines.append(cleaned)
    if len(lines) != expected:
        raise LyricsError(
            f"Model returned {len(lines)} lines, expected {expected}. Raw output:\n{text}"
        )
    return lines


def draft_prompt(template: dict[str, Any], brief: dict[str, Any]) -> str:
    spec = []
    for line in template["lines"]:
        spec.append(
            f"{line['index'] + 1}. syllables={line['syllables']} "
            f"stress={line['stress_pattern']} rhyme={line['rhyme_label']} "
            f"original=\"{line['original']}\""
        )
    names = brief.get("must_include") or []
    return (
        "Write alternative English lyrics for a public-domain song.\n"
        "Return ONLY a JSON array of strings, one string per line, no commentary.\n"
        "Match each line's syllable count exactly. Prefer natural speech stress on S slots.\n"
        "Keep the rhyme scheme. Do not reuse the original lines.\n"
        "Avoid forced rhymes and inverted syntax.\n\n"
        f"Topic: {brief.get('topic') or 'unspecified'}\n"
        f"Tone: {brief.get('tone') or 'singable and clear'}\n"
        f"Must include: {', '.join(names) if names else 'none'}\n"
        f"Extra instructions: {brief.get('notes') or 'none'}\n\n"
        "Template:\n" + "\n".join(spec)
    )


def write_lyrics(
    score: dict[str, Any],
    brief: dict[str, Any],
    model: str | None = None,
) -> dict[str, Any]:
    template = template_from_score(score)
    content = chat(
        [
            {
                "role": "system",
                "content": "You write singable English lyrics that obey meter and rhyme exactly.",
            },
            {"role": "user", "content": draft_prompt(template, brief)},
        ],
        model=model,
    )
    lines = parse_lines(content, template["line_count"])
    return {"lines": lines, "model": model or DEFAULT_MODEL, "raw": content}


def repair_lyrics(
    score: dict[str, Any],
    brief: dict[str, Any],
    lines: list[str],
    report: dict[str, Any],
    model: str | None = None,
) -> dict[str, Any]:
    failing = [item for item in report["lines"] if not item["ok"]]
    if not failing:
        return {"lines": lines, "repaired": [], "model": model or DEFAULT_MODEL}
    template = template_from_score(score)
    problems = []
    for item in failing:
        problems.append(
            {
                "line": item["index"] + 1,
                "current": item["text"],
                "errors": item["errors"],
                "need_syllables": template["lines"][item["index"]]["syllables"],
                "stress": template["lines"][item["index"]]["stress_pattern"],
                "rhyme": template["lines"][item["index"]]["rhyme_label"],
            }
        )
    prompt = (
        "Repair only the failing lyric lines. Return ONLY a JSON array of ALL lines "
        f"({template['line_count']} strings), keeping passing lines unchanged.\n"
        f"Topic: {brief.get('topic')}\nTone: {brief.get('tone')}\n"
        f"Current lines: {json.dumps(lines, indent=2)}\n"
        f"Failures: {json.dumps(problems, indent=2)}\n"
        f"Rhyme scheme: {template['rhyme_scheme']}\n"
    )
    content = chat(
        [
            {
                "role": "system",
                "content": "You repair singable lyrics so they match syllable counts, stress, and rhyme.",
            },
            {"role": "user", "content": prompt},
        ],
        model=model,
        temperature=0.5,
    )
    new_lines = parse_lines(content, template["line_count"])
    return {
        "lines": new_lines,
        "repaired": [item["index"] for item in failing],
        "model": model or DEFAULT_MODEL,
        "raw": content,
    }


def check_lyrics(score: dict[str, Any], lines: list[str]) -> dict[str, Any]:
    template = template_from_score(score)
    expected_n = template["line_count"]
    line_reports = []
    ok = True
    if len(lines) != expected_n:
        return {
            "ok": False,
            "errors": [f"Expected {expected_n} lines, got {len(lines)}."],
            "lines": [],
        }

    rhyme_groups: dict[str, list[tuple[int, str]]] = {}
    for spec, text in zip(template["lines"], lines):
        errors: list[str] = []
        warnings: list[str] = []
        syllables = line_syllables(text)
        if len(syllables) != spec["syllables"]:
            errors.append(
                f"syllable count {len(syllables)} != {spec['syllables']}"
            )
        else:
            for slot_i, (slot, syl) in enumerate(zip(spec["slots"], syllables)):
                if slot["stressed"] and syl["stress"] == 0 and syl["word"] not in {
                    "a",
                    "the",
                    "of",
                    "to",
                    "and",
                    "in",
                    "on",
                    "for",
                }:
                    # Weak syllable on a strong slot is a warning unless it is a function word.
                    warnings.append(
                        f"slot {slot_i + 1} is strong but '{syl['word']}' syllable is unstressed"
                    )
                if (not slot["stressed"]) and syl["stress"] == 1 and slot_i == 0:
                    warnings.append(
                        f"slot {slot_i + 1} is weak but '{syl['word']}' is stressed"
                    )
            oov = sorted({s["word"] for s in syllables if s["source"] != "cmu"})
            if oov:
                warnings.append("heuristic pronunciation for: " + ", ".join(oov))
        end = last_word(text)
        if not end:
            errors.append("line has no words")
        else:
            rhyme_groups.setdefault(spec["rhyme_label"], []).append((spec["index"], end))
        if text.strip().lower() == spec["original"].strip().lower():
            errors.append("line copies the original")
        line_ok = not errors
        ok = ok and line_ok
        line_reports.append(
            {
                "index": spec["index"],
                "text": text,
                "ok": line_ok,
                "errors": errors,
                "warnings": warnings,
                "syllables": len(syllables),
                "expected_syllables": spec["syllables"],
                "end_word": end,
                "rhyme_label": spec["rhyme_label"],
                "rhyme_key": rhyme_key(end) if end else None,
                "tokens": tokenize_line(text),
            }
        )

    rhyme_errors = []
    for label, members in rhyme_groups.items():
        if len(members) < 2:
            continue
        base_idx, base_word = members[0]
        for idx, word in members[1:]:
            if not rhymes(base_word, word):
                rhyme_errors.append(
                    f"lines {base_idx + 1} and {idx + 1} should rhyme ({label}): "
                    f"'{base_word}' / '{word}'"
                )
                line_reports[idx]["ok"] = False
                line_reports[idx]["errors"].append(
                    f"does not rhyme with line {base_idx + 1} ('{base_word}')"
                )
                ok = False

    return {
        "ok": ok,
        "rhyme_scheme": template["rhyme_scheme"],
        "rhyme_errors": rhyme_errors,
        "lines": line_reports,
        "failing_lines": [item["index"] for item in line_reports if not item["ok"]],
    }
