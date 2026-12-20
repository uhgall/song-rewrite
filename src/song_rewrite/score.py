from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from music21 import converter, instrument, key, meter, note, stream, tempo

from .paths import SONGS_DIR
from .phonetics import last_word, line_syllables, rhyme_key, soulx_phone_token, tokenize_line

PUNCT_LINE_END = re.compile(r"[.!?;:]$")
BUILTIN_SONGS = {
    "amazing_grace": {
        "id": "amazing_grace",
        "title": "Amazing Grace",
        "tune": "NEW BRITAIN",
        "language": "en",
        "path": SONGS_DIR / "amazing_grace.musicxml",
        "meta_path": SONGS_DIR / "amazing_grace.json",
        "license": "Public domain. Words: John Newton, 1779. Tune: anonymous, 1829. SATB setting from Timeless Truths via SolaFaKit.",
        "default_bpm": 84,
        "line_syllables": [8, 6, 8, 6],
    }
}


def _is_lexicon_word(token: str) -> bool:
    import pronouncing

    clean = re.sub(r"[^a-z']", "", token.lower())
    return bool(clean) and bool(pronouncing.phones_for_word(clean))


def _is_lexicon_prefix(token: str) -> bool:
    import pronouncing

    clean = re.sub(r"[^a-z']", "", token.lower())
    if len(clean) < 2:
        return False
    for word in pronouncing.cmudict.dict():
        if word.startswith(clean) and word != clean:
            return True
    return False


_PREFIX_CACHE: set[str] | None = None


def _prefix_set() -> set[str]:
    global _PREFIX_CACHE
    if _PREFIX_CACHE is None:
        import pronouncing

        prefixes: set[str] = set()
        for word in pronouncing.cmudict.dict():
            for i in range(2, len(word)):
                prefixes.add(word[:i])
        _PREFIX_CACHE = prefixes
    return _PREFIX_CACHE


def reconstruct_slot_words(slots: list[dict[str, Any]]) -> None:
    """Glue MusicXML lyric fragments such as A / maz / ing into words."""
    current = ""
    current_slots: list[int] = []

    def flush() -> None:
        nonlocal current, current_slots
        if not current_slots:
            return
        word = current
        for i, slot_index in enumerate(current_slots):
            slots[slot_index]["word"] = word
            slots[slot_index]["word_start"] = i == 0
        current = ""
        current_slots = []

    for slot in slots:
        piece = slot.get("lyric") or ""
        clean = re.sub(r"[^A-Za-z']", "", piece)
        if not clean:
            continue
        if not current:
            current = clean
            current_slots = [slot["index"]]
            if re.search(r"[.!?;:,]$", piece):
                flush()
            continue
        candidate = current + clean
        prev_complete = _is_lexicon_word(current)
        piece_complete = _is_lexicon_word(clean)
        should_glue = False
        # Join A+maz+ing even though "maz" is in CMU, but do not join now+I.
        if _is_lexicon_word(candidate):
            should_glue = True
        elif candidate.lower() in _prefix_set() and (
            not prev_complete or not piece_complete or clean[0].islower()
        ):
            should_glue = True
        elif clean[0].islower() and not prev_complete:
            should_glue = True
        elif clean[0].islower() and not piece_complete:
            should_glue = True
        if should_glue:
            current = candidate
            current_slots.append(slot["index"])
            if re.search(r"[.!?;:,]$", piece):
                flush()
        else:
            flush()
            current = clean
            current_slots = [slot["index"]]
            if re.search(r"[.!?;:,]$", piece):
                flush()
    flush()
    for slot in slots:
        slot.setdefault("word", slot.get("clean") or "")
        slot.setdefault("word_start", True)


def list_builtin_songs() -> list[dict[str, Any]]:
    songs = []
    for song in BUILTIN_SONGS.values():
        item = dict(song)
        item.pop("path", None)
        item.pop("meta_path", None)
        item["available"] = Path(song["path"]).exists()
        songs.append(item)
    return songs


def resolve_score_path(song_id: str | None = None, score_path: str | None = None) -> Path:
    if score_path:
        path = Path(score_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Score not found: {path}")
        return path
    if not song_id:
        song_id = "amazing_grace"
    if song_id not in BUILTIN_SONGS:
        known = ", ".join(BUILTIN_SONGS)
        raise FileNotFoundError(f"Unknown song_id '{song_id}'. Built-in songs: {known}")
    path = Path(BUILTIN_SONGS[song_id]["path"])
    if not path.exists():
        raise FileNotFoundError(f"Built-in score missing: {path}")
    return path


def _lyric_text(n: note.Note) -> str | None:
    if n.lyrics:
        texts = []
        for lyric in n.lyrics:
            if lyric.number in (None, 1) and lyric.text:
                texts.append(lyric.text.strip())
        if texts:
            return texts[0]
        if n.lyrics[0].text:
            return n.lyrics[0].text.strip()
    if n.lyric:
        return str(n.lyric).strip()
    return None


def _pick_melody_part(score: stream.Score) -> stream.Part:
    named = []
    for part in score.parts:
        name = (part.partName or "").lower()
        named.append((name, part))
        if any(token in name for token in ("soprano", "melody", "voice", "vocal")):
            return part
    # Prefer the first part that actually carries lyrics.
    for part in score.parts:
        for n in part.flatten().notes:
            if isinstance(n, note.Note) and _lyric_text(n):
                return part
    return score.parts[0]


def _time_signature(score: stream.Score) -> tuple[int, int]:
    ts = score.flatten().getElementsByClass(meter.TimeSignature)
    if ts:
        return int(ts[0].numerator), int(ts[0].denominator)
    return 4, 4


def _key_name(score: stream.Score) -> str:
    keys = list(score.flatten().getElementsByClass(key.KeySignature))
    if keys:
        try:
            return keys[0].asKey().name
        except Exception:
            return str(keys[0])
    return "C major"


def _bpm(score: stream.Score, default: float) -> float:
    marks = list(score.flatten().getElementsByClass(tempo.MetronomeMark))
    for mark in marks:
        if mark.number:
            return float(mark.number)
    return default


def load_score(
    song_id: str | None = None,
    score_path: str | None = None,
    bpm: float | None = None,
) -> dict[str, Any]:
    path = resolve_score_path(song_id, score_path)
    parsed = converter.parse(str(path))
    melody = _pick_melody_part(parsed)
    numerator, denominator = _time_signature(parsed)
    default_bpm = 84.0
    if song_id and song_id in BUILTIN_SONGS:
        default_bpm = float(BUILTIN_SONGS[song_id]["default_bpm"])
    used_bpm = float(bpm or _bpm(parsed, default_bpm))
    seconds_per_quarter = 60.0 / used_bpm

    events: list[dict[str, Any]] = []
    cursor = 0.0
    for element in melody.flatten().notesAndRests:
        ql = float(element.quarterLength)
        start = float(element.offset)
        duration_ql = ql
        item: dict[str, Any] = {
            "offset_ql": start,
            "duration_ql": duration_ql,
            "start_sec": start * seconds_per_quarter,
            "duration_sec": duration_ql * seconds_per_quarter,
            "measure": int(element.measureNumber or 0),
            "beat": float(element.beat) if element.beat is not None else 1.0,
        }
        if isinstance(element, note.Rest):
            item.update({"kind": "rest", "pitch": 0, "lyric": None, "tie": None})
        else:
            pitch = element.pitches[-1].midi if hasattr(element, "pitches") else element.pitch.midi
            tie = element.tie.type if getattr(element, "tie", None) else None
            item.update(
                {
                    "kind": "note",
                    "pitch": int(pitch),
                    "lyric": _lyric_text(element) if isinstance(element, note.Note) else None,
                    "tie": tie,
                    "pitch_name": element.pitches[-1].nameWithOctave
                    if hasattr(element, "pitches")
                    else element.pitch.nameWithOctave,
                }
            )
        events.append(item)
        cursor = max(cursor, start + duration_ql)

    slots = _slots_from_events(events, numerator)
    reconstruct_slot_words(slots)
    line_syllables = None
    if song_id and song_id in BUILTIN_SONGS:
        line_syllables = BUILTIN_SONGS[song_id].get("line_syllables")
    lines = _lines_from_slots(slots, line_syllables=line_syllables)
    title = None
    if parsed.metadata and parsed.metadata.title:
        title = parsed.metadata.title
    if not title and song_id and song_id in BUILTIN_SONGS:
        title = BUILTIN_SONGS[song_id]["title"]

    accompaniment_parts = []
    melody_id = id(melody)
    for part in parsed.parts:
        if id(part) == melody_id:
            continue
        accompaniment_parts.append(part.partName or "part")

    return {
        "song_id": song_id,
        "title": title or path.stem,
        "path": str(path),
        "melody_part": melody.partName or "melody",
        "accompaniment_parts": accompaniment_parts,
        "bpm": used_bpm,
        "time_signature": f"{numerator}/{denominator}",
        "beats_per_bar": numerator,
        "key": _key_name(parsed),
        "duration_ql": cursor,
        "duration_sec": cursor * seconds_per_quarter,
        "events": events,
        "slots": slots,
        "lines": lines,
        "original_lyrics": [line["text"] for line in lines],
        "rhyme_scheme": _rhyme_scheme(lines),
    }


def _is_strong_beat(beat: float, beats_per_bar: int) -> bool:
    # Beat 1 is always strong. In 4/4, beat 3 is secondary-strong.
    if abs(beat - 1.0) < 0.08:
        return True
    if beats_per_bar == 4 and abs(beat - 3.0) < 0.08:
        return True
    return False


def _slots_from_events(events: list[dict[str, Any]], beats_per_bar: int) -> list[dict[str, Any]]:
    slots: list[dict[str, Any]] = []
    i = 0
    while i < len(events):
        event = events[i]
        if event["kind"] == "rest":
            i += 1
            continue
        lyric = event.get("lyric")
        notes = [event]
        j = i + 1
        # Consume unlabeled continuation notes and ties as a melisma of this syllable.
        while j < len(events):
            nxt = events[j]
            if nxt["kind"] == "rest":
                break
            if nxt.get("lyric"):
                break
            notes.append(nxt)
            j += 1
        if not lyric:
            # Leading notes with no lyric: treat as pickup melisma with empty text.
            lyric = ""
        duration_ql = sum(n["duration_ql"] for n in notes)
        start = notes[0]
        strong = _is_strong_beat(start["beat"], beats_per_bar) or duration_ql >= 1.5
        slots.append(
            {
                "index": len(slots),
                "lyric": lyric,
                "clean": re.sub(r"[^A-Za-z']", "", lyric),
                "pitches": [n["pitch"] for n in notes],
                "pitch_names": [n.get("pitch_name") for n in notes],
                "duration_ql": duration_ql,
                "start_sec": start["start_sec"],
                "duration_sec": sum(n["duration_sec"] for n in notes),
                "beat": start["beat"],
                "measure": start["measure"],
                "stressed": bool(strong),
                "melisma": len(notes) > 1,
                "note_count": len(notes),
                "event_indexes": list(range(i, j)),
            }
        )
        i = j
    return slots


def _line_text(slots: list[dict[str, Any]]) -> str:
    words: list[str] = []
    current_word = ""
    current_punct = ""
    for slot in slots:
        lyric = slot.get("lyric") or ""
        punct = re.sub(r"[A-Za-z']", "", lyric)
        if slot.get("word_start", True):
            if current_word:
                words.append(current_word + current_punct)
            current_word = slot.get("word") or re.sub(r"[^A-Za-z']", "", lyric)
            current_punct = punct
        else:
            current_punct = punct or current_punct
    if current_word:
        words.append(current_word + current_punct)
    return " ".join(words)


def _make_line(index: int, current: list[dict[str, Any]]) -> dict[str, Any]:
    text = _line_text(current)
    end_word = last_word(text)
    return {
        "index": index,
        "text": text,
        "slot_indexes": [s["index"] for s in current],
        "syllables": len(current),
        "stress_pattern": "".join("S" if s["stressed"] else "w" for s in current),
        "end_word": end_word,
        "rhyme_key": rhyme_key(end_word) if end_word else None,
    }


def _lines_from_slots(
    slots: list[dict[str, Any]],
    line_syllables: list[int] | None = None,
) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    if line_syllables:
        cursor = 0
        for count in line_syllables:
            chunk = slots[cursor : cursor + count]
            if len(chunk) != count:
                raise ValueError(
                    f"Line plan {line_syllables} does not match {len(slots)} syllable slots."
                )
            lines.append(_make_line(len(lines), chunk))
            cursor += count
        if cursor != len(slots):
            raise ValueError(
                f"Line plan covers {cursor} slots, but the score has {len(slots)}."
            )
        return lines

    current: list[dict[str, Any]] = []
    for slot in slots:
        current.append(slot)
        lyric = slot.get("lyric") or ""
        if PUNCT_LINE_END.search(lyric) or lyric.endswith(","):
            lines.append(_make_line(len(lines), current))
            current = []
    if current:
        lines.append(_make_line(len(lines), current))
    return lines


def regroup_lines(score: dict[str, Any], line_syllables: list[int]) -> dict[str, Any]:
    score = dict(score)
    score["lines"] = _lines_from_slots(score["slots"], line_syllables=line_syllables)
    score["original_lyrics"] = [line["text"] for line in score["lines"]]
    score["rhyme_scheme"] = _rhyme_scheme(score["lines"])
    score["line_syllables"] = line_syllables
    return score


def _rhyme_scheme(lines: list[dict[str, Any]]) -> str:
    labels: dict[str, str] = {}
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    scheme = []
    next_letter = 0
    for line in lines:
        key_ = line.get("rhyme_key") or f"line{line['index']}"
        if key_ not in labels:
            labels[key_] = letters[next_letter] if next_letter < len(letters) else f"R{next_letter}"
            next_letter += 1
        scheme.append(labels[key_])
    return "".join(scheme)


def template_from_score(score: dict[str, Any]) -> dict[str, Any]:
    lines = []
    for line in score["lines"]:
        slot_objs = [score["slots"][i] for i in line["slot_indexes"]]
        lines.append(
            {
                "index": line["index"],
                "original": line["text"],
                "syllables": line["syllables"],
                "stress_pattern": line["stress_pattern"],
                "stressed_slots": [i for i, s in enumerate(slot_objs) if s["stressed"]],
                "rhyme_label": score["rhyme_scheme"][line["index"]],
                "end_word": line["end_word"],
                "slots": [
                    {
                        "slot": s["index"],
                        "original": s["lyric"],
                        "stressed": s["stressed"],
                        "melisma": s["melisma"],
                        "duration_ql": s["duration_ql"],
                        "pitches": s["pitches"],
                    }
                    for s in slot_objs
                ],
            }
        )
    return {
        "title": score["title"],
        "bpm": score["bpm"],
        "time_signature": score["time_signature"],
        "key": score["key"],
        "rhyme_scheme": score["rhyme_scheme"],
        "line_count": len(lines),
        "lines": lines,
        "instructions": (
            "Write one English line per template line. Match the syllable count exactly. "
            "Put stressed syllables on S slots. Keep the rhyme scheme. "
            "Do not copy the original wording."
        ),
    }


def apply_lyrics_to_slots(score: dict[str, Any], lyrics_lines: list[str]) -> list[dict[str, Any]]:
    if len(lyrics_lines) != len(score["lines"]):
        raise ValueError(
            f"Expected {len(score['lines'])} lines, got {len(lyrics_lines)}."
        )
    assigned: list[dict[str, Any]] = []
    for line, text in zip(score["lines"], lyrics_lines):
        syllables = line_syllables(text)
        expected = line["syllables"]
        if len(syllables) != expected:
            raise ValueError(
                f"Line {line['index'] + 1} has {len(syllables)} syllables, expected {expected}: {text}"
            )
        words = tokenize_line(text)
        # Rebuild display syllables from the written words when counts match.
        display = _display_syllables(text, expected)
        for slot_index, syl, shown in zip(line["slot_indexes"], syllables, display):
            assigned.append(
                {
                    "slot": slot_index,
                    "text": shown,
                    "word": syl["word"],
                    "phones": syl["phones"],
                    "stress": syl["stress"],
                    "soulx_phoneme": soulx_phone_token(syl["phones"]),
                }
            )
    return assigned


def _display_syllables(text: str, expected: int) -> list[str]:
    """Best-effort sung text per slot. Falls back to the whole word on each of its slots."""
    words = tokenize_line(text)
    out: list[str] = []
    for word in words:
        n = len(line_syllables(word))
        if n == 1:
            out.append(word)
        else:
            # Keep the written word on the first slot and continuation marks after.
            out.append(word)
            out.extend(["_"] * (n - 1))
    if len(out) != expected:
        # Fall back to one token per phonetic syllable using the word itself.
        out = []
        for word in words:
            n = len(line_syllables(word))
            out.extend([word] * n)
    if len(out) != expected:
        out = (out + ["_"] * expected)[:expected]
    return out


def write_new_score(
    source_path: str,
    assigned: list[dict[str, Any]],
    score: dict[str, Any],
    dest_xml: Path,
    dest_mid: Path,
) -> None:
    parsed = converter.parse(source_path)
    melody = _pick_melody_part(parsed)
    slot_by_event: dict[int, dict[str, Any]] = {}
    for slot, lyric in zip(score["slots"], assigned):
        first = True
        for event_index in slot["event_indexes"]:
            slot_by_event[event_index] = {**lyric, "first": first, "melisma": slot["melisma"]}
            first = False

    event_i = 0
    for element in melody.flatten().notesAndRests:
        if isinstance(element, note.Rest):
            event_i += 1
            continue
        info = slot_by_event.get(event_i)
        if isinstance(element, note.Note) and info:
            if info["first"]:
                element.lyrics = []
                element.addLyric(info["text"] if info["text"] != "_" else info["word"])
            else:
                element.lyrics = []
        event_i += 1

    dest_xml.parent.mkdir(parents=True, exist_ok=True)
    parsed.write("musicxml", fp=str(dest_xml))
    parsed.write("midi", fp=str(dest_mid))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
