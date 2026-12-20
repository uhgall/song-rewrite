from __future__ import annotations

import re
from dataclasses import dataclass

import pronouncing

VOWELS = {
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "EH",
    "ER",
    "EY",
    "IH",
    "IY",
    "OW",
    "OY",
    "UH",
    "UW",
}

WORD_RE = re.compile(r"[A-Za-z']+")


@dataclass
class WordPhones:
    word: str
    phones: list[str]
    syllables: int
    stresses: list[int]
    source: str


def normalize_word(word: str) -> str:
    return re.sub(r"[^a-z']", "", word.lower())


def tokenize_line(line: str) -> list[str]:
    return WORD_RE.findall(line)


def _is_vowel(phone: str) -> bool:
    return phone[:2] in VOWELS or (len(phone) >= 2 and phone[:2] in VOWELS)


def _stress_digit(phone: str) -> int | None:
    if phone and phone[-1].isdigit():
        return int(phone[-1])
    return None


def heuristic_phones(word: str) -> list[str]:
    """Fallback G2P when the CMU dictionary has no entry."""
    w = normalize_word(word)
    if not w:
        return ["AH0"]
    chunks = re.findall(r"[aeiouy]+|[^aeiouy]+", w)
    phones: list[str] = []
    vowel_map = {
        "a": "AE1",
        "e": "EH1",
        "i": "IH1",
        "o": "AA1",
        "u": "AH1",
        "y": "IY1",
        "ai": "EY1",
        "ay": "EY1",
        "ee": "IY1",
        "ea": "IY1",
        "oo": "UW1",
        "ou": "AW1",
        "ow": "OW1",
        "oi": "OY1",
        "oy": "OY1",
    }
    cons_map = {
        "b": "B",
        "c": "K",
        "d": "D",
        "f": "F",
        "g": "G",
        "h": "HH",
        "j": "JH",
        "k": "K",
        "l": "L",
        "m": "M",
        "n": "N",
        "p": "P",
        "q": "K",
        "r": "R",
        "s": "S",
        "t": "T",
        "v": "V",
        "w": "W",
        "x": "K",
        "z": "Z",
        "ch": "CH",
        "sh": "SH",
        "th": "TH",
        "ph": "F",
        "ng": "NG",
        "ck": "K",
        "qu": "K",
    }
    seen_vowel = False
    for chunk in chunks:
        if re.fullmatch(r"[aeiouy]+", chunk):
            phones.append(vowel_map.get(chunk, vowel_map.get(chunk[0], "AH1")))
            seen_vowel = True
        else:
            i = 0
            while i < len(chunk):
                digraph = chunk[i : i + 2]
                if digraph in cons_map:
                    phones.append(cons_map[digraph])
                    i += 2
                else:
                    phones.append(cons_map.get(chunk[i], "T"))
                    i += 1
    if not any(_stress_digit(p) is not None for p in phones):
        phones.append("AH0")
    if not seen_vowel:
        phones = ["AH0"]
    # First vowel gets primary stress if none marked.
    if not any((_stress_digit(p) or 0) == 1 for p in phones):
        for i, p in enumerate(phones):
            if _stress_digit(p) is not None:
                phones[i] = p[:-1] + "1"
                break
    return phones


def lookup_word(word: str) -> WordPhones:
    clean = normalize_word(word)
    phones_list = pronouncing.phones_for_word(clean) if clean else []
    if phones_list:
        phones = phones_list[0].split()
        source = "cmu"
    else:
        phones = heuristic_phones(clean or word)
        source = "heuristic"
    stresses = [_stress_digit(p) or 0 for p in phones if _stress_digit(p) is not None]
    return WordPhones(
        word=clean or word,
        phones=phones,
        syllables=max(1, len(stresses)),
        stresses=stresses or [1],
        source=source,
    )


def split_syllable_phones(phones: list[str]) -> list[list[str]]:
    """Split a pronunciation into one phone list per vowel nucleus."""
    nuclei = [i for i, p in enumerate(phones) if _stress_digit(p) is not None]
    if not nuclei:
        return [phones]
    syllables: list[list[str]] = []
    for idx, nucleus in enumerate(nuclei):
        start = 0 if idx == 0 else nuclei[idx - 1] + 1
        # Keep a single onset consonant with the following nucleus when possible.
        if idx > 0:
            prev = nuclei[idx - 1]
            between = phones[prev + 1 : nucleus]
            if len(between) > 1:
                start = nucleus - 1
            else:
                start = prev + 1
        end = nuclei[idx + 1] if idx + 1 < len(nuclei) else len(phones)
        if idx + 1 < len(nuclei):
            between = phones[nucleus + 1 : nuclei[idx + 1]]
            if len(between) > 1:
                end = nucleus + 1 + (len(between) - 1)
            else:
                end = nucleus + 1
        syllables.append(phones[start:end] or [phones[nucleus]])
    return syllables


def syllable_stresses(word: str) -> list[int]:
    info = lookup_word(word)
    return [1 if s == 1 else 0 for s in info.stresses]


def line_syllables(line: str) -> list[dict]:
    slots: list[dict] = []
    for word in tokenize_line(line):
        info = lookup_word(word)
        groups = split_syllable_phones(info.phones)
        stresses = syllable_stresses(word)
        if len(groups) != len(stresses):
            stresses = (stresses + [0] * len(groups))[: len(groups)]
        for i, (phones, stress) in enumerate(zip(groups, stresses)):
            slots.append(
                {
                    "word": info.word,
                    "syllable_index": i,
                    "phones": phones,
                    "stress": stress,
                    "source": info.source,
                }
            )
    return slots


def rhyme_key(word: str) -> str | None:
    info = lookup_word(word)
    phones = info.phones
    last_stressed = None
    for i, phone in enumerate(phones):
        digit = _stress_digit(phone)
        if digit in (1, 2):
            last_stressed = i
    if last_stressed is None:
        for i, phone in enumerate(phones):
            if _stress_digit(phone) is not None:
                last_stressed = i
    if last_stressed is None:
        return None
    tail = []
    for phone in phones[last_stressed:]:
        tail.append(phone[:-1] if phone[-1].isdigit() else phone)
    return " ".join(tail)


def rhymes(a: str, b: str) -> bool:
    ka, kb = rhyme_key(a), rhyme_key(b)
    return bool(ka and kb and ka == kb)


def soulx_phone_token(phones: list[str]) -> str:
    cleaned = []
    for phone in phones:
        cleaned.append(phone)
    return "en_" + "-".join(cleaned)


def last_word(line: str) -> str | None:
    words = tokenize_line(line)
    return words[-1] if words else None
