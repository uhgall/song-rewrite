from song_rewrite.lyrics import check_lyrics
from song_rewrite.phonetics import line_syllables
from song_rewrite.score import load_score, template_from_score


def test_amazing_grace_template():
    score = load_score(song_id="amazing_grace")
    template = template_from_score(score)
    assert template["line_count"] == 4
    assert [line["syllables"] for line in template["lines"]] == [8, 6, 8, 6]
    assert template["rhyme_scheme"] == "ABAB"
    assert any(slot["melisma"] for slot in score["slots"])
    assert "Amazing grace" in template["lines"][0]["original"]


def test_original_lyrics_match_their_own_meter():
    score = load_score(song_id="amazing_grace")
    report = check_lyrics(score, score["original_lyrics"])
    for item, line in zip(report["lines"], score["lines"]):
        assert item["syllables"] == line["syllables"]


def test_amazing_has_three_syllables():
    assert len(line_syllables("Amazing grace")) == 4
