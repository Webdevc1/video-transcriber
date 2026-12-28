import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
np = pytest.importorskip("numpy")
import ears


def say(text, start=0.0, each=0.4):
    """Whisper's words, evenly spaced."""
    return [{"text": t, "start": round(start + i * each, 3), "end": round(start + i * each + 0.3, 3)} for i, t in enumerate(text.split())]


def hear(text, start=0.0, each=0.4, sure=0.95):
    """The second listener's words."""
    return [[w["text"], w["start"], w["end"], sure] for w in say(text, start, each)]


FIRST = "so today we are going to fly out to the asteroid belt and mine some ore"
LAST = "after that we go home and sell everything on the market for a profit"


def text(words):
    return " ".join(w["text"] for w in words)


def test_agreeing_listeners_change_nothing():
    words = say(FIRST)
    assert ears.compare(words, hear(FIRST, 0.1)) == (words, 0, 0)


def test_a_skipped_sentence_comes_back():
    words = say(FIRST) + say(LAST, 40)
    heard = hear(FIRST) + hear("I never wanted to do this kind of video", 20) + hear(LAST, 40)
    out, moved, added = ears.compare(words, heard)
    assert added == 9 and moved == 0
    assert text(out) == f"{FIRST} I never wanted to do this kind of video {LAST}"
    assert out[16]["start"] == 20


def test_squashed_words_move_to_where_they_were_said():
    words = say(FIRST + " will you not take it if I say no", 0) + say(LAST, 40)
    heard = hear(FIRST) + hear("will you not take it if I say no", 25) + hear(LAST, 40)
    out, moved, added = ears.compare(words, heard)
    assert (moved, added) == (9, 0)
    assert next(w["start"] for w in out if w["text"] == "will") == 25
    assert [w["start"] for w in out] == sorted(w["start"] for w in out)


def test_a_word_only_whisper_heard_moves_with_its_sentence():
    words = say(FIRST + " will you Minmatar not take it if I say no", 0) + say(LAST, 40)
    heard = hear(FIRST) + hear("will you mint not take it if I say no", 25) + hear(LAST, 40)
    out = ears.compare(words, heard)[0]
    assert abs(next(w["start"] for w in out if w["text"] == "Minmatar") - 25.8) < 0.1


def test_stutters_and_unsure_words_stay_out():
    words = say(FIRST) + say(LAST, 40)
    stutter = hear(FIRST) + hear("we go home", 38) + hear(LAST, 40)
    mumble = hear(FIRST) + hear("purple elephants dancing slowly", 20, sure=0.4) + hear(LAST, 40)
    fillers = hear(FIRST) + hear("uh um uh um", 20) + hear(LAST, 40)
    for heard in (stutter, mumble, fillers):
        assert ears.compare(words, heard)[2] == 0


def test_a_lone_repeated_word_does_not_jump():
    words = say(FIRST) + say("Okay.", 12) + say(LAST, 40)
    heard = hear(FIRST) + hear("okay", 30) + hear(LAST, 40)
    assert next(w["start"] for w in ears.compare(words, heard)[0] if w["text"] == "Okay.") == 12


def test_nonsense_is_ignored():
    words = say(FIRST)
    assert ears.compare(words, hear("completely different things were heard in here for sure"))[0] == words
    assert ears.compare(words, []) == (words, 0, 0)


def test_long_audio_is_cut_where_it_is_quiet():
    audio = np.ones(70 * ears.RATE, np.float32) * 0.3
    audio[24 * ears.RATE:25 * ears.RATE] = 0
    cut = ears.pieces(audio)
    assert cut[0][0] == 0 and cut[-1][1] == len(audio) and all(a[1] == b[0] for a, b in zip(cut, cut[1:]))
    assert 24 * ears.RATE <= cut[0][1] <= 25 * ears.RATE
    assert max(b - a for a, b in cut) <= ears.LONGEST * ears.RATE


def test_pieces_are_joined_with_the_right_times_and_capitals():
    audio = np.ones(30 * ears.RATE, np.float32) * 0.3
    spoken = iter([[["Going", 1.0, 1.2, 0.9], ["to", 1.3, 1.4, 0.9]], [["The", 0.5, 0.6, 0.9], ["belt.", 0.7, 0.9, 0.9]]])
    heard = ears.listen(audio, lambda piece: next(spoken))
    second = ears.pieces(audio)[1][0] / ears.RATE
    assert [h[0] for h in heard] == ["Going", "to", "the", "belt."]
    assert heard[2][1] == round(0.5 + second, 2)


def test_a_replaced_download_is_refused_once(monkeypatch, tmp_path):
    import io
    asked = []

    def fetch(url, timeout):
        asked.append(url)
        reply = io.BytesIO(b"not the model")
        reply.headers = {"Content-Length": "13"}
        return reply
    monkeypatch.setattr(ears, "FOLDER", tmp_path)
    monkeypatch.setattr(ears.urllib.request, "urlopen", fetch)
    for _ in range(2):
        with pytest.raises(ears.NoEars, match="isn't the file that was tested"):
            ears.Parakeet()
    assert len(asked) == 1 and not (tmp_path / "download.part").exists()
