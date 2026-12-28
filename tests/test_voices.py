import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
np = pytest.importorskip("numpy")
import subtitles as s
import voices as v

PEOPLE = {"me": 1, "aura": 2, "elias": 3}


def fake_model(audio):
    """Reads the speaker from the sound's level, and blurs it a bit like the real model does."""
    who = int(round(float(np.abs(audio).max()) * 10))
    rng = np.random.default_rng(who)
    print_ = rng.normal(0, 1, 64)
    return v._unit(v._unit(print_) + 0.5 * v._unit(np.random.default_rng(len(audio)).normal(0, 1, 64)))


def scene(*lines):
    """lines: (speaker, seconds, text). Returns words and audio."""
    words, audio, at = [], [], 0.0
    for who, seconds, text, *pause in lines:
        pause = pause[0] if pause else 0.3
        parts = text.split()
        step = seconds / len(parts)
        words += [{"text": t, "start": round(at + i * step, 3), "end": round(at + (i + 1) * step, 3), "real": who} for i, t in enumerate(parts)]
        audio += [np.full(int(seconds * v.RATE), PEOPLE[who] / 10, np.float32), np.zeros(int(pause * v.RATE), np.float32)]
        at += seconds + pause
    return words, np.concatenate(audio)


@pytest.fixture(autouse=True)
def profile(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "PROFILE", tmp_path / "voice.npz")


TALK = [("me", 3, "I think this is a cool ship."), ("aura", 4, "Captain, warp to the sun now."), ("me", 2.5, "Okay, let me see it."),
        ("me", 0.4, "Okay."), ("elias", 3, "Please, call me Elias."), ("me", 3, "You are an old man.", 0.9), ("aura", 0.4, "Good."),
        ("aura", 3, "We can return to the station."), ("me", 4, "What the hell is this thing?"), ("elias", 3, "You can sell those minerals.")]


def teach():
    words, audio = scene(*[("me", 2.0 + i / 7, f"This is sentence number {i}.") for i in range(12)])
    return v.learn(words, audio, fake_model, "raw.mp4")


def test_learns_then_tells_apart():
    assert teach() > 20 and v.learned_from() == ["raw.mp4"]
    words, audio = scene(*TALK)
    out, details = v.tell_apart(words, audio, fake_model)
    assert [w.get("who") == "other" for w in out] == [w["real"] != "me" for w in words] and len(details) == 10


def test_only_him():
    teach()
    words, audio = scene(*[("me", 2.2 + i / 5, "Just me talking here.") for i in range(10)])
    assert not any(w.get("who") for w in v.tell_apart(words, audio, fake_model)[0])


def test_says_so_instead_of_guessing():
    words, audio = scene(*TALK)
    with pytest.raises(v.NoVoices, match="doesn't know"):
        v.tell_apart(words, audio, fake_model)
    teach()
    words, audio = scene(*[("aura", 2.2 + i / 5, "Not him at all.") for i in range(10)])
    with pytest.raises(v.NoVoices, match="couldn't find"):
        v.tell_apart(words, audio, fake_model)
    assert v.tell_apart([], np.zeros(100, np.float32), fake_model) == ([], [])


def test_too_little_to_learn_from():
    words, audio = scene(("me", 3, "Hi."), ("me", 3, "Bye."))
    assert v.learn(words, audio, fake_model, "x") == 0 and v.learned_from() == []


def test_voices_never_share_a_subtitle_or_paragraph():
    words, _ = scene(("me", 1, "Do this"), ("aura", 1, "now, Captain."), ("me", 1, "No."))
    words = [{**w, "who": "other"} if w["real"] != "me" else w for w in words]
    assert [c["lines"] for c in s.make_cues(words)] == [["Do this"], ["now, Captain."], ["No."]]
    assert [c["lines"] for c in s.make_cues(words, "Game")] == [["Do this"], ["[Game] now, Captain."], ["No."]]
    assert s.to_transcript(words, "Game").split("\n\n")[1] == "[0:01] Game: now, Captain."
