import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
np = pytest.importorskip("numpy")
import timing

RATE = 16000


def sound(length, *bursts, noise=0.001):
    rng = np.random.default_rng(0)
    audio = rng.normal(0, noise, int(length * RATE)).astype(np.float32)
    for start, end in bursts:
        n = int(end * RATE) - int(start * RATE)
        audio[int(start * RATE):int(start * RATE) + n] += rng.normal(0, 0.1, n)
    return audio


def words(*items):
    return [{"text": t, "start": a, "end": b} for t, a, b in items]


def test_stretched_word_shrinks_to_its_sound():
    audio = sound(12, (0.5, 1.5), (1.6, 2.0), (8.0, 10.0))
    out = timing.settle(words(("showing", .5, 1.4), ("okay", 1.55, 7.0), ("no", 8.0, 8.3), ("buddy", 8.4, 8.9)), audio, RATE)
    assert abs(out[1]["start"] - 1.6) < 0.1 and abs(out[1]["end"] - 2.0) < 0.1


def test_good_timing_is_untouched():
    audio = sound(6, (0.5, 2.0), (4.0, 5.0))
    before = words(("one", .5, 1.0), ("two", 1.1, 2.0), ("three", 4.0, 4.9))
    assert timing.settle(before, audio, RATE) == before


def test_never_out_of_order_or_backwards():
    rng = np.random.default_rng(1)
    for _ in range(100):
        t, items, bursts = 0.0, [], []
        for i in range(30):
            t += rng.choice([0.0, 0.05, 0.8, 3.0])
            d = rng.choice([0.0, 0.2, 0.5, 4.0])
            items.append((f"w{i}", round(t, 3), round(t + d, 3)))
            if rng.random() < 0.7:
                bursts.append((t, t + max(d, 0.1)))
            t += d
        out = timing.settle(words(*items), sound(t + 1, *bursts), RATE)
        assert [w["text"] for w in out] == [x[0] for x in items]
        assert all(w["start"] < w["end"] for w in out)
        assert all(a["start"] <= b["start"] + 0.001 for a, b in zip(out, out[1:]))


def test_silence_and_nothing():
    assert timing.settle([], sound(1), RATE) == []
    timing.settle(words(("a", 0, .5)), np.zeros(RATE, np.float32), RATE)


def test_side_follows_the_sentence():
    # a sound at each end of the stretch: the ending belongs to "this.", the start of the next sentence to "Okay,"
    audio = sound(12, (0.5, 1.8), (6.0, 6.6), (6.7, 8.0))
    out = timing.settle(words(("do", .5, 1.4), ("this.", 1.45, 6.6), ("Look", 6.7, 7.0)), audio, RATE)
    assert out[1]["end"] < 2
    out = timing.settle(words(("do.", .5, 1.4), ("Okay,", 1.45, 6.6), ("look", 6.7, 7.0)), audio, RATE)
    assert out[1]["start"] > 5.9


def test_music_under_everything():
    audio = sound(12, (0.0, 12.0))
    out = timing.settle(words(("do", .5, 1.4), ("this.", 1.45, 6.6), ("Okay,", 7.0, 11.0), ("so", 11.1, 11.4)), audio, RATE)
    assert (out[1]["start"], out[1]["end"]) == (1.45, 2.45)
    assert abs(out[2]["start"] - 10) < 0.05 and abs(out[2]["end"] - 11) < 0.05
