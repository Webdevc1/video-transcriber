import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
pytest.importorskip("onnxruntime")
import punctuate as p
from test_subtitles import timed

RUN = ("i didn't want to do a normal video uh like the videos where there is an expert i don't know if he's an expert or not "
       "why is it important why should you use bitcoin i didn't want to ramble so here's the goal let's get into the video")


@pytest.fixture(scope="module")
def model():
    return p.Punctuator()


def text(words):
    return " ".join(w["text"] for w in words)


def letters(words):
    return [re.sub(r"[,.?!]+$", "", w["text"]).lower() for w in words]


def test_run_on_becomes_sentences_and_nothing_else_changes(model):
    words = timed(RUN)
    out, fixed = p.restore(words, model)
    assert fixed == 1 and letters(out) == letters(words)
    assert [(w["start"], w["end"]) for w in out] == [(w["start"], w["end"]) for w in words]
    assert "important?" in text(out) and text(out).count(".") >= 3 and text(out).endswith(".")


def test_good_punctuation_is_left_alone(model):
    words = timed("This is fine. So is this one, I think. How are you?")
    assert p.restore(words, model) == (words, 0)


def test_style_switch_ends_the_sentence(model):
    out, _ = p.restore(timed("me doing a video on bitcoin for all of you Maybe it's not there."), model)
    assert text(out).endswith("you. Maybe it's not there.")


def test_no_full_stop_without_a_pause():
    assert p.choose((0.29, 0.16, 0.54, 0.01), 0.04, ["you", "slap"]) == ""
    assert p.choose((0.29, 0.16, 0.54, 0.01), 0.6, ["you", "slap"]) == "."
    assert p.choose((0.1, 0.33, 0.38, 0.22), 1.0, ["how", "you", "doing"]) == "?"


def test_odd_words_and_long_input(model):
    odd = ["x" * 500, "£5", "2014", "—", "नमस्ते", "...", "a"] * 60
    assert len(model.label(odd)) == len(odd)
    assert model.label([]) == []
    words = timed(" ".join([RUN] * 60))
    out, _ = p.restore(words, model)
    assert letters(out) == letters(words)


def test_only_fillers(model):
    words = timed("uh um uh um uh um uh um uh um")
    assert letters(p.restore(words, model)[0]) == letters(words)
