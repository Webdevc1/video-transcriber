import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import subtitles as s


def timed(text, start=0.0, each=0.3):
    return [{"text": w, "start": start + i * each, "end": start + i * each + each * 0.9} for i, w in enumerate(text.split())]


def test_time_format():
    assert s.srt_time(3661.5) == "01:01:01,500"
    assert s.srt_time(59.9996) == "00:01:00,000"


def test_untimed_words_get_a_time():
    seg = {"start": 0, "end": 4, "words": [{"word": "in", "start": 0, "end": 1}, {"word": "2014"}, {"word": "£5"},
                                         {"word": "ok", "start": 3, "end": 4}]}
    w = s.flatten_words([seg])
    assert [x["text"] for x in w] == ["in", "2014", "£5", "ok"]
    assert (w[1]["start"], w[1]["end"], w[2]["end"]) == (1, 2, 3)


def test_segment_with_no_timing_at_all():
    w = s.flatten_words([{"start": 2, "end": 4, "text": "1 2", "words": []}])
    assert (w[0]["start"], w[1]["end"]) == (2, 4)


def test_pause_and_sentence_split():
    assert len(s.make_cues(timed("hello there") + timed("again friend", 5))) == 2
    assert len(s.make_cues(timed("This is a sentence. And another one here."))) == 2


def test_random_speech_keeps_the_rules():
    rng = random.Random(1)
    for _ in range(300):
        words, t = [], 0.0
        for _ in range(rng.randint(1, 200)):
            t += rng.choice([0, 0, 0.05, 0.3, 1.5])
            d = rng.uniform(0.05, 0.7)
            words.append({"text": "x" * rng.randint(1, 14) + rng.choice(["", "", "", ",", "."]), "start": t, "end": t + d})
            t += d
        cues = s.make_cues(words)
        assert " ".join(" ".join(c["lines"]) for c in cues) == " ".join(w["text"] for w in words)
        for c in cues:
            assert len(c["lines"]) <= 2 and all(len(l) <= s.MAX_LINE for l in c["lines"])
            assert c["start"] < c["end"] <= c["start"] + s.JOIN_SECONDS + s.LINGER + 0.01
        assert all(a["end"] <= b["start"] + 0.0001 for a, b in zip(cues, cues[1:]))


def test_stray_words_join_their_sentence():
    words = timed("keep it in my memory") + timed("that", 2.9) + timed("I told you about this.", 4.0)
    assert [" ".join(c["lines"]) for c in s.make_cues(words)] == ["keep it in my memory that", "I told you about this."]
    assert len(s.make_cues(timed("Alright.") + timed("so do you remember", 1.5))) == 2


def test_tidy_only_changes_capitals():
    words = timed("so i told you i'm on bitcoin. it's eve online, achha")
    fixed = " ".join(w["text"] for w in s.tidy(words, ["Bitcoin", "EVE Online", "achha"]))
    assert fixed == "So I told you I'm on Bitcoin. It's EVE Online, achha"


def test_corrections():
    words = timed("Hey minors! Talk to the miners, eve on line rocks.")
    fixed = s.correct(words, [("hey minors", "Hey minnows"), ("eve on line", "EVE Online")])
    assert " ".join(w["text"] for w in fixed) == "Hey minnows! Talk to the miners, EVE Online rocks."
    assert fixed[-2]["end"] == words[-2]["end"]
    assert all(a["start"] <= b["start"] for a, b in zip(fixed, fixed[1:]))


def test_stumbles():
    def clean(t):
        return " ".join(w["text"] for w in s.without_stumbles(timed(t)))
    assert clean("uh was uh I told you about uh, me") == "was I told you about me"
    assert clean("slap him if if he is wrong um.") == "slap him if he is wrong."
    assert clean("It will be it will be credible") == "It will be credible"
    assert clean("I know that that is very very good. Good. No no no.") == "I know that that is very very good. Good. No no no."
    assert clean("uh") == ""


def test_cut_off_word_is_dropped():
    words = timed("videos but I lo, I will look at some")
    assert " ".join(w["text"] for w in s.without_stumbles(words)) == "videos but I will look at some"


def test_no_lonely_last_word():
    words = timed("who's blabbering about how much he knows about Bitcoin cryptocurrency and other stuff like that all day.", each=0.35)
    assert all(len(" ".join(c["lines"])) >= 14 for c in s.make_cues(words))


def test_fix_keeps_spoken_capitals():
    words = s.correct(timed("hey minors! Hey minors!"), [("hey minors", "Hey minnows")])
    assert " ".join(w["text"] for w in words) == "hey minnows! Hey minnows!"


def test_repeat_hidden_behind_an_uh():
    def clean(t):
        return " ".join(w["text"] for w in s.without_stumbles(timed(t)))
    assert clean("I told you that um that uh the uh the face") == "I told you that the face"
    assert clean("this is this uh this is the face") == "this is the face"


def test_subtitle_does_not_open_with_the_tail_of_an_old_sentence():
    words = timed("I have no idea which face it is showing no") + timed("buddy. Are you there now?", 9.0)
    assert [" ".join(c["lines"]) for c in s.make_cues(words)][-2:] == ["buddy.", "Are you there now?"]


def test_short_mutters_share_a_paragraph():
    words = timed("Okay.") + timed("All right.", 9) + timed("Yep.", 17)
    assert s.to_transcript(words) == "[0:00] Okay. All right. Yep.\n"


def test_censored_words_are_written_out():
    assert " ".join(w["text"] for w in s.tidy(timed("the f***ing captain, f*** that sh*t, 5 * 3"))) == "The fucking captain, fuck that shit, 5 * 3"


def test_fix_keeps_the_dot_in_ms():
    words = s.correct(timed("Certainly, Ms. Calatrix. I am sure"), [("Ms. Calatrix", "Ms. Calytrix")])
    assert " ".join(w["text"] for w in words) == "Certainly, Ms. Calytrix. I am sure"
