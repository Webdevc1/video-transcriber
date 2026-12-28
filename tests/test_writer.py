import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import writer as w


class Fake:
    model = "fake"

    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def ask(self, system, text, schema, limit):
        self.asked.append(text)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def test_summary_drops_made_up_times():
    pen = Fake({"summary": "About Bitcoin.", "points": [{"time": "0:05", "point": "Hi"}, {"time": "banana", "point": "Bye"}]})
    assert w.summarise(pen, "[0:05] hi\n\n[0:51] bye\n") == ("About Bitcoin.", [("0:05", "Hi"), ("", "Bye")])


def test_long_summary_is_merged():
    para = "[0:01] " + "word " * 1500
    pen = Fake({"summary": "a", "points": []}, {"summary": "b", "points": []}, {"summary": "whole"})
    assert w.summarise(pen, "\n\n".join([para] * 3))[0] == "whole"


def test_no_summary_is_reported():
    with pytest.raises(w.NoWriter):
        w.summarise(Fake(None), "[0:05] hi")


def test_echoed_points_are_dropped():
    points = [("1:40", "No normal video with an expert, but learning together with the audience."),
              ("2:13", "Learning together with the audience."), ("3:36", "Tedious parts get cut out.")]
    assert [t for t, _ in w.without_echoes(points)] == ["1:40", "3:36"]


def test_copied_times_and_padding_are_removed():
    pen = Fake({"summary": "[0:05] The creator plans a video (1:02) on Bitcoin.", "points": [
        {"time": "0:05", "point": "[0:05] Plans a video."},
        {"time": "5:12", "point": "The creator will start by showing the first source to the viewers."}]})
    assert w.summarise(pen, "[0:05] so I want to make a Bitcoin video\n\n[5:12] Whatever, dude. Let's get right into it.\n") == (
        "The creator plans a video on Bitcoin.", [("0:05", "Plans a video.")])


def test_times_snap_to_the_paragraph_they_fall_in():
    times = ["0:05", "3:33", "1:02:00"]
    assert [w._snap(t, times) for t in ("3:33", "3:51", "0:01", "9:99:99", "1:02:30", "5:00:00", "")] == [
        "3:33", "3:33", "", "", "1:02:00", "", ""]


def test_screen_notes_go_under_their_paragraph():
    text = w.with_screen("[0:05] Hi.\n\n[1:00] Bye.\n", [{"at": 1, "screen": "A menu."}, {"at": 70, "screen": "A ship"}])
    assert text == "[0:05] Hi.\n(on screen 0:01: A menu)\n\n[1:00] Bye.\n(on screen 1:10: A ship)"


def test_chapters_follow_youtube_rules():
    def rules(*found):
        return [c[:2] for c in w.youtube_rules([(at, t, "x") for at, t in found], 1000)]
    assert rules((700, "End"), (5, "Start"), (12, "Too close"), (300, "Middle"), (400, "middle"), (995, "Too late")) == [
        (0, "Start"), (300, "Middle"), (700, "End")]
    assert rules((200, "A"), (500, "B")) == [(0, "Intro"), (200, "A"), (500, "B")]
    assert rules((0, "A"), (500, "B")) == []


class Namer(Fake):
    """Places chapters from the first reply, then names them with the rest."""

    def ask(self, system, text, schema, limit):
        self.asked.append((system, text))
        kind = set(schema["properties"])
        if kind == {"chapters"}:
            return self.replies[0]
        if kind == {"summary"}:
            return {"summary": "[0:05] All of it."}
        return {"title": self.replies.pop(1), "what": "Does something here."}


PLACED = {"chapters": [{"time": "0:05", "title": "1. choosing an empire."}, {"time": "[2:30]", "title": "First flight"},
                       {"time": "4:00", "title": "Back from the dead"}, {"time": "banana", "title": "Lost"}, "junk"]}
SAID = "[0:05] hi\n\n[2:00] go\n\n[4:00] oh"


def test_every_chapter_is_written_from_its_own_text():
    pen = Namer(PLACED, "Picking a playstyle", "2. EVE Online: Hunting for loot.", "Waking up as a clone")
    summary, points, found = w.write_up(pen, SAID, 400, about="He is Alcom {really}.", games=["EVE ONLINE"])
    assert [c[:2] for c in found] == [(0, "Picking a playstyle"), (120, "Hunting for loot"), (240, "Waking up as a clone")]
    assert [t for _, t in pen.asked[1:4]] == ["hi", "go", "oh"]
    assert "Picking a playstyle" in pen.asked[3][0] and "{really}" in pen.asked[3][0]
    assert summary == "All of it." and points[1] == ("2:00", "Hunting for loot. Does something here.")


def test_vague_and_repeated_titles_are_refused():
    pen = Namer(PLACED, "Introduction", "Picking an empire", "Picking the empire", "Hunting for loot", "Overview", "")
    assert [c[:2] for c in w.chapters(pen, SAID, 400)] == [(0, "Picking an empire"), (120, "Hunting for loot"), (240, "Back from the dead")]


def test_short_video_gets_a_plain_summary():
    pen = Fake({"summary": "Short.", "points": []})
    assert w.write_up(pen, SAID, 60) == ("Short.", [], [])


def test_chapters_without_a_useful_model():
    assert w.chapters(Fake(None), SAID, 400) == [] and w.chapters(Fake(PLACED), SAID, 60) == []


def test_which_models_write(monkeypatch):
    monkeypatch.setattr(w, "_installed", lambda: ["qwen2.5-coder:7b", "llama3.1:8b", "nomic-embed-text", "qwen3.5:4b"])
    assert [p.model for p in w.writers()] == ["qwen3.5:4b", "llama3.1:8b"] and [p.model for p in w.writers("llama3.1:8b")] == ["llama3.1:8b"]
    with pytest.raises(w.NoWriter):
        w.writers("nope")


def test_answer_hidden_in_the_thinking():
    assert w._answer({"content": " A ship. "}) == "A ship."
    hidden = "The format is SCREEN: one plain sentence... So: SCREEN: A ship near a sun.\nNAMES: Aura"
    assert w._answer({"content": "", "thinking": hidden}) == "SCREEN: A ship near a sun.\nNAMES: Aura"
    assert w._answer({"content": "", "thinking": "Let me see"}) == "" and w._answer({}) == ""


def test_silent_eyes_retry_then_restart(monkeypatch):
    calls = []
    monkeypatch.setattr(w, "_installed", lambda: ["q"])
    monkeypatch.setattr(w, "_request", lambda *a, **k: calls.append("restart"))
    monkeypatch.setattr(w, "_chat", lambda body: calls.append(body["options"]["temperature"]) or {"message": {"content": ""}, "done_reason": "stop"})
    eyes = w.Eyes("q")
    assert eyes("?", "") == eyes("?", "") == "" and calls == [0, 0.6, 0, "restart", 0.6] and eyes.trouble["stopped"] == "stop"


def test_titles_leave_out_the_game():
    def clean(t):
        return w._title(t, ["EVE ONLINE"])
    assert clean("Choosing Adventure in EVE Online") == "Choosing Adventure"
    assert clean("Customizing EVE Online Character") == "Customizing Character"
    assert clean("EVE Online: Mining Nephrite") == "Mining Nephrite"
    assert clean("Launching EVE Online") == "Launching EVE Online" and clean("The Deep Cartoon") == "The Deep Cartoon"
