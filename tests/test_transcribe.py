import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
pytest.importorskip("numpy")
import transcribe as t


def test_game_words_follow_the_folder():
    _, game, _, games = t.load_glossary("C:/Users/x/Videos/EVE_ONLINE/2026.mp4")
    assert "corvette" in game and games == ["EVE ONLINE"]
    assert t.load_glossary("C:/Users/x/Videos/Eve Online part 2.mp4")[3] == ["EVE ONLINE"]
    assert t.load_glossary("C:/Users/x/Videos/vids/a.mp4")[3] == []


def test_prompt_reads_like_speech():
    p = t.listening_prompt(["Alcom"], ["corvette", "ISK"])
    assert "corvette, ISK." in p and p.endswith("let's go!") and p.startswith("Okay guys")


def test_about_skips_comments():
    text = t.about(["EVE ONLINE"])
    assert "#" not in text and text.endswith("This video is about EVE ONLINE.")


def run_with_events(monkeypatch, capsys, process):
    monkeypatch.setattr(t, "process", process)
    monkeypatch.setattr(t, "audio_tracks", lambda v: 1)
    monkeypatch.setattr(t, "load_config", lambda: dict(t.DEFAULTS))
    monkeypatch.setattr(t.sys, "argv", ["transcribe.py", "--events", "--", "a b.mp4", "-c.mp4"])
    for stream in (t.sys.stdout, t.sys.stderr):
        monkeypatch.setattr(stream, "reconfigure", lambda **k: None, raising=False)
    try:
        code = t.main()
    finally:
        t.EVENTS = False
    return code, [t.json.loads(l) for l in capsys.readouterr().out.splitlines()]


def test_the_window_gets_every_event_as_json(monkeypatch, capsys):
    def process(video, cfg, open_folder):
        assert open_folder is False
        t.say("\n      SKIPPED something")
        show = t.progress("listening")
        show(41.7)
        show(41.9)
        if video == "-c.mp4":
            raise t.Problem("This file has no audio.")
    code, events = run_with_events(monkeypatch, capsys, process)
    assert code == 1
    assert [t.Path(e["video"]).name for e in events if "video" in e] == ["a b.mp4", "-c.mp4"]
    assert {"say": "SKIPPED something"} in events
    assert [e["progress"] for e in events if "progress" in e] == [41, 41]
    assert [e["problem"] for e in events if "finished" in e] == [None, "This file has no audio."]


def test_a_crash_in_the_voices_keeps_the_subtitles(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(t, "HERE", tmp_path)
    monkeypatch.setattr(t, "audio_tracks", lambda v: 1)
    monkeypatch.setattr(t.voices, "learned_from", lambda: ["raw.mkv"])
    monkeypatch.setattr(t, "read_audio", lambda v, k: 1 / 0)
    video = tmp_path / "a.mp4"
    video.write_bytes(b"x")
    words = [{"text": "Hi", "start": 0.0, "end": 0.4}]
    assert t.label_voices(video, dict(t.DEFAULTS), words, tmp_path / "voices.json") == words
    assert "SKIPPED voices: it crashed" in capsys.readouterr().out
    assert "ZeroDivisionError" in (tmp_path / "last_error.txt").read_text()
