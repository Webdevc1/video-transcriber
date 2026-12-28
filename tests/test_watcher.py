import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
np = pytest.importorskip("numpy")
import watcher as w
from test_subtitles import timed


def frames(*levels):
    """One textured thumbnail per level; the same level gives the same picture."""
    out = []
    for level in levels:
        out.append(np.random.default_rng(level).uniform(0, 255, (w.HEIGHT, w.WIDTH)) if level else np.zeros((w.HEIGHT, w.WIDTH)))
    return np.array(out, np.float32)


def test_unchanged_and_black_screens_are_skipped():
    thumbs = frames(1, 1, 1, 1, 1, 1, 0, 0, 2, 2)
    chosen = w.pick(np.arange(10) * 20.0, thumbs, 200, 60)
    assert len(chosen) == 2 and chosen[0] < 6 and chosen[1] in (8, 9)


def test_long_videos_stay_under_the_limit():
    times = np.arange(0, 3 * 3600, 2.0)
    chosen = w.pick(times, frames(*range(1, 41))[np.arange(len(times)) // 30 % 40], 3 * 3600, 60)
    assert 30 < len(chosen) <= 60 and chosen == sorted(chosen)
    assert w.pick(np.array([]), np.zeros((0, w.HEIGHT, w.WIDTH)), 100, 60) == []


@pytest.mark.parametrize("answer, screen, names", [
    ("SCREEN: The empire menu is open.\nNAMES: Caldari, Gallente, Caldari", "The empire menu is open.", ["Caldari", "Gallente"]),
    ("<think>hmm</think>**SCREEN:** the image shows a ship.\n**NAMES:** none", "A ship.", []),
    ("A ship near a sun.", "A ship near a sun.", []),
    ("", "", []),
])
def test_answers(answer, screen, names):
    assert w.read_answer(answer) == (screen, names)


EVERYDAY = set("our state we looted the wrecked ram ale and two ships in history hostile battles ship random whale story".split())


def misheard(text, *names, at=5, known=()):
    found = w.misheard(timed(text), [{"at": at, "screen": "", "names": list(names)}], known, lambda x: x.lower() in EVERYDAY)
    return [(h, n) for _, h, n in found]


def test_misheard_names():
    text = "In our Calgary state we looted the wrecked ram ale with Balan Fares"
    assert misheard(text, "CALDARI STATE", "Wrecked Dramiel", "Balin Ferrus") == [
        ("Calgary state", "Caldari State"), ("wrecked ram ale", "Wrecked Dramiel"), ("Balan Fares", "Balin Ferrus")]
    assert misheard(text, "CALDARI STATE", at=900) == [] and w.misheard([], []) == []


def test_menus_and_known_names_are_not_misheard():
    assert misheard("the story of hostile battles with a randomized appearance", "HISTORY", "Hostile Frigate", "Hostile Battleship",
                    "Randomize Appearance", "looted") == []
    assert misheard("Minmatar and Minimatar", "MINMATAK", known=["Minmatar"]) == []
    assert misheard("Ms. Calytrix is here", "Vesper Calytrix", "Vesper Caltrix") == []


def test_common_spelling_wins():
    notes = [{"at": 0, "screen": "Near Venerate.", "names": ["Venerate VIII", "MINMATAK"]}, {"at": 1, "screen": "At Venerate.", "names": ["Gallant"]},
             {"at": 2, "screen": "In Venerata VIII, docking.", "names": ["Venerata VIII", "Gallente", "Gallente ships", "Mission", "Missions"]}]
    out = w.agree_on_names(notes, ["Minmatar"])
    assert out[2]["screen"] == "In Venerate VIII, docking." and out[2]["names"] == ["Venerate VIII", "Gallente", "Gallente ships", "Mission", "Missions"]
    assert out[0]["names"] == ["Venerate VIII", "Minmatar"] and out[1]["names"] == ["Gallant"]
    assert w.agree_on_names([]) == []


def test_real_video(tmp_path):
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    exe, video = imageio_ffmpeg.get_ffmpeg_exe(), tmp_path / "a & b (1).mp4"
    subprocess.run([exe, "-v", "error", "-f", "lavfi", "-i", "testsrc=d=20:s=640x360:r=10", "-f", "lavfi", "-i", "mandelbrot=s=640x360:r=10",
                    "-filter_complex", "[1:v]trim=duration=20[m];[0:v][m]concat=n=2:v=1", "-g", "20", "-pix_fmt", "yuv420p", str(video)], check=True)
    seen = []
    notes, missed = w.look(lambda q, p: seen.append(p) or "SCREEN: Something.\nNAMES: none", exe, video, 40, "It shows X.")
    assert len(seen) == len(notes) == 2 and missed == []
    assert notes[0]["at"] < 20 <= notes[1]["at"] and seen[0].startswith("/9j/")
    # a silent model is reported, and a second run only looks at what is missing
    first, missed = w.look(lambda q, p: "" if p == seen[1] else "SCREEN: Something.", exe, video, 40)
    assert len(first) == 1 and missed == [notes[1]["at"]]
    again = []
    both, missed = w.look(lambda q, p: again.append(p) or "SCREEN: Else.", exe, video, 40, have=first)
    assert again == [seen[1]] and [n["screen"] for n in both] == ["Something.", "Else."] and missed == []
