"""Looks at the video: picks frames where the screen changed and asks a small vision model what is on them.

Everything stays on this PC. The model runs in Ollama, like the summary writer.
"""
import base64
import collections
import difflib
import re
import subprocess

import numpy as np

WIDTH, HEIGHT = 64, 36   # thumbnail size for comparing frames
EVERY = 20               # aim for one frame per this many seconds
SAME = 6.0               # average brightness change (of 255) below which the screen counts as unchanged
BLANK = 6.0              # less variation than this is an empty frame
DARK = 0.88              # more black than this is a loading screen
VERSION = 1              # change it when the questions change, so old answers aren't reused

ASK = """This is one frame of a video.{about} Reply with exactly two lines:
SCREEN: one plain sentence of at most 25 words saying what is on the screen right now: which menu, place or event, and what is happening. Include any large title or message exactly as written.
NAMES: up to 8 names of people, ships, places, groups or missions that are written on the screen, exactly as spelled there, separated by commas. Write none if there are none.
Never guess a name that isn't written. Ignore the video maker's own character, webcam and stream overlays. Don't start with "The image shows"."""


def keyframes(ffmpeg, video):
    """(times, thumbnails) of the frames that can be read without decoding the whole video."""
    run = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostats", "-skip_frame", "nokey", "-i", str(video), "-map", "0:v:0", "-vsync", "passthrough",
         "-vf", f"scale={WIDTH}:{HEIGHT}:flags=area,format=gray,showinfo", "-f", "rawvideo", "-"],
        capture_output=True, stdin=subprocess.DEVNULL)
    times = [float(t) for t in re.findall(rb"pts_time:\s*([\d.]+)", run.stderr)]
    count = min(len(times), len(run.stdout) // (WIDTH * HEIGHT))
    thumbs = np.frombuffer(run.stdout[:count * WIDTH * HEIGHT], np.uint8).reshape(count, HEIGHT, WIDTH).astype(np.float32)
    return np.array(times[:count]), thumbs


def pick(times, thumbs, seconds, most):
    """Indexes of the frames worth looking at: spread over the video, skipping blank and unchanged screens."""
    if not len(times):
        return []
    slots = max(1, min(int(np.ceil(seconds / EVERY)), most))
    varied = (thumbs.std(axis=(1, 2)) > BLANK) & ((thumbs < 14).mean(axis=(1, 2)) < DARK)
    # how much each frame differs from the next one: high means it is in the middle of a cut or a fade
    moving = np.abs(np.diff(thumbs, axis=0)).mean(axis=(1, 2))
    moving = np.append(moving, moving[-1] if len(moving) else 0)
    chosen, last = [], None
    for n in range(slots):
        inside = np.where((times >= n * seconds / slots) & (times < (n + 1) * seconds / slots) & varied)[0]
        if not len(inside):
            continue
        calm = inside[moving[inside] <= np.median(moving[inside])]
        if last is None:
            best, change = calm[0], SAME
        else:
            changes = np.abs(thumbs[calm] - thumbs[last]).mean(axis=(1, 2))
            best, change = calm[changes.argmax()], changes.max()
        if change >= SAME:
            chosen.append(int(best))
            last = best
    return chosen


def grab(ffmpeg, video, at):
    """One frame as a JPEG, 1280 wide so the model can read menus."""
    run = subprocess.run(
        [ffmpeg, "-v", "error", "-ss", f"{max(at, 0):.3f}", "-i", str(video), "-map", "0:v:0", "-frames:v", "1",
         "-vf", "scale='min(1280,iw)':-2", "-q:v", "3", "-f", "mjpeg", "-"],
        capture_output=True, stdin=subprocess.DEVNULL)
    return run.stdout


def read_answer(text):
    """(sentence, [names]) from the model's two lines, even when it doesn't follow the format exactly."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).replace("*", "").strip()
    names = re.search(r"NAMES?\s*:\s*(.*)", text, re.I)
    screen = re.search(r"SCREEN\s*:\s*(.*)", text, re.I)
    screen = screen[1] if screen else re.split(r"\n|NAMES?\s*:", text)[0]
    screen = re.sub(r"^(the|this) (image|frame|screen|screenshot) (shows|displays|depicts)\s+", "", screen.strip(), flags=re.I)
    screen = " ".join(screen.split()[:40])
    found = [n.strip(" .\"'`[]") for n in re.split(r"[,;|]", names[1])] if names else []
    found = [n for n in found if n and n.lower() not in ("none", "n/a", "no names") and len(n) <= 40]
    return screen[:1].upper() + screen[1:], list(dict.fromkeys(found))[:8]


def look(eyes, ffmpeg, video, seconds, about="", most=60, progress=lambda pct: None, have=()):
    """(notes [{at, screen, names}], times it got no answer for). eyes(prompt, jpeg) returns the model's text.

    have: notes from an earlier run; those frames are not looked at again.
    """
    times, thumbs = keyframes(ffmpeg, video)
    chosen = [float(times[i]) for i in pick(times, thumbs, seconds, most)]
    chosen = [t for t in chosen if all(abs(t - n["at"]) > 0.6 for n in have)]
    prompt = ASK.format(about=f" {about}" if about else "")
    notes, missed = list(have), []
    for n, at in enumerate(chosen):
        picture = grab(ffmpeg, video, at)
        screen, names = read_answer(eyes(prompt, base64.b64encode(picture).decode())) if picture else ("", [])
        if screen:
            notes.append({"at": round(at, 2), "screen": screen, "names": names})
        else:
            missed.append(round(at, 2))
        progress((n + 1) / len(chosen) * 100)
    return sorted(notes, key=lambda n: n["at"]), missed


def agree_on_names(notes, known=()):
    """The same name read twice, "Venerate" nine times and "Venerata" five: the common spelling (or the glossary's) wins."""
    count = collections.Counter(x for note in notes for x in re.findall(r"[A-Z][A-Za-z]{5,}", " ".join([note["screen"], *note["names"]])))
    sure = {x for k in known for x in re.findall(r"[A-Za-z]{6,}", k)}
    better = {}
    for word, seen in count.items():
        if any(word.lower() == k.lower() for k in sure):
            continue
        rivals = [(True, count[k], k) for k in sure] + [(False, n, x) for x, n in count.items() if n >= 1.5 * seen and x.lower() != word.lower()]
        close = [r for r in rivals if abs(len(r[2]) - len(word)) <= 1 and r[2][0].lower() == word[0].lower() and _alike(word, r[2]) >= 0.86
                 and not r[2].lower().startswith(word.lower()) and not word.lower().startswith(r[2].lower())]
        if close:
            better[word] = max(close)[2]
    fix = lambda text: re.sub(r"[A-Za-z]{6,}", lambda m: better.get(m[0], m[0]), text)
    return [{**n, "screen": fix(n["screen"]), "names": list(dict.fromkeys(map(fix, n["names"])))} for n in notes]


# ---------- names on screen vs. names heard ----------

NEAR = 60            # seconds between hearing a name and seeing it


def _letters(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _alike(heard, name):
    return difflib.SequenceMatcher(None, _letters(heard), _letters(name)).ratio()


def _same_words(heard, name):
    """Only the ending differs: "ships" for "Ship", "a randomized appearance" for "Randomize Appearance"."""
    a, b = [_letters(x) for x in heard.split()], [_letters(x) for x in name.split()]
    return all(any(abs(len(x) - len(y)) <= 2 and (x.startswith(y) or y.startswith(x)) for x in a) for y in b)


def _score(said, name, near, ordinary):
    """How sure we are that "said" was really "name", or 0."""
    heard, target = _letters(said), _letters(name)
    if abs(len(heard) - len(target)) > 4 or heard == target:
        return 0
    if heard[:1] != target[:1] and not near:
        return 0
    score = _alike(said, name) - 0.01 * abs(len(heard) - len(target))
    a, b = said.split(), name.split()
    if not near:
        need = 0.85
    elif len(a) == len(b) > 1 and all(x[:1].lower() == y[:1].lower() for x, y in zip(a, b)) and not any(map(ordinary, b)):
        need = 0.62      # "Balan Fares" for "Balin Ferrus": both words start right and neither is an everyday word
    elif heard[:1] != target[:1] or len(b) == 1 and len(a) > 1:
        need = 0.8
    else:
        need = 0.71
    if score < need or _same_words(said, name) or (not near or len(a) == 1) and all(map(ordinary, a)):
        return 0
    # "hostile battles" is only like "Hostile Frigate" because of "hostile"
    shared = {_letters(x) for x in a} & {_letters(x) for x in b}
    if shared:
        left, right = ([_letters(x) for x in t if _letters(x) not in shared] for t in (a, b))
        if any(x[:5] == y[:5] for x in left for y in right) or _alike("".join(left), "".join(right)) < 0.55:
            return 0
    return score


def misheard(words, notes, known=(), ordinary=lambda word: False, most=10):
    """[(time, heard, on screen)]: words that sound almost like a name that was on the screen.

    known: names from the glossary, which are already right. ordinary(word): is it an everyday word? Only names with an
    unusual word in them get misheard; menus are full of "History" and "Career Program".
    """
    known = [_letters(k) for k in known if len(_letters(k)) >= 5]
    seen = {}            # name -> when it was on the screen
    for note in notes:
        for full in note["names"]:
            odd = [x for x in full.split() if len(_letters(x)) >= 4 and not ordinary(x)]
            if odd and full != full.lower():
                for name in dict.fromkeys([full] + odd):
                    seen.setdefault(name, []).append(note["at"])
    spoken = {_letters(w["text"]) for w in words}
    # heard exactly as it is written somewhere on the screen: it was right, and another frame was misread
    written = {_letters(x) for note in notes for full in note["names"] for x in [full, *full.split()]}
    best = {}
    for name, times in seen.items():
        target, size = _letters(name), len(name.split())
        # skip names we already know, and the vision model's own misreadings of them
        if len(target) < 6 or target in spoken or any(target in k or k in target or _alike(target, k) > 0.85 for k in known):
            continue
        for i, first in enumerate(words):
            near = any(abs(first["start"] - t) <= NEAR for t in times)
            if not near and size > 1:
                continue
            for n in range(max(1, size - 1), size + 3 if near else 2):
                run = words[i:i + n]
                if len(run) < n or any(w["text"][-1] in ".?!" for w in run[:-1]):
                    break
                said = " ".join(w["text"] for w in run).strip(" .,?!")
                heard = _letters(said)
                score = 0 if heard in known or heard in written else _score(said, name, near, ordinary)
                if score > best.get(heard, (0,))[0]:
                    # "GALLENTE" is just how the menu is drawn
                    best[heard] = (score, i, i + n, said, name.title() if name.isupper() else name)
    # of overlapping finds, like "wrecked ram" and "wrecked ram ale", keep the closest
    found = []
    for _, start, end, said, name in sorted(best.values(), reverse=True):
        if all(end <= a or start >= b for a, b, _, _ in found):
            found.append((start, end, said, name))
    found = [(words[start]["start"], said, name) for start, _, said, name in sorted(found)]
    return found[:most]
