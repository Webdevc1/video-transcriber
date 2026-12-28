"""Tells the video maker's voice from everyone else's (game characters, guests, videos he plays).

A small model turns a piece of speech into a list of numbers that comes out similar for the same person. His own numbers
are learned from recordings where the mic has its own track, and stay on this PC in voice.npz.
"""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROFILE = HERE / "voice.npz"
MODEL = HERE / "models" / "voice" / "eres2net_voxceleb.onnx"
URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
       "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx")
SHA = "c4947caf150b8502fdd75bbe4089b971ab1ec42e90ee3ba547faca2cde44d9ee"
RATE = 16000
SHORTEST = 0.5       # seconds; anything shorter is decided by its neighbours
SOLID = 2.0          # seconds after which a voice can be judged well
LONGEST = 8.0
BREAK = 0.6          # a pause this long may be a change of speaker
VERSION = 1


class NoVoices(Exception):
    """Voices can't be told apart for this video. Everything else still works."""


class VoiceModel:
    def __init__(self):
        if not MODEL.exists():
            _download()
        import onnxruntime
        self.session = onnxruntime.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])

    def __call__(self, audio):
        import torch
        import torchaudio.compliance.kaldi as kaldi
        sound = torch.from_numpy(np.array(audio, np.float32))[None]
        bands = kaldi.fbank(sound, num_mel_bins=80, sample_frequency=RATE, dither=0.0).numpy()
        return _unit(self.session.run(None, {"x": (bands - bands.mean(0))[None].astype(np.float32)})[0][0])


def _download():
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(URL, timeout=120) as r:
            data = r.read()
    except OSError as e:
        raise NoVoices(f"couldn't download the voice model ({e}).")
    if hashlib.sha256(data).hexdigest() != SHA:
        raise NoVoices("the voice model download was damaged. Run this again.")
    MODEL.write_bytes(data)


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)


def turns(words):
    """(start, end) word ranges that surely have one speaker: cut at sentence ends, pauses and every few seconds."""
    out, start = [], 0
    for i, w in enumerate(words):
        last = i == len(words) - 1
        if (last or w["text"].endswith((".", "?", "!")) or words[i + 1]["start"] - w["end"] > BREAK
                or words[i + 1]["end"] - words[start]["start"] > LONGEST):
            out.append((start, i + 1))
            start = i + 1
    return out


def _cut(words, audio, turn):
    return audio[int(words[turn[0]]["start"] * RATE):int(words[turn[1] - 1]["end"] * RATE)]


# ---------- learning his voice ----------

def learn(words, audio, model, source, progress=lambda pct: None):
    """Add a clean mic recording to voice.npz. Returns how many seconds it learned from."""
    long = [t for t in turns(words) if len(_cut(words, audio, t)) >= SOLID * RATE]
    long = long[::max(1, len(long) // 80)]
    if len(long) < 5:
        return 0
    prints = []
    for n, t in enumerate(long):
        prints.append(model(_cut(words, audio, t)))
        progress((n + 1) / len(long) * 100)
    prints = np.array(prints)
    middle = _unit(prints.mean(0))
    same = prints @ middle > 0.4          # leave out coughs, laughs and music
    if same.sum() < 5:
        return 0
    known = _load()
    known[source] = _unit(prints[same].mean(0))
    np.savez(PROFILE, names=np.array(list(known)[-12:]), prints=np.array(list(known.values())[-12:]))
    return sum(len(_cut(words, audio, t)) for t, s in zip(long, same) if s) / RATE


def _load():
    if not PROFILE.exists():
        return {}
    try:
        with np.load(PROFILE) as f:
            return dict(zip(map(str, f["names"]), f["prints"]))
    except (OSError, ValueError, KeyError):
        return {}


def learned_from():
    return list(_load())


# ---------- who is speaking ----------

def _split(scores):
    """The value that best separates two groups of numbers."""
    s = np.sort(scores)
    best = max(range(1, len(s)), key=lambda i: i * (len(s) - i) * (s[i:].mean() - s[:i].mean()) ** 2)
    return (s[best - 1] + s[best]) / 2, s[best:].mean() - s[:best].mean()


def _groups(prints, like=0.55):
    """Average print of every other voice that speaks more than once."""
    groups = []
    for p in prints:
        best = max(groups, key=lambda g: float(_unit(g[0]) @ p), default=None)
        if best is not None and float(_unit(best[0]) @ p) > like:
            best[0], best[1] = best[0] + p, best[1] + 1
        else:
            groups.append([p.copy(), 1])
    return [_unit(g[0]) for g in groups if g[1] > 1]


def tell_apart(words, audio, model, progress=lambda pct: None):
    """Marks words spoken by someone else with who="other". Returns (words, details for checking)."""
    known = _load()
    if not known:
        raise NoVoices("it doesn't know your voice yet. Run one raw recording first, where your mic has its own track.")
    if not words:
        return words, []
    me = _unit(np.mean(list(known.values()), axis=0))
    parts = turns(words)
    seconds = np.array([len(_cut(words, audio, t)) / RATE for t in parts])
    prints = []
    for n, t in enumerate(parts):
        prints.append(model(_cut(words, audio, t)) if seconds[n] >= SHORTEST else np.zeros_like(me))
        progress((n + 1) / len(parts) * 100)
    prints = np.array(prints)
    mine = prints @ me
    solid = seconds >= SOLID
    if solid.sum() < 6:
        solid = seconds >= SHORTEST
    if solid.sum() < 4:
        return words, []
    line, gap = _split(mine[solid])
    if gap < 0.15:                        # everyone sounds alike: a single speaker
        line = 0.3
    line = float(np.clip(line, 0.25, 0.5))

    # his voice sounds different in a finished video (music, effects), so compare with how he and the others sound in it
    sure_me, sure_other = solid & (mine > line + 0.08), solid & (mine < line - 0.08)
    if sure_me.sum() < 3:
        raise NoVoices("it couldn't find your voice in this video.")
    here = _unit(prints[sure_me].mean(0) + me)
    others = _groups(prints[sure_other])
    lean = prints @ here - (np.max([prints @ o for o in others], axis=0) if others else line)
    lean = lean + (mine - line)           # above zero: him

    # a lone short "okay" says little by itself: weigh it with its neighbours
    strength = np.where(seconds >= SHORTEST, lean * 6 * np.sqrt(np.minimum(seconds, 4)), 0.15)   # most stray mutters are his
    path, back = np.array([strength[0], -strength[0] - 0.5]), []
    for n in range(1, len(parts)):
        pause = words[parts[n][0]]["start"] - words[parts[n - 1][1] - 1]["end"]
        switch = 2.0 - min(max(pause, 0), 1)      # a longer pause makes a change of speaker likelier
        stay = np.array([[0, -switch], [-switch, 0]]) + path[:, None]      # from (him, other) to (him, other)
        back.append(stay.argmax(0))
        path = stay.max(0) + np.array([strength[n], -strength[n]])
    state = [int(path.argmax())]
    for b in reversed(back):
        state.append(int(b[state[-1]]))
    state.reverse()

    out = [dict(w) for w in words]
    details = []
    for (a, b), other, s, m, l in zip(parts, state, seconds, mine, lean):
        for w in out[a:b]:
            w.pop("who", None)
            if other:
                w["who"] = "other"
        details.append([round(float(words[a]["start"]), 2), round(float(s), 2), round(float(m), 2), round(float(l), 2), "other" if other else "me",
                        " ".join(w["text"] for w in words[a:b])[:60]])
    return out, details
