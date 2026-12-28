"""Shrinks words that the aligner stretched across a silence.

It has to put every moment somewhere, so a short "okay" before a pause can come out 5 seconds long.
The loudness of the audio shows where the word really was.
"""
import numpy as np

FRAME = 0.02         # seconds per loudness reading
STRETCHED = 1.0      # nobody holds a normal word this long
QUIET = 0.12         # fraction of the usual speaking loudness that counts as silence (about -18 dB)


def loudness(audio, rate):
    step = int(rate * FRAME)
    usable = len(audio) // step * step
    return np.sqrt((audio[:usable].reshape(-1, step) ** 2).mean(1) + 1e-12)


def _runs(loud, start, end):
    """Stretches of sound between two times, ignoring dips shorter than 0.2 s."""
    a, b = max(int(start / FRAME), 0), min(int(round(end / FRAME)), len(loud))
    runs = []
    for i in range(a, b):
        if loud[i]:
            if runs and i - runs[-1][1] <= 0.2 / FRAME:
                runs[-1][1] = i + 1
            else:
                runs.append([i, i + 1])
    return [(max(x * FRAME, start), min(y * FRAME, end)) for x, y in runs if y - x >= 2]


def settle(words, audio, rate):
    level = loudness(audio, rate)
    mean = lambda w: level[int(w["start"] / FRAME):max(int(w["end"] / FRAME), int(w["start"] / FRAME) + 1)]
    normal = [float(mean(w).mean()) for w in words if 0.1 <= w["end"] - w["start"] <= 0.8 and len(mean(w))]
    if not normal:
        return words
    loud = level > np.median(normal) * QUIET
    out = [dict(w) for w in words]
    for i, w in enumerate(out):
        if w["end"] - w["start"] > STRETCHED:
            runs = [r for r in _runs(loud, w["start"], w["end"]) if r[1] - r[0] >= 0.1]
            ends = w["text"].endswith((".", "?", "!"))
            opens = i == 0 or out[i - 1]["text"].endswith((".", "?", "!"))
            if runs and opens and not ends:       # "[silence] Okay, so": the word is at the end, next to its sentence
                a, b = runs[-1]
                w["start"], w["end"] = max(a, b - STRETCHED), b
            elif runs:                            # "let's do this. [silence]": it is at the start
                a, b = runs[0] if ends else max(runs, key=lambda r: r[1] - r[0])
                w["start"], w["end"] = a, min(b, a + STRETCHED)
        w["start"], w["end"] = round(float(w["start"]), 3), round(float(max(w["end"], w["start"] + 0.02)), 3)
    return out
