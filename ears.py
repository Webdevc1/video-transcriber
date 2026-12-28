"""A second listener. Whisper sometimes skips a whole sentence, or its words get timed many seconds too early around a
silence. Parakeet (NVIDIA, on the processor) hears the same audio on its own, and the two are compared: skipped sentences
come back, and words that were timed wrong move to where they were really said.
"""
import difflib
import hashlib
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parent / "models" / "ears"
NAME = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{NAME}.tar.bz2"
SHA = "a9f4d77966a4e739464084347424dbaf284f905534cf9864b76bdeb684de4bcc"      # the file of 24 Dec 2026, compared with the one before
RATE = 16000
FRAME = 0.08         # seconds per step of the model
LONGEST = 28         # seconds listened to at once
FAR = 0.7            # seconds; the two listeners normally agree within 0.15
FILLERS = {"uh", "um", "mm", "hmm", "mhm", "ah", "eh"}
VERSION = 1


class NoEars(Exception):
    """The second listener can't work. Everything else still does."""


def ready():
    return (FOLDER / NAME / "tokens.txt").exists()


class Parakeet:
    def __init__(self, progress=lambda pct: None):
        home = FOLDER / NAME
        if not ready():
            _download(progress)
        import onnxruntime
        from faster_whisper.feature_extractor import FeatureExtractor
        self.encoder, self.decoder, self.joiner = (
            onnxruntime.InferenceSession(str(home / f"{part}.int8.onnx"), providers=["CPUExecutionProvider"])
            for part in ("encoder", "decoder", "joiner"))
        self.tokens = [line.rsplit(" ", 1)[0] for line in (home / "tokens.txt").read_text(encoding="utf-8").splitlines()]
        self.blank = len(self.tokens) - 1
        self.mels = FeatureExtractor.get_mel_filters(RATE, 512, 128).astype(np.float32)
        self.window = np.pad(np.hanning(400), 56).astype(np.float32)

    def _bands(self, audio):
        sound = np.append(audio[0], audio[1:] - 0.97 * audio[:-1]).astype(np.float32)
        sound = np.pad(sound, 256)
        pieces = np.lib.stride_tricks.sliding_window_view(sound, 512)[::160] * self.window
        bands = np.log(self.mels @ (np.abs(np.fft.rfft(pieces)) ** 2).T + 2 ** -24)
        return ((bands - bands.mean(1, keepdims=True)) / (bands.std(1, ddof=1, keepdims=True) + 1e-5)).astype(np.float32)

    def __call__(self, audio):
        """[[word, start, end, how sure (0-1)], ...] for up to half a minute of audio."""
        bands = self._bands(audio)
        out, length = self.encoder.run(None, {"audio_signal": bands[None], "length": np.array([bands.shape[1]], np.int64)})
        states = [np.zeros((2, 1, 640), np.float32)] * 2

        def remember(token, states):
            seen, _, a, b = self.decoder.run(None, {"targets": np.array([[token]], np.int32), "target_length": np.array([1], np.int32),
                                                    "states.1": states[0], "onnx::Slice_3": states[1]})
            return seen, [a, b]

        seen, states = remember(self.blank, states)
        words, at, here = [], 0, 0
        while at < length[0]:
            scores = self.joiner.run(None, {"encoder_outputs": out[:, :, at:at + 1], "decoder_outputs": seen})[0].reshape(-1)
            letters, steps = scores[:self.blank + 1], int(scores[self.blank + 1:].argmax())
            token = int(letters.argmax())
            if token != self.blank:
                sure = float(1 / np.exp(letters - letters[token]).sum())
                text, time = self.tokens[token], at * FRAME
                if text.startswith("\u2581") or not words:
                    words.append([text.lstrip("\u2581"), time, time + FRAME, [sure]])
                else:
                    words[-1][0] += text
                    if re.search(r"\w", text):        # a comma may only be written well after the word
                        words[-1][2] = time + FRAME
                    words[-1][3].append(sure)
                seen, states = remember(token, states)
            here = 0 if steps else here + 1
            at += steps or int(token == self.blank or here > 8)
        return [[t, round(a, 2), round(max(b, a + FRAME), 2), round(float(np.mean(s)), 2)] for t, a, b, s in words if re.search(r"\w", t)]


def _download(progress):
    FOLDER.mkdir(parents=True, exist_ok=True)
    pack, digest, done = FOLDER / "download.part", hashlib.sha256(), 0
    refused = FOLDER / "refused.txt"
    changed = NoEars("its download isn't the file that was tested; it may have been replaced online. Tell Claude.")
    if refused.exists() and refused.read_text(encoding="utf-8") == SHA:      # don't fetch half a GB again just to refuse it
        raise changed
    try:
        with urllib.request.urlopen(URL, timeout=120) as r, open(pack, "wb") as f:
            size = int(r.headers.get("Content-Length") or 0)
            while block := r.read(1 << 20):
                f.write(block)
                digest.update(block)
                done += len(block)
                progress(done / size * 100 if size else 0)
    except OSError as e:
        raise NoEars(f"couldn't download it ({e}).")
    if size and done < size:
        raise NoEars("the download was cut off. Run this again.")
    if digest.hexdigest() != SHA:
        pack.unlink()
        refused.write_text(SHA, encoding="utf-8")
        raise changed
    half = FOLDER / "unpacking"
    shutil.rmtree(half, ignore_errors=True)
    with tarfile.open(pack, "r:bz2") as t:
        t.extractall(half, filter="data")
    (half / NAME).rename(FOLDER / NAME)
    for leftover in (pack, half):
        try:
            leftover.unlink() if leftover.is_file() else leftover.rmdir()
        except OSError:
            pass


def pieces(audio):
    """(start, end) samples of stretches short enough for the model, cut where it is quietest."""
    out, start, step = [], 0, RATE // 8
    while start < len(audio):
        end = min(len(audio), start + LONGEST * RATE)
        if end < len(audio):
            low = end - 10 * RATE
            loud = [float((audio[i:i + 2 * step] ** 2).mean()) for i in range(low, end - 2 * step, step)]
            end = low + (int(np.argmin(loud)) + 1) * step
        out.append((start, end))
        start = end
    return out


def listen(audio, model, progress=lambda pct: None):
    """Everything the second listener hears: [[word, start, end, how sure], ...]"""
    heard = []
    for a, b in pieces(audio):
        if b - a > RATE // 2 and np.abs(audio[a:b]).max() > 1e-3:
            part = model(audio[a:b])
            if part and heard and not heard[-1][0].endswith((".", "?", "!")) and part[0][0] != "I" and not part[0][0].startswith("I'"):
                part[0][0] = part[0][0][0].lower() + part[0][0][1:]       # it starts every piece with a capital
            heard += [[t, round(s + a / RATE, 2), round(e + a / RATE, 2), p] for t, s, e, p in part]
        progress(b / len(audio) * 100)
    return heard


# ---------- comparing the two ----------

def _plain(text):
    return re.sub(r"[^\w']", "", text.lower())


def _agreed(words, heard):
    """Pairs (index in words, index in heard) that are surely the same word."""
    a, b = [_plain(w["text"]) for w in words], [_plain(h[0]) for h in heard]
    pairs = []
    for block in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        run = [(block.a + k, block.b + k) for k in range(block.size)]
        moved = [abs(words[i]["start"] - heard[j][1]) for i, j in run]
        if run and (min(moved) < 1.5 or (len(run) >= 3 and min(moved) < LONGEST + 5)):
            pairs += run
    # a lone "okay" can pair up with the wrong one: drop pairs that sit far off while their neighbours don't
    shift = [heard[j][1] - words[i]["start"] for i, j in pairs]
    return [p for n, p in enumerate(pairs) if abs(shift[n]) < 1.5
            or sum(abs(shift[m] - shift[n]) < 3 for m in range(max(0, n - 3), min(len(pairs), n + 4))) >= 4]


def compare(words, heard):
    """Returns (words with wrong times moved and skipped sentences added, how many moved, how many added)."""
    if not words or not heard:
        return words, 0, 0
    pairs = _agreed(words, heard)
    if len(pairs) < 0.3 * min(len(words), len(heard)):      # not the same recording, or one of them heard nonsense
        return words, 0, 0
    out = [dict(w) for w in words]
    moved = 0
    for i, j in pairs:
        if abs(out[i]["start"] - heard[j][1]) > FAR:
            out[i]["start"], out[i]["end"] = heard[j][1], heard[j][2]
            moved += 1
    paired = {i for i, _ in pairs}
    lost = [w for i, w in enumerate(words) if i not in paired]
    result, added = [], 0
    for (i1, j1), (i2, j2) in zip([(-1, -1)] + pairs, pairs + [(len(words), len(heard))]):
        if i1 >= 0:
            result.append(out[i1])
        begin = out[i1]["end"] if i1 >= 0 else 0.0
        finish = out[i2]["start"] if i2 < len(words) else max(heard[-1][2], words[-1]["end"]) + 0.1
        mine, other = out[i1 + 1:i2], heard[j1 + 1:j2]
        if mine and not (mine[0]["start"] >= begin - 0.3 and mine[-1]["end"] <= finish + 0.3):
            _place(mine, other, begin, finish)
            moved += len(mine)
        near = [w for w in out[max(0, i1 - 9):i1 + 1] + out[i2:i2 + 10] if other and other[0][1] - 5 < w["start"] < other[-1][2] + 5]
        new = _skipped(mine, other, near + lost)
        added += len(new)
        result += sorted(mine + new, key=lambda w: w["start"]) if new else mine
    for n in range(len(result) - 2, -1, -1):        # a moved word never jumps past the one after it
        result[n]["start"] = min(result[n]["start"], round(result[n + 1]["start"] - 0.06, 3))
    for a, b in zip(result, result[1:]):
        a["end"] = round(max(a["start"] + 0.02, min(a["end"], b["start"])) if b["start"] > a["start"] else a["end"], 3)
    return result, moved, added


def _place(mine, other, begin, finish):
    """Words only Whisper heard, stranded outside the gap they belong in: put them on the other listener's words there."""
    if other:
        spots = [other[k * len(other) // len(mine)] for k in range(len(mine))]
        first, last = other[0][1], other[-1][2]
        for k, w in enumerate(mine):
            w["start"] = round(spots[k][1] if len(other) >= len(mine) else first + (last - first) * k / len(mine), 3)
    else:
        each = min(0.3, max(finish - begin, 0.05) / len(mine))
        late = abs(mine[0]["start"] - finish) < abs(mine[0]["start"] - begin)
        first = finish - each * len(mine) if late else begin
        for k, w in enumerate(mine):
            w["start"] = round(first + each * k, 3)
    for w, after in zip(mine, mine[1:] + [{"start": finish}]):
        w["end"] = round(min(w["start"] + 0.3, max(after["start"], w["start"] + 0.05)), 3)


def _skipped(mine, other, around, least=3, sure=0.75):
    """Runs of words only the second listener heard, at a time when Whisper wrote nothing."""
    free = [h for h in other if not any(w["start"] - 0.25 < h[2] and h[1] < w["end"] + 0.25 for w in mine)]
    real = [h for h in free if _plain(h[0]) not in FILLERS]
    if len(real) < least or np.mean([h[3] for h in real]) < sure:
        return []
    # a few words that are also written close by are a stutter Whisper tidied up, or words it put somewhere else
    known = {_plain(w["text"]) for w in around if abs(w["start"] - real[0][1]) < 35}
    if len(real) < 12 and sum(_plain(h[0]) in known or len(_plain(h[0])) < 2 for h in real) >= len(real) / 2:
        return []
    return [{"text": h[0], "start": h[1], "end": h[2]} for h in real]
