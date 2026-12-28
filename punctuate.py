"""Puts missing punctuation back with a small model made only for that.

It labels each word (nothing, comma, full stop, question mark; capital or not), so it can't change what was said.
The model only reads text, so its answer is weighed against how long the speaker really paused.
"""
import math
import re
from pathlib import Path

import numpy as np

import subtitles

FOLDER = Path(__file__).resolve().parent / "punctuation"
LENGTH = 200         # the model reads 200 word pieces at a time
MARGIN = 20          # words of context on each side of a window whose labels are not used
RUN_ON = 28          # a sentence longer than this, with hardly any commas, is a run-on
SURE = 0.85          # how sure it must be to capitalise a word in the middle of a sentence
NO_PAUSE = 0.09      # seconds; people rarely end a sentence without at least this
PAUSE = 0.5
LONG_PAUSE = 2.5
OPENERS = {"so", "and", "but", "or", "well", "okay", "ok", "then"}
ASKS = {"how", "what", "why", "who", "where", "when", "which"}
VERBS = {"do", "does", "did", "is", "are", "was", "were", "can", "could", "would", "will", "should", "have", "has"}
NOT_TAGS = {"all", "that's", "is", "the", "to", "on", "turn", "your"}
PEOPLE = {"i", "you", "he", "she", "it", "we", "they", "that", "this", "there"}


class Punctuator:
    def __init__(self):
        import onnxruntime
        self.session = onnxruntime.InferenceSession(str(FOLDER / "model.int8.onnx"), providers=["CPUExecutionProvider"])
        self.pieces = {}
        for n, line in enumerate((FOLDER / "bpe.vocab").read_text(encoding="utf-8").splitlines()):
            piece, score = line.split("\t")
            self.pieces[piece] = (n, float(score))
        self.longest = max(map(len, self.pieces))

    def encode(self, word):
        """Best split of a word into known pieces."""
        text = "▁" + word
        best = [(0.0, None, None)] + [(-math.inf, None, None)] * len(text)
        for end in range(1, len(text) + 1):
            for start in range(max(0, end - self.longest), end):
                n, score = self.pieces.get(text[start:end], (None, None))
                if n is None:
                    if end - start > 1:
                        continue
                    n, score = 0, -20.0
                if best[start][0] + score > best[end][0]:
                    best[end] = (best[start][0] + score, start, n)
        ids, at = [], len(text)
        while at:
            ids.append(best[at][2])
            at = best[at][1]
        return ids[::-1]

    def _window(self, coded):
        ids, valid = [1], [1]
        for pieces in coded:
            ids += pieces
            valid += [1] + [0] * (len(pieces) - 1)
        ids, valid = ids + [2], valid + [1]
        labels, pad = sum(valid), LENGTH - len(ids)
        case, mark, _ = self.session.run(None, {
            "token_ids": np.array([ids + [0] * pad], np.int32), "valid_ids": np.array([valid + [0] * pad], np.int32),
            "label_lens": np.array([labels], np.int32)})
        soft = lambda x: np.exp(x - x.max(1, keepdims=True)) / np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True)
        return soft(case[:len(coded)]), soft(mark[:len(coded)])

    def label(self, words):
        """For each plain word: chances of (nothing, comma, full stop, question mark), and of a capital."""
        coded = [self.encode(re.sub(r"[^\w'\-&%$£€+#/@]", "", w.replace("’", "'")).lower() or w)[:LENGTH - 2] for w in words]
        out, start = [], 0
        while len(out) < len(words):
            end, size = start, 2
            while end < len(coded) and size + len(coded[end]) <= LENGTH:
                size += len(coded[end])
                end += 1
            case, mark = self._window(coded[start:end])
            keep = end if end == len(coded) else max(end - MARGIN, len(out) + 1)
            for i in range(len(out), keep):
                out.append((mark[i - start].tolist(), float(case[i - start][1] + case[i - start][2])))
            start = max(keep - MARGIN, start + 1)
            # a window must reach past what is already labelled, or huge words could stall it
            while start < len(out) and sum(map(len, coded[start:len(out) + 1])) + 2 > LENGTH:
                start += 1
        return out


def _is_question(sentence):
    """Does it open like one? "how you doing", "so do you remember..." but not "what I'll do is..."."""
    while len(sentence) > 1 and sentence[0] in OPENERS:
        sentence = sentence[1:]
    if len(sentence) >= 3 and sentence[-1] == "right" and sentence[-2] not in NOT_TAGS:
        return True   # "that's the place I have to go, right?"
    if sentence[0] in ASKS:
        return len(sentence) <= 6
    return len(sentence) > 1 and sentence[0] in VERBS and sentence[1] in PEOPLE


def choose(chances, pause, sentence):
    nothing, comma, stop, question = chances
    weight = 0.25 if pause < NO_PAUSE else 2.5 if pause >= LONG_PAUSE else 1.5 if pause >= PAUSE else 1.0
    if (stop + question) * weight > max(nothing, comma):
        return "?" if question * (2.5 if _is_question(sentence) else 1) > stop else "."
    return "," if comma > nothing else ""


def _ends(word):
    return word.endswith((".", "?", "!"))


def _stretches(words):
    """(start, end) of every sentence, also splitting where Whisper switched from its lowercase style to normal."""
    start = 0
    lowercase = True   # nothing but lowercase since start
    for i, w in enumerate(words):
        capital = w["text"][:1].isupper()
        if capital and lowercase and i - start >= 8:
            yield start, i
            start = i
        lowercase = (lowercase or i == start) and not capital
        if _ends(w["text"]) or i == len(words) - 1:
            yield start, i + 1
            start, lowercase = i + 1, True


def _run_on(part):
    commas = sum(w["text"].endswith(",") for w in part)
    plain = not any(w["text"][:1].isupper() or w["text"][-1:] in ",.?!" for w in part)
    return len(part) > RUN_ON and commas < len(part) / 12 or plain and len(part) >= 8


def restore(words, model=None):
    """Returns (words, how many stretches were fixed). Times and letters never change."""
    out = [dict(w) for w in words]
    todo = [(s, e) for s, e in _stretches(words) if _run_on(words[s:e])]
    joined = []
    for s, e in todo:   # neighbours are read together, so a sentence can run across the join
        if joined and joined[-1][1] == s and not _ends(words[s - 1]["text"]) and not words[s]["text"][:1].isupper():
            joined[-1] = (joined[-1][0], e)
        else:
            joined.append((s, e))
    if joined and model is None:
        model = Punctuator()
    for s, e in joined:
        # "uh" and repeats confuse the model, so it reads the clean version
        clean = subtitles.without_stumbles([{**w, "at": i} for i, w in enumerate(out[s:e], s)])
        before, sentence = ".", []
        for n, (w, (chances, capital)) in enumerate(zip(clean, model.label([w["text"] for w in clean]))):
            i = w["at"]
            text = re.sub(r"[,.?!]+$", "", out[i]["text"])
            sentence.append(subtitles._plain(text))
            pause = clean[n + 1]["start"] - w["end"] if n + 1 < len(clean) else 9
            mark = choose(chances, pause, sentence)
            # an ending Whisper heard for itself wins
            own = out[i]["text"][len(text):]
            mark = own if own and own[-1] in ".?!" else mark or own
            if not before and capital >= SURE and text[:1].islower():
                text = text[0].upper() + text[1:]
            out[i]["text"] = text + mark
            before = mark
            if _ends(mark):
                sentence = []
        last = clean[-1]["at"] if clean else e - 1
        if not _ends(out[last]["text"]):
            out[last]["text"] = out[last]["text"].rstrip(",") + "."
    return out, len(joined)
