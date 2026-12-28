"""Turn timed words into subtitles and a readable transcript. No AI in here, so it is easy to test."""
import re

MAX_LINE = 42        # characters per line, the usual subtitle limit
MAX_SECONDS = 6.0    # longest time one subtitle stays up
MIN_SECONDS = 1.0    # shortest, when there is room before the next one
JOIN_SECONDS = 7.0   # a stray word may stretch a subtitle to this
JOIN_PAUSE = 2.5     # and may cross a pause up to this long
PAUSE = 0.7          # a silence this long always starts a new subtitle
LINGER = 0.25        # keep a subtitle up slightly after the last word
SENTENCE_END = (".", "?", "!", "…")
CLAUSE_END = SENTENCE_END + (",", ";", ":")


def flatten_words(segments):
    """Aligned segments -> [{text, start, end}], filling in words that got no timing (like "2014")."""
    words = []
    for seg in segments:
        raw = seg.get("words") or [{"word": w} for w in seg.get("text", "").split()]
        raw = [w for w in raw if w.get("word", "").strip()]
        i = 0
        while i < len(raw):
            if raw[i].get("start") is not None and raw[i].get("end") is not None:
                words.append((raw[i]["word"], raw[i]["start"], raw[i]["end"]))
                i += 1
                continue
            j = i
            while j < len(raw) and (raw[j].get("start") is None or raw[j].get("end") is None):
                j += 1
            # share the untimed stretch equally between its words
            left = raw[i - 1]["end"] if i else seg["start"]
            right = raw[j]["start"] if j < len(raw) else seg["end"]
            step = max(right - left, 0) / (j - i)
            for k in range(i, j):
                words.append((raw[k]["word"], left + step * (k - i), left + step * (k - i + 1)))
            i = j
    out, clock = [], 0.0
    for text, start, end in words:
        start = max(float(start), clock)
        end = max(float(end), start + 0.02)
        out.append({"text": text.strip(), "start": round(start, 3), "end": round(end, 3)})
        clock = start
    return out


def tidy(words, glossary=()):
    """Fix capitals: "i" -> "I", sentence starts, and glossary names ("bitcoin" -> "Bitcoin"). And censored words."""
    # Whisper sometimes censors itself ("f***ing") and sometimes doesn't: always write what was said
    out = [{**w, "text": re.sub(r"\b(f|sh)\*+(?:t\b|k\b)?", lambda m: "fuck" if m[1].lower() == "f" else "shit", w["text"], flags=re.I)}
           if "*" in w["text"] else dict(w) for w in words]
    bare = [re.sub(r"^\W+|\W+$", "", w["text"]) for w in out]
    for term in glossary:
        parts = term.split()
        if term == term.lower():
            continue
        for i in range(len(out) - len(parts) + 1):
            if [b.lower() for b in bare[i:i + len(parts)]] == [x.lower() for x in parts]:
                for k, part in enumerate(parts):
                    out[i + k]["text"] = out[i + k]["text"].replace(bare[i + k], part, 1)
    fresh = True
    for w in out:
        t = re.sub(r"^i(?=$|['’.,?!…;:])", "I", w["text"])
        if fresh and t[:1].islower():
            t = t[0].upper() + t[1:]
        w["text"] = t
        fresh = t.endswith((".", "?", "!")) and not t.endswith("..")
    return out


def correct(words, fixes):
    """Apply the glossary's "heard => meant" lines. fixes is [(heard, meant)]."""
    out = [dict(w) for w in words]
    for heard, meant in fixes:
        old, new = [_plain(x) for x in heard.split()], meant.split()
        i = 0
        while old and new and i + len(old) <= len(out):
            run = out[i:i + len(old)]
            if [_plain(w["text"]) for w in run] != old:
                i += 1
                continue
            end = re.search(r"[.,?!]*$", run[-1]["text"]).group()
            if len(new) == len(run):
                times = [(w["start"], w["end"]) for w in run]
            else:
                a, step = run[0]["start"], (run[-1]["end"] - run[0]["start"]) / len(new)
                times = [(a + step * k, a + step * (k + 1)) for k in range(len(new))]
            if len(new) == len(run):
                fixed = [w["text"] if _plain(t) == o else t for t, o, w in zip(new, old, run)]
                fixed[-1] = re.sub(r"[.,?!]*$", "", fixed[-1])
            else:
                fixed = new
            out[i:i + len(old)] = [{**run[0], "text": t, "start": round(x, 3), "end": round(y, 3)}
                                   for t, (x, y) in zip(fixed, times)]
            out[i + len(new) - 1]["text"] += end
            i += len(new)
    return out


def _plain(token):
    return re.sub(r"[^\w']+", "", token.replace("’", "'")).lower()


FILLERS = {"uh", "uhh", "um", "umm", "uhm", "erm"}
REPEATS_ON_PURPOSE = {"very", "really", "so", "no", "yeah", "yes", "bye", "that", "had", "ha", "haha", "go", "wait",
                      "okay", "ok", "hey", "please", "never", "way", "much", "many", "more", "again", "achha", "haan"}


def without_stumbles(words):
    """Drop "uh", accidental repeats ("if if he", "it will be it will be") and cut-off words for the subtitles."""
    out, stuttered = [], False
    for w in words:
        if _plain(w["text"]) in FILLERS:
            stuttered = True
            # keep a full stop that was sitting on the "uh"
            if out and w["text"][-1] in ".?!" and not out[-1]["text"].endswith(SENTENCE_END):
                out[-1]["text"] = out[-1]["text"].rstrip(",") + w["text"][-1]
            continue
        # "that um that" is a stumble even though "that that" can be fine
        if stuttered and out and out[-1].get("who") == w.get("who") and _plain(out[-1]["text"]) == _plain(w["text"]) and not out[-1]["text"].endswith(SENTENCE_END):
            out.pop()
        stuttered = False
        out.append(dict(w))
    # a word cut off and restarted: "I lo, I will look"
    i = 0
    while i + 3 < len(out):
        a, cut, b = (_plain(w["text"]) for w in out[i:i + 3])
        later = [_plain(w["text"]) for w in out[i + 3:i + 6]]
        if a == b and 0 < len(cut) <= 4 and any(x != cut and x.startswith(cut) for x in later):
            del out[i:i + 2]
        else:
            i += 1
    before = None
    while before != len(out):   # removing one repeat can reveal another
        before = len(out)
        for size in (4, 3, 2, 1):
            _drop_repeats(out, size)
    return out


def _drop_repeats(out, size):
    i = 0
    while i + 2 * size <= len(out):
        a, b = out[i:i + size], out[i + size:i + 2 * size]
        same = [(_plain(w["text"]), w.get("who")) for w in a] == [(_plain(w["text"]), w.get("who")) for w in b]
        stops = any(w["text"].endswith(SENTENCE_END) for w in a)
        plain = {_plain(w["text"]) for w in a}
        meant = len(plain) == 1 and (plain <= REPEATS_ON_PURPOSE or min(plain).isdigit())
        if same and not stops and not meant and b[0]["start"] - a[-1]["end"] < JOIN_PAUSE:
            if a[0]["text"][:1].isupper():
                b[0]["text"] = b[0]["text"][:1].upper() + b[0]["text"][1:]
            del out[i:i + size]
        else:
            i += 1


def _text(words):
    return " ".join(w["text"] for w in words)


def wrap(text):
    """One line if it fits, otherwise the most even two-line split. None if it needs more than two."""
    if len(text) <= MAX_LINE:
        return [text]
    parts = text.split(" ")
    best = None
    for i in range(1, len(parts)):
        a, b = " ".join(parts[:i]), " ".join(parts[i:])
        if len(a) <= MAX_LINE and len(b) <= MAX_LINE:
            score = abs(len(a) - len(b)) - (12 if a.endswith(CLAUSE_END) else 0)
            if best is None or score < best[0]:
                best = (score, [a, b])
    if best:
        return best[1]
    return [text] if len(parts) == 1 else None


def _stray(group):
    return len(group) < 3 or len(_text(group)) < 14


def _join_strays(groups):
    """Subtitles of a word or two flash by and look broken: attach them to a neighbour in the same sentence."""
    out = []
    for g in groups:
        p = out[-1] if out and out[-1][-1].get("who") == g[0].get("who") else None
        if (p and (_stray(p) or _stray(g)) and not p[-1]["text"].endswith(SENTENCE_END)
                and g[0]["start"] - p[-1]["end"] <= JOIN_PAUSE
                and g[-1]["end"] - p[0]["start"] <= JOIN_SECONDS and wrap(_text(p + g))):
            out[-1] = p + g
        elif (p and _stray(g) and len(p) > 5 and not p[-1]["text"].endswith(SENTENCE_END)
                and g[0]["start"] - p[-1]["end"] <= PAUSE):
            # no room to join: share the words out more evenly instead
            both = p + g
            options = [i for i in range(3, len(both) - 2) if wrap(_text(both[:i])) and wrap(_text(both[i:]))]
            middle = len(both) * 0.6
            cut = min(options, default=len(p), key=lambda i: abs(i - middle) - 6 * both[i - 1]["text"].endswith(CLAUSE_END)
                      - 5 * min(both[i]["start"] - both[i - 1]["end"], 0.5))
            out[-1:] = [both[:cut], both[cut:]]
        else:
            out.append(g)
    return out


def make_cues(words, other=""):
    groups, cur = [], []
    for w in words:
        if cur:
            pause = w["start"] - cur[-1]["end"] > PAUSE or w.get("who") != cur[-1].get("who")
            # short sentences share a subtitle, unless it opened with the tail of an earlier one
            tail = bool(groups) and not groups[-1][-1]["text"].endswith(SENTENCE_END)
            sentence = cur[-1]["text"].endswith(SENTENCE_END) and (tail or len(_text(cur)) >= 15)
            full = wrap(_text(cur + [w])) is None or w["end"] - cur[0]["start"] > MAX_SECONDS
            if pause or sentence:
                groups.append(cur)
                cur = []
            elif full:
                # break at the last comma if that doesn't leave a tiny subtitle behind
                cut = len(cur)
                for i in range(len(cur) - 1, 0, -1):
                    if cur[i - 1]["text"].endswith(CLAUSE_END) and len(_text(cur[:i])) >= MAX_LINE * 0.6:
                        cut = i
                        break
                else:
                    # no comma: break where the speaker paused most, in the second half
                    gaps = [(cur[i]["start"] - cur[i - 1]["end"], i) for i in range(len(cur) // 2 + 1, len(cur))]
                    gaps.append((w["start"] - cur[-1]["end"], len(cur)))
                    if max(gaps)[0] >= 0.15:
                        cut = max(gaps)[1]
                groups.append(cur[:cut])
                cur = cur[cut:]
                if cur and wrap(_text(cur + [w])) is None:
                    groups.append(cur)
                    cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    groups = _join_strays(groups)

    cues = []
    for n, g in enumerate(groups):
        start = g[0]["start"]
        end = max(g[-1]["end"] + LINGER, start + MIN_SECONDS)
        if n + 1 < len(groups):
            end = min(end, groups[n + 1][0]["start"])
        text = _text(g)
        if other and g[0].get("who") and (n == 0 or not groups[n - 1][0].get("who")):
            text = f"[{other}] {text}"      # only where the other voice starts talking
        cues.append({"start": start, "end": max(end, start + 0.05), "lines": wrap(text) or wrap(_text(g)) or [_text(g)]})
    return cues


def srt_time(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def to_srt(cues):
    return "\n".join(
        f"{i}\n{srt_time(c['start'])} --> {srt_time(c['end'])}\n" + "\n".join(c["lines"]) + "\n"
        for i, c in enumerate(cues, 1)
    )


def clock(t):
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02}:{t % 60:02}" if t >= 3600 else f"{t // 60}:{t % 60:02}"


def to_transcript(words, other="Other voice"):
    """Paragraphs with a timestamp, broken at pauses between sentences and when someone else speaks."""
    paras, cur = [], []
    for w in words:
        if cur:
            gap = w["start"] - cur[-1]["end"]
            ended = cur[-1]["text"].endswith(SENTENCE_END)
            if (ended and (gap > 1.5 and len(cur) >= 25 or len(cur) >= 80)
                    or gap > 6 and len(cur) >= 12 or gap > 30 or len(cur) >= 200 or w.get("who") != cur[-1].get("who")):
                paras.append(cur)
                cur = []
        cur.append(w)
    if cur:
        paras.append(cur)
    return "\n\n".join(f"[{clock(p[0]['start'])}] {other + ': ' if p[0].get('who') else ''}{_text(p)}" for p in paras) + "\n"
