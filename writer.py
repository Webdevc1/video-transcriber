"""Talks to Ollama: writes the summary and the chapters, and passes frames to the vision model."""
import difflib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import subtitles

URL = "http://127.0.0.1:11434"
PREFER = ("qwen3.5", "llama3.1", "gemma", "qwen3", "mistral")
SUMMARY_WORDS = 3000  # words per summary request
CONTEXT = 8192


class NoWriter(Exception):
    """Ollama can't be used right now. The subtitles still come out, just without the summary."""


def _request(path, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise NoWriter(f"Ollama said: {_reason(e)}")
    except ValueError:
        raise NoWriter("Ollama sent back something unreadable.")
    except OSError as e:
        raise NoWriter(f"Ollama isn't answering ({e}).")


def _reason(error):
    text = error.read().decode("utf-8", "replace")
    try:
        return str(json.loads(text)["error"])[:300]
    except (ValueError, KeyError, TypeError):
        return text[:300]


def pull(model, progress=lambda pct: None):
    """Download a model into Ollama, once."""
    req = urllib.request.Request(URL + "/api/pull", json.dumps({"model": model}).encode(), {"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=600) as r:
            done = False
            for line in r:
                info = json.loads(line)
                if info.get("error"):
                    raise NoWriter(info["error"])
                # the big file is the model itself; the others are tiny
                if info.get("total", 0) > 5e8:
                    progress(info.get("completed", 0) / info["total"] * 100)
                done = info.get("status") == "success"
        if not done:
            raise NoWriter("the download stopped early. Run this again and it carries on from where it was.")
    except urllib.error.HTTPError as e:
        raise NoWriter(_reason(e))
    except (OSError, ValueError) as e:
        raise NoWriter(f"the download stopped ({e}). Run this again and it carries on from where it was.")


class Eyes:
    """The vision model. Call it with a question and a picture."""

    def __init__(self, model, progress=lambda pct: None, say=print):
        self.model, self.silent, self.trouble = model, 0, None
        names = _installed()
        if model not in names and model + ":latest" not in names:
            say(f"      Downloading {model} into Ollama, about 3.3 GB. Only this once...")
            try:
                pull(model, progress)
            except NoWriter as e:
                hint = " Update Ollama from ollama.com/download, then run this again." if "newer version" in str(e) else ""
                raise NoWriter(f"couldn't get {model}: {e}{hint}")

    def __call__(self, question, picture):
        """The answer, or "" if the model stays silent twice."""
        for heat, limit in ((0, 400), (0.6, 800)):
            reply = _chat({"model": self.model, "stream": False, "think": False, "keep_alive": "2m",
                           "options": {"temperature": heat, "num_ctx": 4096, "num_predict": limit},
                           "messages": [{"role": "user", "content": question, "images": [picture]}]})
            text = _answer(reply["message"])
            if text:
                self.silent = 0
                return text
            self.silent += 1
            self.trouble = {"stopped": reply.get("done_reason"), "tokens": reply.get("eval_count"),
                            "thinking": str(reply["message"].get("thinking") or "")[:300]}
            if self.silent >= 3:      # it is stuck, not just unsure: start it fresh
                self.close()
                self.silent = 0
        return ""

    def close(self):
        """Free the GPU for the summary model."""
        try:
            _request("/api/generate", {"model": self.model, "keep_alive": 0}, timeout=30)
        except NoWriter:
            pass


def _answer(message):
    """Ollama sometimes files Qwen's answer about a picture under "thinking" and leaves the real answer empty."""
    text = str(message.get("content") or "").strip()
    if text:
        return text
    found = [m.start() for m in re.finditer(r"SCREEN\W*:\W*(?!one plain sentence)\w", str(message.get("thinking") or ""))]
    return message["thinking"][found[-1]:].strip() if found else ""


def _installed():
    try:
        tags = _request("/api/tags", timeout=5)
    except NoWriter:
        if not _start_ollama():
            raise NoWriter("Ollama isn't running. Start it and run this again.")
        tags = _request("/api/tags", timeout=5)
    return [m["name"] for m in tags.get("models", [])]


def _chat(body):
    try:
        reply = _request("/api/chat", body)
    except NoWriter as e:
        if "think" not in str(e).lower():
            raise
        reply = _request("/api/chat", {k: v for k, v in body.items() if k != "think"})
    if not isinstance(reply.get("message"), dict):
        raise NoWriter("Ollama sent back something unreadable.")
    return reply


def _start_ollama():
    app = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama app.exe"
    if sys.platform != "win32" or not app.exists():
        return False
    subprocess.Popen([str(app)], close_fds=True)
    for _ in range(20):
        time.sleep(1)
        try:
            _request("/api/tags", timeout=3)
            return True
        except NoWriter:
            pass
    return False


def writers(model="auto"):
    """The models to try for writing, best first. A second one steps in if the first gives nothing usable."""
    names = [n for n in _installed() if not re.search(r"embed|coder|codellama", n, re.I)]
    if model != "auto":
        if model not in names and model + ":latest" not in names:
            raise NoWriter(f"Ollama doesn't have {model}. It has: {', '.join(names) or 'nothing'}.")
        return [Writer(model)]
    if not names:
        raise NoWriter("Ollama has no models installed.")
    rank = lambda n: next((i for i, p in enumerate(PREFER) if n.lower().startswith(p)), len(PREFER))
    return [Writer(n) for n in sorted(names, key=rank)[:2]]


class Writer:
    def __init__(self, model):
        self.model = model

    def ask(self, system, text, schema, limit):
        reply = _chat({"model": self.model, "stream": False, "think": False, "format": schema,
                       "options": {"temperature": 0, "num_ctx": CONTEXT, "num_predict": limit},
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]})
        # some models wrap the JSON in other text
        found = re.search(r"\{.*\}", str(reply["message"].get("content", "")), re.S)
        try:
            return json.loads(found[0]) if found else None
        except ValueError:
            return None


# ---------- summary ----------

SUMMARISE = """You summarise the transcript of a video for the person who made it.
Each paragraph starts with its time in brackets, like [1:40].
- summary: 2 to 4 plain sentences: what the video is about, what the speaker will do or did, and what they want viewers to get from it.
  Lines like (on screen 5:38: ...) describe the picture, not speech. Use them to understand what is happening, but don't list what is on screen.
- points: the 3 to 6 most important things said, in order. Every point must say something the others don't. Skip greetings, jokes and small talk.
  "time" must be copied from the bracket of the paragraph it comes from.
Be specific: write what was said, not that it was said. Never praise the video or guess at its effect.
Only use what is in the transcript. Call the speaker "the creator".
Reply with JSON only: {"summary": "...", "points": [{"time": "1:40", "point": "..."}]}"""
MERGE = """These are summaries of consecutive parts of one video. Write one summary of the whole video:
2 to 5 plain sentences, no hype, only what is in the parts. Reply with JSON: {"summary": "..."}"""
SUMMARY = {"type": "object", "required": ["summary", "points"], "properties": {
    "summary": {"type": "string"},
    "points": {"type": "array", "items": {"type": "object", "required": ["time", "point"], "properties": {
        "time": {"type": "string"}, "point": {"type": "string"}}}}}}
ONLY_SUMMARY = {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}


def _key_words(text):
    return {w for w in re.findall(r"[a-z]{4,}", text.lower())} - {"creator", "video", "will", "they", "that", "with", "their",
                                                                   "them", "about", "from", "wants", "want", "make"}


def without_echoes(points):
    """Drop points that mostly repeat an earlier one."""
    kept = []
    for when, point in points:
        mine = _key_words(point)
        if mine and any(len(mine & _key_words(p)) >= 0.6 * len(mine) for _, p in kept):
            continue
        kept.append((when, point))
    return kept


def _clean(text):
    """Llama likes to copy the [1:40] times into its sentences."""
    return re.sub(r"\s+", " ", re.sub(r"[\[(]\d+:\d\d(?::\d\d)?[\])]", "", str(text))).strip()


def with_screen(transcript, notes):
    """The transcript with what was on the screen written under each paragraph (at most two notes each)."""
    paras = transcript.strip().split("\n\n")
    starts = [_seconds(p[1:p.index("]")]) for p in paras]
    under = [[] for _ in paras]
    for note in notes:
        n = max((i for i, t in enumerate(starts) if t <= note["at"]), default=0)
        under[n].append(f"(on screen {subtitles.clock(note['at'])}: {note['screen'].rstrip('.')})")
    out = []
    for para, seen in zip(paras, under):
        if len(seen) > 2:
            seen = [seen[0], seen[len(seen) // 2]]
        out.append("\n".join([para] + seen))
    return "\n\n".join(out)


def _parts(transcript):
    """Cut the transcript into pieces the model can read in one go."""
    parts, size = [[]], 0
    for para in transcript.strip().split("\n\n"):
        count = len(para.split())
        if parts[-1] and size + count > SUMMARY_WORDS:
            parts.append([])
            size = 0
        parts[-1].append(para)
        size += count
    return parts


def _seconds(text):
    m = re.fullmatch(r"(?:(\d+):)?(\d+):(\d\d)", text)
    return int(m[1] or 0) * 3600 + int(m[2]) * 60 + int(m[3]) if m else None


def _snap(when, times):
    """The paragraph a time falls in. Llama often gives a time from the middle of one."""
    t = _seconds(when)
    early = [x for x in times if t is not None and _seconds(x) <= t]
    if not early or when not in times and t > _seconds(times[-1]) + 60:
        return ""
    return early[-1]


def summarise(writer, transcript, progress=lambda pct: None, about=""):
    """Returns (summary, [(time, point)])."""
    parts = _parts(transcript)
    texts, points = [], []
    system = SUMMARISE + (f"\n\nBackground, only to help you understand. Don't put it in the summary:\n{about}" if about else "")
    for n, part in enumerate(parts):
        reply = writer.ask(system, "\n\n".join(part), SUMMARY, 1200)
        progress((n + 1) / len(parts) * 100)
        if not reply or not str(reply.get("summary", "")).strip():
            continue
        texts.append(_clean(reply["summary"]))
        said = {p[1:p.index("]")]: len(p.split()) - 1 for p in part}
        for item in reply.get("points") or []:
            if isinstance(item, dict) and str(item.get("point", "")).strip():
                when = _snap(str(item.get("time", "")).strip(" []"), list(said))
                point = _clean(item["point"])
                # a point longer than everything said at that time has to be padding
                if not when or len(point.split()) <= said[when]:
                    points.append((when, point))
    if not texts:
        raise NoWriter(f"{writer.model} didn't give a usable summary.")
    if len(texts) > 1:
        reply = writer.ask(MERGE, "\n\n".join(texts), ONLY_SUMMARY, 600)
        texts = [_clean(reply["summary"])] if reply and reply.get("summary") else texts
    return "\n\n".join(texts), without_echoes(points)


# ---------- chapters ----------

CHAPTERS = """You split a video into chapters for its YouTube description.
Each paragraph of the transcript starts with its time in brackets, like [1:40]. Lines like (on screen 5:38: ...) describe the picture.
Give {low} to {high} chapters for this part of the video, in order, spread over all of it. A new chapter starts where the creator begins doing something different.
- time: copied from the bracket of the paragraph where the chapter starts.
- title: 2 to 6 words naming what happens there.
Reply with JSON only: {{"chapters": [{{"time": "1:40", "title": "..."}}]}}"""
DESCRIBE = """You write the notes for one part of a video, for the person who made it.
The text is everything said in this part. Lines like (on screen 5:38: ...) describe the picture.
- title: 2 to 6 words for the YouTube chapter list, so a viewer knows whether to jump here. Name the actual place, person, item or event. If the screen shows a big title for this part, use it. No swearing, quotes, times or name of the game, and no words like introduction, overview, gameplay or exploring.
- what: one sentence of 10 to 30 words on what the creator does, finds or thinks in this part. Start with a verb in the present tense that fits exactly what happens. Be specific. Only use what is in the text.{about}{taken}
Reply with JSON only: {{"title": "...", "what": "..."}}"""
NOTES = {"type": "object", "properties": {"title": {"type": "string"}, "what": {"type": "string"}}, "required": ["title", "what"]}
WHOLE = """These notes describe the chapters of one video, in order. Summarise the whole video for the person who made it.
Write 3 to 5 plain sentences: what the video is, what happens from start to end with the turning points, and what the creator thinks of it.
Call them "the creator". No hype, no list of chapters, and only what is in the notes.{about}
Reply with JSON only: {{"summary": "..."}}"""
VAGUE = {"introduction", "intro", "overview", "gameplay", "conclusion", "outro", "exploring", "exploration", "discussion", "commentary"}
CHAPTER_LIST = {"type": "object", "required": ["chapters"], "properties": {
    "chapters": {"type": "array", "items": {"type": "object", "required": ["time", "title"], "properties": {
        "time": {"type": "string"}, "title": {"type": "string"}}}}}}


def chapters(writer, transcript, seconds, progress=lambda pct: None, about="", games=()):
    """[(second, title, what happens)] that YouTube accepts, or [] if the video is too short for chapters."""
    if seconds < 90:
        return []
    parts = _parts(transcript)
    first = [_seconds(p[0][1:p[0].index("]")]) for p in parts] + [seconds]
    found = []
    for n, part in enumerate(parts):
        minutes = (first[n + 1] - first[n]) / 60
        low = max(3 if len(parts) == 1 else 1, round(minutes / 5))
        system = CHAPTERS.format(low=low, high=max(low + 2, round(minutes / 2.5)))
        if about:
            system += f"\n\nBackground, only to help you understand:\n{about}"
        reply = writer.ask(system, "\n\n".join(part), CHAPTER_LIST, 800)
        progress((n + 1) / len(parts) * 20)
        times = [p[1:p.index("]")] for p in part]
        for item in (reply or {}).get("chapters") or []:
            if isinstance(item, dict):
                when = _snap(str(item.get("time", "")).strip(" []"), times)
                title = _title(item.get("title", ""), games)
                if when and title:
                    found.append((_seconds(when), title, ""))
    return youtube_rules(describe(writer, transcript, youtube_rules(found, seconds), progress, about, games), seconds)


def _title(text, games=()):
    text = re.sub(r"^\d+[.):]\s*", "", _clean(text)).strip(" .\"'“”")
    text = re.sub(r"^(Chapter|Part) \d+\s*[:–-]\s*", "", text, flags=re.I)
    for game in games:      # the viewer knows which game it is
        name = r"\s+".join(map(re.escape, game.split()))
        shorter = re.sub(rf"^{name}\s*[:–-]\s*|\s+(in|of|on|for)\s+{name}$", "", text, flags=re.I)
        shorter = " ".join(re.sub(rf"\b{name}\b", " ", shorter, flags=re.I).split())
        text = shorter if len(shorter.split()) >= 2 else text
    return text[:1].upper() + text[1:70]


def _good_title(title, earlier):
    words = set(re.findall(r"[a-z]+", title.lower()))
    alike = any(difflib.SequenceMatcher(None, title.lower(), t.lower()).ratio() > 0.7 for t in earlier)
    return bool(words) and not words & VAGUE and len(title.split()) <= 8 and not alike


def describe(writer, transcript, found, progress=lambda pct: None, about="", games=()):
    """Small models get lost in a long video, so each chapter is named and described from its own text only."""
    paras = transcript.strip().split("\n\n")
    starts = [_seconds(p[1:p.index("]")]) for p in paras]
    about = f"\nBackground, only to help you understand:\n{about}" if about else ""
    out = []
    for n, (at, first_try, _) in enumerate(found):
        end = found[n + 1][0] if n + 1 < len(found) else float("inf")
        text = "\n\n".join(p[p.index("]") + 2:] for p, t in zip(paras, starts) if at <= t < end or n == 0 and t < end)
        text = " ".join(text.split(" ")[:1800])
        earlier, refused, what = [t for _, t, _ in out], [], ""
        for _ in range(2):
            taken = "".join(f"\n- {t}" for t in earlier + refused)
            reply = writer.ask(DESCRIBE.format(about=about, taken=f"\nThese titles are taken, so choose something clearly different:{taken}" if taken else ""),
                               text, NOTES, 200) or {}
            title, what = _title(reply.get("title", ""), games), what or _clean(reply.get("what", ""))
            if _good_title(title, earlier):
                break
            refused += [title] if title else []
        else:
            title = first_try if _good_title(first_try, earlier) else ""
        if title or not out:        # a part nobody can name separately belongs to the one before it
            out.append((at, title or "Intro", what[:1].upper() + what[1:]))
        progress(20 + (n + 1) / len(found) * 80)
    return out


def whole(writer, found, about=""):
    """The summary of the whole video, written from the chapter notes."""
    notes = "\n".join(f"- {title}: {what}" for _, title, what in found if what)
    system = WHOLE.format(about=f"\nBackground, only to help you understand:\n{about}" if about else "")
    reply = writer.ask(system, notes, ONLY_SUMMARY, 500) if notes else None
    text = _clean((reply or {}).get("summary", ""))
    if not text:
        raise NoWriter(f"{writer.model} didn't give a usable summary.")
    return text


def youtube_rules(found, seconds):
    """YouTube wants the first chapter at 0:00, at least three of them, in order, each 10 seconds or longer."""
    space = max(15, seconds / 30)
    kept = []
    for at, title, what in sorted(found, key=lambda c: c[0]):
        if any(title.lower() == t.lower() for _, t, _ in kept) or seconds - at < 10:
            continue
        if kept and at - kept[-1][0] < space:
            continue
        kept.append((at, title, what))
    if kept and kept[0][0] <= space:
        kept[0] = (0, *kept[0][1:])
    elif kept:
        kept.insert(0, (0, "Intro", ""))
    return kept if len(kept) >= 3 else []


def chapter_lines(found):
    return "\n".join(f"{subtitles.clock(at)} {title}" for at, title, _ in found)


def write_up(writer, transcript, seconds, progress=lambda pct: None, about="", games=()):
    """(summary, [(time, point)], chapters) for a video of any length."""
    found = chapters(writer, transcript, seconds, progress, about, games)
    if any(what for _, _, what in found):
        points = [(subtitles.clock(at), f"{title}. {what}" if what else title) for at, title, what in found]
        return whole(writer, found, about), points, found
    summary, points = summarise(writer, transcript, progress, about)
    return summary, points, found


def summary_page(title, seconds, summary, points, model, found=(), names=()):
    lines = [f"# {title}", "", f"Length: {subtitles.clock(seconds)}", ""]
    if summary:
        lines += ["## Summary", "", summary, ""]
    if points:
        lines += ["## What happens", ""]
        lines += [f"- {'**' + t + '** ' if t else ''}{p}" for t, p in points] + [""]
    if found:
        lines += ["## Chapters", "", "Paste these into the YouTube description:", "", "```", chapter_lines(found), "```", ""]
    if names:
        lines += ["## Maybe misheard", "", "These sounded like a name that was on the screen. If one is right, paste its line into your glossary:", ""]
        lines += [f"- {subtitles.clock(at)}: `{heard} => {name}`" for at, heard, name in names] + [""]
    lines += ["---", f"Written by {model} on this laptop. Check it before you post it."]
    return "\n".join(lines) + "\n"
