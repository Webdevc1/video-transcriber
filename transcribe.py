"""Video Transcriber V3: video in; subtitles (.srt), transcript (.txt), chapters and summary (.md) out. Runs on this laptop."""
import argparse
import functools
import gc
import json
import logging
import os
import re
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
# keep every downloaded model inside this project folder
os.environ.setdefault("HF_HOME", str(HERE / "models" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(HERE / "models" / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")
warnings.filterwarnings("ignore")

import numpy as np

import ears
import punctuate
import subtitles
import timing
import voices
import watcher
import writer

RATE = 16000
MEDIA = "*.mp4 *.mkv *.mov *.avi *.webm *.flv *.ts *.m4v *.mp3 *.wav *.m4a *.flac *.ogg"
DEFAULTS = {"model": "large-v3", "language": "en", "batch_size": 8, "compute_type": "int8_float16", "audio_track": "auto",
            "summary_model": "auto", "subtitle_stumbles": "remove",
            "second_listener": True, "tell_voices_apart": True, "voices_in_subtitles": False,
            "look_at_screen": True, "vision_model": "qwen3.5:4b", "most_frames": 60}


class Problem(Exception):
    """Something the user can fix; shown without a traceback."""


EVENTS = False       # the app window asks for one JSON object per line instead of text


def event(**what):
    print(json.dumps(what, ensure_ascii=False), flush=True)


def say(msg):
    event(say=msg.strip()) if EVENTS else print(msg, flush=True)


def keep_error(video):
    text = traceback.format_exc()
    (HERE / "last_error.txt").write_text(f"{video}\n{text}", encoding="utf-8")
    return text


class WholeText:
    """Stands in for WhisperX's sentence splitter. subtitles.py does the splitting, so this saves a download."""

    def span_tokenize(self, text):
        return [(0, len(text))]


def load_config():
    path = HERE / "config.json"
    cfg = dict(DEFAULTS)
    if path.exists():
        try:
            cfg.update(json.loads(path.read_text(encoding="utf-8-sig")))
        except ValueError as e:
            raise Problem(f"config.json has a typo in it: {e}")
    return cfg


def read_words(path):
    """(names to know, [(heard, meant)]) from a glossary file."""
    if not path.exists():
        return [], []
    lines = (l.strip() for l in path.read_text(encoding="utf-8-sig").splitlines())
    lines = [l for l in lines if l and not l.startswith("#")]
    fixes = [tuple(x.strip() for x in l.split("=>", 1)) for l in lines if "=>" in l]
    return [l for l in lines if "=>" not in l], [f for f in fixes if all(f)]


def squash(text):
    return re.sub(r"[\W_]+", "", text).lower()


def load_glossary(video):
    """(names, game names, fixes, games). glossaries/EVE_ONLINE.txt is added when the video's folder or name contains "EVE_ONLINE"."""
    names, fixes = read_words(HERE / "glossary.txt")
    game_names, games = [], []
    where = [squash(part) for part in Path(video).parts]
    for path in sorted((HERE / "glossaries").glob("*.txt")):
        if squash(path.stem) and any(squash(path.stem) in part for part in where):
            more, more_fixes = read_words(path)
            game_names += more
            fixes = fixes + more_fixes
            games.append(path.stem.replace("_", " "))
    return names, game_names, fixes, games


def listening_prompt(names, game_names):
    """Whisper copies the style of its prompt: given a bare word list it stops writing punctuation and hears worse,
    so the words are wrapped in talk that looks like the transcript we want."""
    middle = ""
    if game_names:
        middle += f" Today we've got {', '.join(game_names)}."
    if names:
        middle += f" We also talk about {', '.join(names)}."
    return f"Okay guys, so this is Alcom, and we're back.{middle} What is that? Right, let's go!"


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def audio_tracks(video):
    out = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(video)], capture_output=True, stdin=subprocess.DEVNULL)
    return len(re.findall(r"Stream #.*Audio:", out.stderr.decode("utf-8", "replace")))


def decode(video, track):
    run = subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-i", str(video), "-map", f"0:a:{track - 1}",
         "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
        capture_output=True, stdin=subprocess.DEVNULL)
    if not run.stdout:
        raise Problem("FFmpeg couldn't read the audio: " + run.stderr.decode("utf-8", "replace").strip()[-400:])
    return np.frombuffer(run.stdout, np.int16).astype(np.float32) / 32768.0


def is_silent(audio):
    return np.abs(audio).max() < 0.003


def judge_track(audio):
    """(seconds of speech, how many dB louder the speech is than everything around it)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    # a quiet mic is still a mic: bring every track to the same level first
    audio = audio / np.abs(audio).max() * 0.9
    talking = np.zeros(len(audio), dtype=bool)
    for part in get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500, speech_pad_ms=100)):
        talking[part["start"]:part["end"]] = True
    if not talking.any():
        return 0.0, 0.0
    power = audio * audio
    voice = float(power[talking].mean())
    rest = float(power[~talking].mean()) if not talking.all() else voice
    return float(talking.sum()) / RATE, min(10 * np.log10(voice / max(rest, 1e-9)), 60.0)


@functools.lru_cache
def pick_track(video, count):
    """The mic is the track with plenty of speech and the least noise around it."""
    say(f"      This file has {count} audio tracks. Looking for your voice...")
    scores = {}
    for track in range(1, count + 1):
        audio = decode(video, track)
        if is_silent(audio):
            say(f"      Track {track}: silent")
            continue
        seconds, contrast = judge_track(audio)
        say(f"      Track {track}: {subtitles.clock(seconds)} of speech, {contrast:.0f} dB above the background")
        if seconds > 0:
            scores[track] = (seconds, contrast)
    if not scores:
        raise Problem("None of the audio tracks has any speech in it. Was the mic on when this was recorded?")
    most = max(seconds for seconds, _ in scores.values())
    good = [t for t in scores if scores[t][0] >= most / 2]
    best = max(good, key=lambda t: (round(scores[t][1]), -t))
    say(f"      Using track {best}. If that's the wrong one, set audio_track in config.json.")
    return best


def read_audio(video, track):
    count = audio_tracks(video)
    if count == 0:
        raise Problem("This file has no audio in it, or it isn't a video FFmpeg can read.")
    if track == "auto":
        track = pick_track(video, count) if count > 1 else 1
    try:
        track = int(track)
    except ValueError:
        raise Problem('audio_track in config.json must be "auto" or a track number.')
    if not 1 <= track <= count:
        raise Problem(f"Audio track {track} doesn't exist. This file has {count}.")
    audio = decode(video, track)
    if is_silent(audio):
        raise Problem(f"Audio track {track} is silent. "
                      + ('Set audio_track to "auto" in config.json.' if count > 1 else "Was the mic on?"))
    return audio


def progress(label):
    last = [-1]

    def show(pct):
        pct = min(int(pct), 100)
        if pct != last[0]:
            last[0] = pct
            if EVENTS:
                return event(progress=pct, doing=label)
            print(f"\r      {label}: {pct}%", end="\n" if pct == 100 else "", flush=True)
    return show


def free_gpu(torch):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def speech_model(name):
    """Folder holding the speech model, downloading it once.

    It goes in a plain folder: Hugging Face's shared cache uses symlinks, which crash on Windows without admin rights.
    """
    if Path(name).is_dir():
        return name
    folder = HERE / "models" / re.sub(r"[^\w.-]+", "_", name)
    ready = folder / "ready.txt"
    if not ready.exists():
        from faster_whisper.utils import download_model
        say(f"      Downloading {name}, about 3 GB for the large one. Only this once...")
        download_model(name, output_dir=str(folder))
        ready.write_text("complete\n", encoding="utf-8")
    return str(folder)


def recognise(audio, cfg, prompt):
    import torch
    lib = Path(torch.__file__).parent / "lib"  # the speech engine borrows PyTorch's CUDA files
    os.environ["PATH"] = str(lib) + os.pathsep + os.environ["PATH"]
    import whisperx
    import whisperx.alignment
    whisperx.alignment.nltk_load = lambda _: WholeText()
    for name in ("whisperx", "pyannote", "lightning", "lightning.pytorch", "pytorch_lightning"):
        logging.getLogger(name).setLevel(logging.ERROR)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        say(f"      Running on {torch.cuda.get_device_name(0)}")
    else:
        say("      WARNING: can't see the NVIDIA GPU, using the processor. This will be very slow.")
    options = {"initial_prompt": prompt} if (cfg["language"] or "en") == "en" else {}

    say(f"[2/8] Listening with {cfg['model']}...")
    model_folder = speech_model(cfg["model"])
    language = cfg["language"] or None
    model = whisperx.load_model(
        model_folder, device, compute_type=cfg["compute_type"] if device == "cuda" else "int8",
        language=language, asr_options=options, threads=os.cpu_count() or 4)
    batch = int(cfg["batch_size"])
    while True:
        try:
            result = model.transcribe(audio, batch_size=batch, progress_callback=progress("listening"))
            break
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or batch == 1:
                raise
            batch //= 2
            say(f"\n      GPU memory is full, retrying with batch size {batch}...")
            free_gpu(torch)
    del model
    free_gpu(torch)
    if not result["segments"]:
        raise Problem("No speech found in this audio track.")

    say("[3/8] Timing every word...")
    aligner, meta = whisperx.load_align_model(result["language"], device)
    aligned = whisperx.align(result["segments"], aligner, meta, audio, device,
                             progress_callback=progress("timing"))
    del aligner
    free_gpu(torch)
    return result["language"], aligned["segments"]


def listen(video, cfg, saved, prompt):
    """Timed words for a video, from last time if nothing that matters has changed."""
    key = [video.stat().st_size, cfg["model"], cfg["language"], str(cfg["audio_track"]), prompt, "timing 3"]
    if saved.exists():
        try:
            old = json.loads(saved.read_text(encoding="utf-8"))
            if old.get("key") == key:
                say("[1-3/8] Already listened to this one, using the saved words.")
                return old.get("whisper") or old["words"], old["seconds"]
        except (ValueError, KeyError):
            pass
    if len(prompt) > 680:
        say("      Your word lists are longer than Whisper can read, so the first words will be ignored. Trim them a little.")
    say("[1/8] Pulling out the audio...")
    audio = read_audio(video, cfg["audio_track"])
    seconds = round(len(audio) / RATE, 2)
    say(f"      {subtitles.clock(seconds)} of audio")
    language, segments = recognise(audio, cfg, prompt)
    words = timing.settle(subtitles.flatten_words(segments), audio, RATE)
    if not words:
        raise Problem("No speech found in this audio track.")
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps({"video": str(video), "language": language, "seconds": seconds,
                                 "model": cfg["model"], "key": key, "words": words}, ensure_ascii=False),
                     encoding="utf-8")
    return words, seconds


def double_check(video, cfg, words, folder):
    """Compares Whisper's words with a second listener's: skipped sentences come back, badly timed words are moved."""
    if not cfg["second_listener"] or (cfg["language"] or "en") != "en":
        return words
    say("[4/8] Checking the words with a second listener...")
    saved = folder / "second.json"
    key = [video.stat().st_size, str(cfg["audio_track"]), ears.VERSION]
    heard = None
    try:
        if saved.exists():
            try:
                old = json.loads(saved.read_text(encoding="utf-8"))
                heard = old["heard"] if old.get("key") == key else None
            except (ValueError, KeyError):
                pass
        if heard is None:
            if not ears.ready():
                say("      Downloading it, about 480 MB. Only this once...")
            model = ears.Parakeet(progress("download"))
            heard = ears.listen(read_audio(video, cfg["audio_track"]), model, progress("checking"))
            del model
            saved.write_text(json.dumps({"key": key, "heard": heard}, ensure_ascii=False), encoding="utf-8")
        better, moved, added = ears.compare(words, heard)
    except ears.NoEars as e:
        say(f"\n      SKIPPED the second listener: {e}")
        return words
    except Exception as e:      # a bonus, like the voices: a crash here must never cost him the subtitles
        keep_error(video)
        say(f"\n      SKIPPED the second listener: it crashed ({type(e).__name__}). Tell Claude; the details are in last_error.txt")
        return words
    say(f"      {added} skipped word{'' if added == 1 else 's'} put back, {moved} moved to the right moment")
    file = folder / "words.json"
    old = json.loads(file.read_text(encoding="utf-8"))
    file.write_text(json.dumps({**old, "words": better, "whisper": words}, ensure_ascii=False), encoding="utf-8")
    return better


def about(games):
    """What the summary writer should know before reading: about.txt, plus the game."""
    path = HERE / "about.txt"
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.exists() else []
    text = " ".join(l.strip() for l in lines if l.strip() and not l.startswith("#"))
    return (text + (f" This video is about {' and '.join(games)}." if games else "")).strip()


def look(video, cfg, seconds, games, saved):
    """What was on the screen, from last time if possible. Never stops the rest: no notes just means a plainer summary."""
    if not cfg["look_at_screen"]:
        return []
    key = [video.stat().st_size, cfg["vision_model"], cfg["most_frames"], games, watcher.VERSION]
    have = []
    if saved.exists():
        try:
            old = json.loads(saved.read_text(encoding="utf-8"))
            if old.get("key") == key:
                have = old["notes"]
                if old.get("complete"):
                    say("[7/8] Already looked at this one, using the saved notes.")
                    return have
        except (ValueError, KeyError):
            pass
    say(f"[7/8] Looking at the screen with {cfg['vision_model']}..."
        + (f" (keeping the {len(have)} frames it already described)" if have else ""))
    eyes, began = None, time.time()
    try:
        eyes = writer.Eyes(cfg["vision_model"], progress("download"), say)
        context = f"It shows {' and '.join(games)}." if games else ""
        notes, missed = watcher.look(eyes, ffmpeg_exe(), video, seconds, context, int(cfg["most_frames"]), progress("looking"), have)
        if missed and not notes:
            raise writer.NoWriter(f"{cfg['vision_model']} gave no usable answers.")
    except writer.NoWriter as e:
        say(f"\n      SKIPPED looking at the screen: {e}")
        return have
    finally:
        if eyes:
            eyes.close()
    say(f"      {len(notes)} frames described" + (f", no answer for {len(missed)}" if missed else ""))
    # a second run may fill the gaps, but don't keep trying forever
    saved.write_text(json.dumps({"key": key, "complete": not missed or bool(have), "took": round(time.time() - began),
                                 "missed": missed, "trouble": eyes.trouble, "notes": notes}, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    return notes


def label_voices(video, cfg, words, saved):
    """Learns his voice from recordings with a separate mic track, and marks everyone else in videos with one mixed track."""
    if not cfg["tell_voices_apart"]:
        return words
    say("[5/8] Listening to who is speaking...")
    try:
        if audio_tracks(video) > 1:
            if video.name in voices.learned_from():
                say("      Only your mic is on this track, and it already knows this recording.")
            else:
                track = pick_track(video, audio_tracks(video)) if cfg["audio_track"] == "auto" else cfg["audio_track"]
                audio = read_audio(video, track)
                if judge_track(audio)[1] < 10:
                    raise voices.NoVoices("your mic isn't on a track of its own in this recording, so it can't learn from it.")
                seconds = voices.learn(words, audio, voices.VoiceModel(), video.name, progress("learning your voice"))
                say(f"      Learned your voice from {subtitles.clock(seconds)} of it." if seconds else "      Too little clear speech to learn your voice from.")
            return words
        known = sorted(voices.learned_from())
        key = [video.stat().st_size, round(sum(w["start"] for w in words), 1), len(words), known, voices.VERSION]
        if known and saved.exists():
            try:
                old = json.loads(saved.read_text(encoding="utf-8"))
                if old.get("key") == key:
                    others = set(old["others"])
                    return [{**w, "who": "other"} if i in others else w for i, w in enumerate(words)]
            except (ValueError, KeyError):
                pass
        if not known:
            raise voices.NoVoices("it doesn't know your voice yet. Run one raw recording first, where your mic has its own track.")
        marked, details = voices.tell_apart(words, read_audio(video, 1), voices.VoiceModel(), progress("comparing voices"))
    except (voices.NoVoices, Problem) as e:
        say(f"\n      SKIPPED voices: {e}")
        return words
    except Exception as e:      # labels are a bonus: a crash here must never cost him the subtitles
        keep_error(video)
        say(f"\n      SKIPPED voices: it crashed ({type(e).__name__}). Tell Claude; the details are in last_error.txt")
        return words
    others = [i for i, w in enumerate(marked) if w.get("who")]
    spoken = sum(marked[i]["end"] - marked[i]["start"] for i in others)
    say(f"      {subtitles.clock(spoken)} of other voices found" if others else "      Only your voice in this one")
    saved.write_text(json.dumps({"key": key, "others": others, "turns": details}, ensure_ascii=False), encoding="utf-8")
    return marked


def everyday_words(cfg):
    """Whisper's own vocabulary holds common words whole and cuts rare names into pieces, so it doubles as a word list."""
    path = HERE / "models" / re.sub(r"[^\w.-]+", "_", cfg["model"]) / "vocabulary.json"
    try:
        whole = {t[1:].lower() for t in json.loads(path.read_text(encoding="utf-8")) if t[:1] in ("Ġ", " ")}
    except (OSError, ValueError):
        return lambda word: False
    return lambda word: re.sub(r"\W+", "", word).lower() in whole


def process(video, cfg, open_folder=True):
    video = Path(video).resolve()
    if not video.is_file():
        raise Problem(f"Can't find {video}")
    began = time.time()
    say(f"\n=== {video.name} ===")
    out = HERE / "output" / video.stem.strip(" .")
    names, game_names, fixes, games = load_glossary(video)
    if games:
        say(f"      Using the word list for {', '.join(games)}")
    raw, seconds = listen(video, cfg, out / "words.json", listening_prompt(names, game_names))
    raw = double_check(video, cfg, raw, out)
    raw = label_voices(video, cfg, raw, out / "voices.json")
    other = "Game" if games else "Other voice"

    say("[6/8] Fixing punctuation and cutting the subtitles...")
    words, fixed = punctuate.restore(raw) if (cfg["language"] or "en") == "en" else (raw, 0)
    if fixed:
        say(f"      {fixed} run-on stretch{'es' if fixed > 1 else ''} fixed")
    words = subtitles.tidy(subtitles.correct(words, fixes), names + game_names)
    clean = subtitles.tidy(subtitles.without_stumbles(words))
    shown = clean if cfg["subtitle_stumbles"] == "remove" else words
    (out / f"{video.stem}.srt").write_text(subtitles.to_srt(subtitles.make_cues(shown, other if cfg["voices_in_subtitles"] else "")), encoding="utf-8")
    (out / f"{video.stem}.txt").write_text(subtitles.to_transcript(words, other), encoding="utf-8")

    notes = watcher.agree_on_names(look(video, cfg, seconds, games, out / "screen.json"), names + game_names)
    guesses = watcher.misheard(words, notes, names + game_names, everyday_words(cfg))
    story = writer.with_screen(subtitles.to_transcript(clean, other), notes)
    background = about(games)
    if any(w.get("who") for w in words):
        background += f' Text after "{other}:" is said by someone else, not by the creator. Never say the creator said or did that.'
    try:
        pens = writer.writers(cfg["summary_model"])
        for n, pen in enumerate(pens):
            say(f"[8/8] Writing the chapters and summary with {pen.model}...")
            try:
                summary, points, found = writer.write_up(pen, story, seconds, progress("writing"), background, games)
                break
            except writer.NoWriter as e:
                if n + 1 == len(pens):
                    raise
                say(f"\n      {e} Trying another model.")
        if found:
            (out / f"{video.stem} chapters.txt").write_text(writer.chapter_lines(found) + "\n", encoding="utf-8")
        (out / f"{video.stem} summary.md").write_text(
            writer.summary_page(video.stem, seconds, summary, points, pen.model, found, guesses), encoding="utf-8")
    except writer.NoWriter as e:
        say(f"\n      SKIPPED the summary: {e}\n      The subtitles and transcript are still there.")
    say(f"Done in {subtitles.clock(time.time() - began)}. Files: {out}")
    if open_folder and sys.platform == "win32":
        os.startfile(out)


def pick_files():
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    files = filedialog.askopenfilenames(title="Pick videos to transcribe",
                                        filetypes=[("Video and audio", MEDIA), ("All files", "*.*")])
    root.destroy()
    return files


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("videos", nargs="*")
    ap.add_argument("--track", type=int, help="which audio track to use, starting at 1")
    ap.add_argument("--events", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--no-open", action="store_true", help="don't open the output folder at the end")
    args = ap.parse_args()
    global EVENTS
    EVENTS = args.events
    failed = 0
    try:
        cfg = load_config()
        if args.track:
            cfg["audio_track"] = args.track
        videos = args.videos or pick_files()
    except Problem as e:
        say(f"\nPROBLEM: {e}")
        return 1
    if not videos:
        say("No video picked.")
        return 0
    # recordings with a separate mic track first: they teach it his voice
    for video in sorted(videos, key=lambda v: Path(v).is_file() and audio_tracks(v) < 2):
        wrong = None
        if EVENTS:
            event(video=str(Path(video).resolve()))
        try:
            process(video, cfg, not (args.no_open or EVENTS))
        except Problem as e:
            failed += 1
            wrong = str(e)
            say(f"\nPROBLEM: {e}")
        except Exception as e:
            failed += 1
            wrong = f"It crashed: {type(e).__name__}. Tell Claude; the details are in last_error.txt"
            say(f"\n{keep_error(video)}\nPROBLEM: that crashed. Tell Claude; the details are in last_error.txt")
        if EVENTS:
            event(finished=str(Path(video).resolve()), problem=wrong)
    if sys.platform == "win32" and not EVENTS:
        import winsound
        winsound.MessageBeep(winsound.MB_ICONHAND if failed else winsound.MB_ICONASTERISK)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
