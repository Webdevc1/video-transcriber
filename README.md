# Video Transcriber

Drop in a video, get subtitles, a transcript, YouTube chapters and a summary. Everything runs on the laptop; no video is uploaded.

## Use it
1. Open **Video Transcriber** from the Quick Launcher (or double-click `app.bat`) and drop videos anywhere in the window. Dragging them onto `run.bat` still works too, without the window.
2. The first run sets itself up: several GB for PyTorch and WhisperX, then about 3 GB for the speech model and 3.3 GB for the model that looks at the screen. Only once.
3. Read the results in the window, or press **Show files**. They are in `output/<video name>/`:
   - `.srt`: subtitles, for YouTube or your editor
   - `.txt`: transcript with timestamps
   - `chapters.txt`: paste it into the YouTube description
   - `summary.md`: summary, what happens in each chapter, chapters to paste, and names it may have misheard
   - `words.json`: timing of every word, and `second.json`: what the second listener heard, and `screen.json`: what was on the screen. Running the same video again reuses them

## Your voice and everyone else's
Run any raw OBS recording where your mic has its own track, and it learns your voice. After that, finished videos get the game's voices marked as `Game:` in the transcript, and the summary stops mixing you up with them. If you drop several videos at once, raw recordings go first. Your voice stays in `voice.npz` on this PC; delete that file to make it forget.

## The window
- The strip on top shows who talks when: you above the line, the game below it. Click it, or a chapter, and the transcript jumps there
- **Copy chapters** is ready to paste into the YouTube description
- **Did it mishear these?** (under the chapters) adds a correction to your word list with one click. Press **Run again** after
- Settings, bottom left, change `config.json` for you

## The second listener
Whisper sometimes skips a whole sentence, or puts words many seconds too early around a silence. So a second model, NVIDIA's Parakeet, listens to the same audio on the processor. Where they disagree, skipped sentences come back and misplaced words move to the right moment. Whisper still decides the spelling, because it knows your word lists. The first run downloads about 480 MB. It only works for English.

## Tweak it
- `glossary.txt`: names and words it should spell right. Add one per line. `heard => meant` lines fix things it always mishears
- `glossaries/`: extra words per game. `EVE_ONLINE.txt` is used for any video in a folder (or with a name) containing EVE_ONLINE. Make one per game
- `about.txt`: what the summary writer should know about you
- `config.json`:
  - `audio_track`: `"auto"` finds the track with your voice. Put a number here if it picks wrong
  - `model`: `large-v3` is the accurate one, `large-v3-turbo` is faster
  - `batch_size`: lower it if the GPU runs out of memory (it also retries by itself)
  - `summary_model`: `"auto"` uses Qwen3.5, and llama3.1 if Qwen gives nothing usable
  - `voices_in_subtitles`: `true` writes `[Game]` in the subtitles where a game voice starts talking. `tell_voices_apart`: `false` turns voices off
  - `second_listener`: `false` turns the double-check off
  - `look_at_screen`: `false` skips looking at the video. `most_frames` is how many frames it may look at (more is slower)
  - `vision_model`: the Ollama model that looks at frames. It is downloaded the first time
  - `subtitle_stumbles`: `"remove"` drops "uh" and accidental repeats from the subtitles (Whisper already leaves most of them out). `"keep"` leaves them in

## How it works
FFmpeg pulls out the audio -> WhisperX finds the speech and runs Whisper large-v3 -> wav2vec2 times each word -> `timing.py` shrinks words that got stretched over a silence -> `ears.py` compares everything with what Parakeet heard -> `voices.py` compares each sentence with your voice (ERes2Net, 26 MB) -> `subtitles.py` cuts it into subtitles (max 2 lines of 42 characters) -> `punctuate.py` puts back missing punctuation with a 7 MB model that can only label words, never change them, weighed against your real pauses -> `watcher.py` picks up to 60 frames where the screen changed and asks Qwen3.5 4B what is on them -> Qwen finds the chapters, describes each one from its own text and frames, and writes the summary from those notes. Names on the screen are also compared with what was heard, to catch mishearings.

## Checklist
- [x] V1: subtitles and transcript
- [x] V2: punctuation, glossary corrections and summary
- [x] V3: screen understanding and chapters
- [x] V4: the window and a Quick Launcher button
- [x] Speaker labels: your voice or the game's
- [x] Second listener: a second speech model catches what Whisper skips or times wrong

Tests: `python -m pytest tests`
