# Timeline: Video Transcriber

Times are IST.

| When | What changed |
|---|---|
| 23 Dec, evening | Built **V1**: video in, subtitles and transcript out, with WhisperX on the laptop's GPU. Glossary, audio track choice, drag and drop onto `run.bat`. |
| 23 Dec, ~23:55 | First real run: setup worked, but the OBS recording has 3 audio tracks and track 1 is silent. It now finds the track with the voice by itself. |
| 24 Dec, ~08:00 | Second real run: found the voice track, then crashed saving the speech model (Hugging Face's cache needs symlinks, which Windows blocks without admin). Models now go in a plain folder. |
| 24 Dec, ~08:15 | **First real transcript** (5:30 of video). Fixed what it showed: one-word subtitles now join their sentence, and capitals are tidied ("i", sentence starts, glossary names). |
| 24 Dec, ~08:30 | Built **V2**: missing punctuation and a summary, written by the Ollama model already installed. `heard => meant` fixes in the glossary (first one: "Hey minnows"). Subtitles drop "uh" and accidental repeats. Same video again skips the listening. |
| 24 Dec, ~08:45 | V2 checked on the real video. Llama's punctuation failed on two long stretches, so a small punctuation-only model does it now, helped by the real pauses. Cut-off words go from the subtitles, lonely last words are rebalanced, and the summary prompt is stricter. |
| 24 Dec, ~09:25 | Tested on an 11-minute EVE recording. The word-list prompt was making Whisper hear worse and skip punctuation, so it is now written like normal speech ("team hunger" -> "team hangar", "my shift" -> "my ship"). Added word lists per game, `about.txt` for the summary, stretched-word timing, and point times that snap to the right paragraph. |
| 24 Dec, ~09:45 | Ran the finished 35-minute EVE video: 3 minutes, and it reads well. Added EVE faction names, wrote out self-censored swearing, and stretched words now stick to their own sentence. |
| 24 Dec, ~16:50 | Built **V3**: looks at up to 60 frames per video with Qwen3.5 4B, writes YouTube chapters, gives the summary what was on screen, and lists names it may have misheard by comparing them with the names on screen. |
| 24 Dec, ~17:45 | First V3 run. Qwen reads the screen very well, but went silent for 26 of 58 frames: it now retries, restarts if stuck, reads answers Ollama files in the wrong place, and only redoes missing frames. Each chapter is named from its own text, and the misheard list ignores menu words and names it already knows. |
| 24 Dec, ~18:20 | V3 checked: all 58 frames described in 85 seconds. Llama got lost in 35 minutes of video, so now each chapter is described from its own part only, the summary is written from those notes, and Qwen does the writing with Llama as backup. |
| 24 Dec, ~18:25 | V3 done. Chapters and summary come out right on the real video, written by Qwen. Chapter titles no longer repeat the game's name. |
| 24 Dec, ~18:30 | **Speaker labels.** Learns your voice from raw recordings (mic on its own track) and marks game voices in finished videos as `Game:`, so the summary stops putting their words in your mouth. If it can't find your voice it says so instead of guessing. |
| 24 Dec, ~18:50 | Built **V4**, the window: `app.bat` or the Quick Launcher button. Drop videos in, watch the steps, then read, click through and copy the results. A strip shows who talks when, and misheard names can be fixed with one click. A crash in the voice step no longer costs you the subtitles. |
| 25 Dec | First run of the window, and a **second listener**. Graded against your mic-only audio, the finished EVE video had sentences timed 5 to 19 seconds too early, which also put wrong names on voices, and a new listen of the raw recording had lost 48 seconds of talking. Parakeet now double-checks Whisper: on 14 minutes of real audio, words more than a second off went from 138 to 10, and game lines labelled right from 84% to 97%. |
