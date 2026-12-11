---
name: free-ai-editor
description: Free AI video editor. Use when the user gives a talking-head or screen-recording video (or says "edit my video", "cut the silences", "add captions"). Cuts silences, filler words and retakes, adds jump-cut zooms, word-synced captions, animated callouts for prices and steps, sound effects, and sets YouTube loudness. Runs locally with free tools (ffmpeg + faster-whisper). Made by MR geez ai.
---

# Free AI Video Editor (MR geez ai)

You edit the user's video with `scripts/edit.py`. Everything runs on their computer for free.

## 1. First time only: setup
Check the tools, and install what's missing (ask the user before installing):
- `ffmpeg -version` must work. If not: Windows `winget install Gyan.FFmpeg`, macOS `brew install ffmpeg`, Linux `sudo apt install ffmpeg`.
- Python 3.9+ and `pip install faster-whisper numpy`.
The first edit downloads the speech model (about 480 MB, once).

## 2. Ask these questions, one message, before editing
1. Which video file? (full path)
2. Style: **bold** (white captions, key word in red), **clean** (key word in yellow) or **minimal** (small white captions)?
3. Captions: yes or no?
4. Jump-cut zooms: yes or no?
5. Sound effects (whoosh on zooms, pop on prices): yes or no?
6. Language of the video (en, fr, es, hi, ar…)?
7. How tight? **normal** (pauses over 0.35 s are shortened) or **tight** (over 0.25 s)?
8. Format: **normal** (same as the video) or **vertical Short** (9:16)? For a Short: **blur** (the whole frame over a blurred fill, best for screen recordings) or **crop** (center crop, best for a face)?

## 3. Run it
```
python <skill folder>/scripts/edit.py "<video>" --style bold --language en [--no-captions] [--no-zoom] [--no-sfx] [--max-gap 0.25] [--vertical [--vertical-mode blur|crop]]
```
It prints 4 steps and a report: original length, edited length, seconds removed, number of cuts, and the retakes it removed.
To show the plan without rendering: add `--plan-only`.

## 4. After the render
- Tell the user where the edited file is, and read them the report.
- Ask what to change. Common fixes:
  - "Too tight" → re-run with `--max-gap 0.5`
  - "A good line was cut as a retake" → check the `retakes_removed` list in `<video>_edited_work/plan.json`; to keep everything, re-run with a higher `--max-gap`, or edit the plan.
  - "Captions too big or small" → change `size` for the style in `STYLES` at the top of `edit.py`.
- The work folder `<video>_edited_work/` holds the plan, the captions file (`captions.ass`) and the cut before loudness.

## Rules
- Never upload or share the user's video anywhere. Everything stays local.
- Never delete the original video.
- Sound effects in `sfx/` are CC0 (SoundKit by Soundza): free for any use.
