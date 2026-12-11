# Free AI Video Editor: a free skill by MR geez ai

Give it your raw video. It cuts the silences, the "um"s and your retakes, adds jump-cut zooms, word-synced captions, big callouts for prices and steps, sound effects, sets YouTube loudness (-14 LUFS), and can make a vertical 9:16 Short (blurred background or center crop). No subscription, no paid API: it runs on your computer with ffmpeg and faster-whisper.

## Install
**OpenCode (free):** unzip this folder into `~/.config/opencode/skills/free-ai-editor` (Windows: `C:\Users\<you>\.config\opencode\skills\free-ai-editor`), restart OpenCode, and say: "edit my video with the free-ai-editor skill".
**Claude:** Customize → Skills → upload the zip. Code execution must be on.
**Any other agent:** point it at `SKILL.md`.

## Requirements
ffmpeg, Python 3.9+, `pip install faster-whisper numpy`. The first run downloads the speech model (about 480 MB).

## License
Code: MIT. Sound effects in `sfx/`: CC0 (SoundKit by Soundza).
