"""Free AI video editor (MR geez ai): cuts silences, filler words and retakes, adds jump-cut zooms, word-synced captions,
animated callouts for numbers and steps, sound effects, and sets loudness to -14 LUFS. Free tools only (ffmpeg + faster-whisper).

Usage: python edit.py INPUT.mp4 [--out OUT.mp4] [--style bold|clean|minimal] [--no-captions] [--no-zoom] [--no-sfx]
                      [--max-gap 0.35] [--model small] [--language en] [--plan-only]
"""
import argparse, json, os, re, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SFX = os.path.join(HERE, "..", "sfx")


def ensure_sfx():
    """Write the built-in sound effects to sfx/ the first time (they ship inside sfx_data.py)."""
    import base64
    sys.path.insert(0, HERE)
    from sfx_data import SOUNDS
    os.makedirs(SFX, exist_ok=True)
    for name, b64 in SOUNDS.items():
        p = os.path.join(SFX, name)
        if not os.path.exists(p):
            open(p, "wb").write(base64.b64decode(b64))
FILLERS = {"um", "uh", "erm", "uhm", "hmm", "ah"}
STYLES = {  # caption look: font size, main color, key-word box color (ASS colors are &HBBGGRR)
    "bold": dict(size=78, color="&H00FFFFFF", key="&H00303BFF", outline=6),
    "clean": dict(size=70, color="&H00FFFFFF", key="&H0000D7FF", outline=5),
    "minimal": dict(size=58, color="&H00FFFFFF", key="&H00FFFFFF", outline=3),
}


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def probe(path):
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration",
               "-of", "json", path], capture_output=True, text=True).stdout
    j = json.loads(out)
    return j["streams"][0]["width"], j["streams"][0]["height"], float(j["format"]["duration"])


def transcribe(path, model, language):
    from faster_whisper import WhisperModel
    raw = run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
              capture_output=True).stdout
    audio = np.frombuffer(raw, np.float32).copy()
    segs, _ = WhisperModel(model, device="cpu", compute_type="int8").transcribe(
        audio, language=language, beam_size=5, word_timestamps=True, vad_filter=False)
    out = []
    for s in segs:
        words = [dict(w=w.word.strip(), a=w.start, b=w.end) for w in s.words if w.word.strip()]
        if words:
            out.append(dict(text=s.text.strip(), a=words[0]["a"], b=words[-1]["b"], words=words))
    return out


norm = lambda t: re.sub(r"[^a-z0-9' ]", "", t.lower()).split()


def drop_retakes(segs):
    """A sentence that is started again right after (same first 3 words) was a mistake: keep only the last try."""
    keep = []
    for i, s in enumerate(segs):
        head = norm(s["text"])[:3]
        later = [n for n in segs[i + 1:i + 3] if n["a"] - s["b"] < 20 and len(head) >= 2 and norm(n["text"])[:3] == head]
        if later:
            s["retake"] = True
        keep.append(s)
    return [s for s in keep if not s.get("retake")], [s for s in keep if s.get("retake")]


def plan_cuts(segs, dur, max_gap, keep_gap):
    """Spans of the source to keep: every spoken word (minus fillers), with long pauses shortened to keep_gap."""
    words = [w for s in segs for w in s["words"] if re.sub(r"[^a-z]", "", w["w"].lower()) not in FILLERS]
    spans = []
    for w in words:
        a, b = max(w["a"] - 0.06, 0), min(w["b"] + 0.08, dur)
        if spans and a - spans[-1][1] <= max_gap:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            if spans:  # keep a short breath after the previous span
                spans[-1][1] = min(spans[-1][1] + keep_gap / 2, a)
                a = max(a - keep_gap / 2, spans[-1][1])
            spans.append([a, b])
    return [(round(a, 3), round(b, 3)) for a, b in spans if b - a > 0.05], words


def quiet_runs(path, thresh_db=-40):
    """10 ms loudness of the source; returns a function telling which 10 ms frames are quiet."""
    raw = run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"], capture_output=True).stdout
    x = np.frombuffer(raw, np.float32); hop = 160; n = len(x) // hop
    rms = np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms) < thresh_db


def tighten(spans, quiet, max_gap, keep_gap):
    """Whisper word times run long into pauses, so also split every span at real quiet runs longer than max_gap."""
    out = []
    for a, b in spans:
        i, j = int(a * 100), min(int(b * 100), len(quiet))
        k, start = i, a
        while k < j:
            if quiet[k]:
                e = k
                while e < j and quiet[e]:
                    e += 1
                if (e - k) / 100 > max_gap:
                    cut_a, cut_b = k / 100 + keep_gap / 2, e / 100 - keep_gap / 2
                    if cut_a - start > 0.05:
                        out.append((round(start, 3), round(cut_a, 3)))
                    start = cut_b
                k = e
            else:
                k += 1
        if b - start > 0.05:
            out.append((round(start, 3), round(b, 3)))
    return out


def remap(t, spans, snap=0.5):
    """Time in the source -> time in the edit. A time just inside a trimmed pause snaps to the next kept part; else None."""
    acc = 0.0
    for a, b in spans:
        if a <= t <= b:
            return acc + (t - a)
        if t < a <= t + snap:
            return acc
        acc += b - a
    return None


def ass_time(t):
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def captions_ass(words, spans, W, H, style, out):
    st = STYLES[style]
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Arial Black,{st['size']},{st['color']},&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{st['outline']},2,2,60,60,{int(H * 0.12)},1
Style: Call,Arial Black,{int(st['size'] * 2.2)},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,8,3,8,60,60,{int(H * 0.14)},1
Style: Step,Arial Black,{int(st['size'] * 0.9)},&H00FFFFFF,&H000000FF,{st['key']},&H00000000,-1,0,0,0,100,100,2,0,3,14,0,7,70,70,70,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev, group, callouts = [], [], []
    tw = [(remap(w["a"], spans), remap(w["b"], spans), w["w"]) for w in words]
    tw = [x for x in tw if x[0] is not None and x[1] is not None]
    for i, (a, b, w) in enumerate(tw):
        group.append((a, b, w))
        nxt = tw[i + 1] if i + 1 < len(tw) else None
        if len(group) == 3 or nxt is None or nxt[0] - b > 0.25 or re.search(r"[.?!]$", w):
            key = max(group, key=lambda g: (bool(re.search(r"\d", g[2])), len(g[2])))[2]
            txt = " ".join((f"{{\\c{st['key']}}}{g[2].upper()}{{\\c{st['color']}}}" if g[2] == key and style != "minimal" else g[2].upper())
                           for g in group)
            end = min(nxt[0] if nxt else group[-1][1] + 0.4, group[-1][1] + 0.4)
            ev.append(f"Dialogue: 0,{ass_time(group[0][0])},{ass_time(end)},Cap,,0,0,0,,{{\\fscx85\\fscy85\\t(0,90,\\fscx100\\fscy100)}}{txt}")
            group = []
        tok = w.strip(".,!?")
        if re.fullmatch(r"\$\d[\d,.]*|\d[\d,.]*%|\d{1,3}(,\d{3})+", tok):  # money, percents, big numbers only
            callouts.append((a, tok))
        m = re.match(r"(?i)^step$", w.strip(".,"))
        nxt_w = tw[i + 1][2].strip(".,").lower() if i + 1 < len(tw) else ""
        if m and (nxt_w.isdigit() or nxt_w in ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")):
            callouts.append((a, "STEP " + nxt_w.upper()))
    for a, txt in callouts:
        sty = "Step" if txt.startswith("STEP") else "Call"
        anim = "{\\fad(120,200)\\move(-40,0,0,0,0,180)}" if sty == "Step" else "{\\fad(80,250)\\fscx60\\fscy60\\t(0,140,\\fscx100\\fscy100)}"
        ev.append(f"Dialogue: 1,{ass_time(a)},{ass_time(a + (2.2 if sty == 'Step' else 1.4))},{sty},,0,0,0,,{anim}{txt}")
    open(out, "w", encoding="utf-8").write(head + "\n".join(ev) + "\n")
    return callouts


def render(src, spans, out, W, H, zoom, ass, sfx_events, tmp):
    """Cut + zoom every other sentence + burn captions + sound effects + loudness."""
    parts, filt = [], []
    for i, (a, b) in enumerate(spans):
        z = zoom and i % 3 == 1
        v = f"[0:v]trim={a}:{b},setpts=PTS-STARTPTS" + (f",crop=iw/1.12:ih/1.12,scale={W}:{H}" if z else "") + f",setsar=1[v{i}]"
        au = f"[0:a]atrim={a}:{b},asetpts=PTS-STARTPTS,afade=t=in:d=0.01,afade=t=out:st={max(b - a - 0.012, 0):.3f}:d=0.012[a{i}]"
        filt += [v, au]; parts.append(f"[v{i}][a{i}]")
    filt.append("".join(parts) + f"concat=n={len(spans)}:v=1:a=1[vc][ac]")
    vlast = "[vc]"
    if ass:
        p = ass.replace("\\", "/").replace(":", "\\:")
        filt.append(f"[vc]ass='{p}'[vs]"); vlast = "[vs]"
    inputs = ["-i", src]
    alast = "[ac]"
    if sfx_events:
        mix = ["[ac]"]
        for k, (t, name, vol) in enumerate(sfx_events):
            inputs += ["-i", os.path.join(SFX, name)]
            filt.append(f"[{k + 1}:a]adelay={int(t * 1000)}|{int(t * 1000)},volume={vol}[s{k}]"); mix.append(f"[s{k}]")
        filt.append("".join(mix) + f"amix=inputs={len(mix)}:normalize=0:duration=first[am]"); alast = "[am]"
    gf = os.path.join(tmp, "graph.txt"); open(gf, "w", encoding="utf-8").write(";\n".join(filt))
    mid = os.path.join(tmp, "cut.mp4")
    run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *inputs, "-/filter_complex", gf, "-map", vlast, "-map", alast,
         "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", mid])
    # loudness: measure, then apply (two-pass), with a limiter
    m = run(["ffmpeg", "-nostdin", "-hide_banner", "-i", mid, "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
            capture_output=True, text=True).stderr
    j = json.loads(m[m.rindex("{"):m.rindex("}") + 1])
    ln = (f"loudnorm=I=-14:TP=-1.5:LRA=11:measured_I={j['input_i']}:measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}"
          f":measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true,aresample=48000")
    run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", mid, "-c:v", "copy", "-af", ln, "-c:a", "aac", "-aac_coder", "fast",
         "-b:a", "192k", out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("--out"); ap.add_argument("--style", default="bold", choices=list(STYLES))
    ap.add_argument("--no-captions", action="store_true"); ap.add_argument("--no-zoom", action="store_true")
    ap.add_argument("--vertical", action="store_true", help="make a 9:16 Short (1080x1920)")
    ap.add_argument("--vertical-mode", default="blur", choices=["blur", "crop"], help="blur: whole frame over a blurred fill (best for screen recordings); crop: center crop")
    ap.add_argument("--no-sfx", action="store_true"); ap.add_argument("--max-gap", type=float, default=0.35)
    ap.add_argument("--keep-gap", type=float, default=0.15); ap.add_argument("--model", default="small")
    ap.add_argument("--language", default=None); ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    src = os.path.abspath(a.input); out = os.path.abspath(a.out or os.path.splitext(src)[0] + "_edited.mp4")
    tmp = os.path.splitext(out)[0] + "_work"; os.makedirs(tmp, exist_ok=True)
    if a.vertical:  # a 9:16 Short: crop the middle of the frame first, then edit that
        vsrc = os.path.join(tmp, "vertical_src.mp4")
        vf = ("crop=ih*9/16:ih,scale=1080:1920,setsar=1" if a.vertical_mode == "crop" else  # blur keeps the whole frame visible
              "split[a][b];[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=24:2[bg];"
              "[b]scale=1080:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1")
        run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src, "-filter_complex" if a.vertical_mode == "blur" else "-vf", vf,
             "-c:v", "libx264", "-crf", "18", "-c:a", "copy", vsrc])
        src = vsrc
    W, H, dur = probe(src)
    print(f"[1/4] Listening to the video ({dur:.0f} s)...", flush=True)
    segs = transcribe(src, a.model, a.language)
    segs, retakes = drop_retakes(segs)
    spans, words = plan_cuts(segs, dur, a.max_gap, a.keep_gap)
    spans = tighten(spans, quiet_runs(src), a.max_gap, a.keep_gap)
    new = sum(b - a_ for a_, b in spans)
    report = dict(original_s=round(dur, 1), edited_s=round(new, 1), removed_s=round(dur - new, 1), cuts=len(spans) - 1,
                  retakes_removed=[r["text"] for r in retakes])
    json.dump(dict(report=report, spans=spans, segments=segs), open(os.path.join(tmp, "plan.json"), "w"), indent=1)
    print(f"[2/4] Plan: {report['cuts']} cuts, {report['removed_s']} s removed, {len(retakes)} retakes removed", flush=True)
    if a.plan_only:
        print(json.dumps(report, indent=1)); return
    ass = None; callouts = []
    if not a.no_captions:
        ass = os.path.join(tmp, "captions.ass"); callouts = captions_ass(words, spans, W, H, a.style, ass)
    sfx = []
    if not a.no_sfx:
        ensure_sfx()
        acc = 0.0
        for i, (s0, s1) in enumerate(spans):
            if a.no_zoom is False and i % 3 == 1 and acc > 0.5:
                sfx.append((acc, "quick-air-whoosh.mp3", 0.25))
            acc += s1 - s0
        sfx += [(t, "short-pop.mp3", 0.35) for t, _ in callouts]
        sfx = sorted(sfx)[:60]
    print("[3/4] Editing: cuts, zooms, captions, sound...", flush=True)
    render(src, spans, out, W, H, not a.no_zoom, ass, sfx, tmp)
    print(f"[4/4] Done: {out}", flush=True)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    # self-check of the pure parts (no files needed)
    assert remap(5.0, [(0, 2), (4, 6)]) == 3.0 and remap(3.0, [(0, 2), (4, 6)]) is None and remap(3.8, [(0, 2), (4, 6)]) == 2.0
    _s = [dict(text="So the first thing", a=0, b=1, words=[]), dict(text="So the first step is easy", a=2, b=4, words=[])]
    assert len(drop_retakes(_s)[0]) == 1 and drop_retakes(_s)[0][0]["text"].endswith("easy")
    _sp, _ = plan_cuts([dict(text="", a=0, b=3, words=[dict(w="hi", a=0.5, b=0.8), dict(w="um", a=1.0, b=1.2), dict(w="there", a=2.5, b=2.9)])], 3.0, 0.35, 0.15)
    assert len(_sp) == 2, _sp
    _q = np.zeros(300, bool); _q[100:200] = True
    assert len(tighten([(0.0, 3.0)], _q, 0.35, 0.15)) == 2
    main()
