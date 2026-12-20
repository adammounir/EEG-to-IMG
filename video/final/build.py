"""Render the final video, block by block, and lay the soundtrack on it.

Run from video/:

    .venv/bin/python final/build.py              # everything, 1080p
    .venv/bin/python final/build.py 5 6          # only blocks 5 and 6, then the whole video again
    .venv/bin/python final/build.py -q l 5       # quick silent check of block 5, in media/ only

final/out only holds 1080p files: a draft (-q l or m) is never exported there.

1. ``cues/blocks.json``: when each block starts in the soundtrack (read from audio/out_v2/timeline.md).
2. Each scene is rendered, then cut or padded to its exact length.
3. The scenes are put end to end and ``audio/out_v2/soundtrack.wav`` is laid on them.

When the audio changes (Kenzo's blocks), re-run Whisper on the new block files (see README) so that
``cues/<block>.json`` follows the new voice, then build again.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIDEO = HERE.parent
AUDIO = VIDEO / "audio" / "out_v2"
OUT = HERE / "out"

# block, scene file, scene class
SCENES = [
    ("01_open_adam", "b1_open.py", "B1Open"),
    ("02_pipeline_kenzo", "b2_b3_kenzo.py", "B2Pipeline"),
    ("03_encoder_gap_kenzo", "b3_encoder.py", "B3EncoderGap"),
    ("04_mlp_crossfit_julien", "b4_mlp.py", "B4MLP"),
    ("05_things_mechanism_julien", "b5_results.py", "B5Results"),
    ("06_baselines_scaling_julien", "b6_baselines.py", "B6Baselines"),
    ("07_alljoined_gap_adam", "b7_v3.py", "B7V3"),
    ("08_conclusion_adam", "b8_v3.py", "B8V3"),
]
QUALITY = {"l": ("480p15", 15), "m": ("720p30", 30), "h": ("1080p30", 30)}
# after the voice: how the video was made, thank you, references (no voice; the soundtrack gets that much silence)
END = ("b9_end.py", "B9End", 38.0)
# Adam's last words ("One last word on how this video was made..."), laid over the start of the end part
END_VOICE = (VIDEO / "audio" / "clean_v2" / "adam_9.wav", 0.6)   # file, seconds after the end part starts (b9 VOICE_AT)


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True, check=True).stdout
    return float(out)


def spans() -> dict:
    """Start of each block in the soundtrack; a scene runs from its block to the next one."""
    md = (AUDIO / "timeline.md").read_text()
    starts = [(int(n), int(m) * 60 + float(s)) for m, s, n in re.findall(r"^## (\d+):(\d+\.\d+) · (\d+) ·", md, re.M)]
    starts.sort()
    total = duration(AUDIO / "soundtrack.wav")
    out = {}
    for i, (n, t) in enumerate(starts):
        block = SCENES[n - 1][0]
        out[block] = {"start": t, "scene_start": 0.0 if i == 0 else t,
                      "scene_end": starts[i + 1][1] if i + 1 < len(starts) else total}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", default="h", choices=QUALITY, help="h: 1080p, exported; l, m: quick check in media/")
    ap.add_argument("blocks", nargs="*", type=int, help="blocks to render again (default: all)")
    ap.add_argument("--no-render", action="store_true", help="only rebuild the full video and the parts with sound")
    a = ap.parse_args()
    res, fps = QUALITY[a.q]
    S = spans()
    (HERE / "cues" / "blocks.json").write_text(json.dumps(S, indent=2))
    (OUT / "silent").mkdir(parents=True, exist_ok=True)
    parts = []
    for n, (block, file, cls) in enumerate(SCENES, 1):
        if a.q != "h":  # draft: render the scene, export nothing
            if not a.no_render and (not a.blocks or n in a.blocks):
                subprocess.run([str(VIDEO / ".venv/bin/manim"), f"-q{a.q}", "--fps", str(fps), "--disable_caching",
                                "--progress_bar", "none", f"final/{file}", cls], cwd=VIDEO, check=True)
                print(f"[build] draft: {VIDEO / 'media' / 'videos' / Path(file).stem / res / f'{cls}.mp4'}")
            continue
        part = OUT / "silent" / f"part_{n}_{res}.mp4"
        if not part.exists() or (not a.no_render and (not a.blocks or n in a.blocks)):
            subprocess.run([str(VIDEO / ".venv/bin/manim"), f"-q{a.q}", "--fps", str(fps), "--disable_caching",
                            "--progress_bar", "none", f"final/{file}", cls], cwd=VIDEO, check=True)
            src = VIDEO / "media" / "videos" / Path(file).stem / res / f"{cls}.mp4"
            length = S[block]["scene_end"] - S[block]["scene_start"]
            got = duration(src)
            if abs(got - length) > 0.1:
                print(f"[build] {cls}: {got:.2f} s rendered for {length:.2f} s")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-vf",
                            f"tpad=stop_mode=clone:stop_duration=2,fps={fps}", "-t", f"{length:.3f}",
                            "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(part)], check=True)
        parts.append(part)
    if a.q == "h":
        end = OUT / "silent" / f"part_9_{res}.mp4"
        if not end.exists() or (not a.no_render and (not a.blocks or 9 in a.blocks)):
            subprocess.run([str(VIDEO / ".venv/bin/manim"), f"-q{a.q}", "--fps", str(fps), "--disable_caching",
                            "--progress_bar", "none", f"final/{END[0]}", END[1]], cwd=VIDEO, check=True)
            src = VIDEO / "media" / "videos" / Path(END[0]).stem / res / f"{END[1]}.mp4"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-vf",
                            f"tpad=stop_mode=clone:stop_duration=2,fps={fps}", "-t", f"{END[2]:.3f}",
                            "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(end)], check=True)
        parts.append(end)
    elif not a.no_render and 9 in a.blocks:
        subprocess.run([str(VIDEO / ".venv/bin/manim"), f"-q{a.q}", "--fps", str(fps), "--disable_caching",
                        "--progress_bar", "none", f"final/{END[0]}", END[1]], cwd=VIDEO, check=True)
    if a.q != "h":
        return
    lst = OUT / "silent" / "parts.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    final = OUT / f"eeg_to_img_{res}.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-i", str(AUDIO / "soundtrack.wav"), "-i", str(END_VOICE[0]), "-filter_complex",
                    f"[1:a]apad=pad_dur={END[2]:.3f}[s];"
                    f"[2:a]adelay={int((duration(AUDIO / 'soundtrack.wav') + END_VOICE[1]) * 1000)}:all=1[v];"
                    "[s][v]amix=inputs=2:normalize=0:duration=first[a]",
                    "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-shortest", "-movflags", "+faststart", str(final)], check=True)
    print(f"[build] {final}  {duration(final):.2f} s")
    # One file per part with its own stretch of the soundtrack, to review the parts one by one.
    for n, (block, _, _) in enumerate(SCENES, 1):
        a0, a1 = S[block]["scene_start"], S[block]["scene_end"]
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(parts[n - 1]),
                        "-ss", f"{a0:.3f}", "-t", f"{a1 - a0:.3f}", "-i", str(AUDIO / "soundtrack.wav"),
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                        "-shortest", "-movflags", "+faststart", str(OUT / f"part_{n}_{res}.mp4")], check=True)
    print(f"[build] parts with sound: {OUT}/part_N_{res}.mp4")


if __name__ == "__main__":
    main()
