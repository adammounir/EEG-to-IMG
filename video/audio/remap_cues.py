"""Carry word cues from one assembly of the soundtrack to another, exactly.

The assembly only changes pause lengths: every word keeps its place in the raw clip. So a word
time in an old block maps back to its raw clip time (old cut map), then forward (new cut map).
For a clip without old cues (Kenzo), words come from Whisper on the raw clean clip instead.

Run from video/audio with the enhance venv:
  .venv-enhance/bin/python -I remap_cues.py <old cues json> <new cues json> ../final/cues [raw-words dir]
where the raw-words dir holds <clip>.json, written by words2cues.py from Whisper on clean_v2/<clip>.wav.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import assemble as A  # noqa: E402

old_cfg, new_cfg = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
cue_dir = Path(sys.argv[3])
raw_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else None


def layout(cfg):
    """section -> list of (clip, offset in block, tmap, length)."""
    out = {}
    for c in cfg["clips"]:
        name, sec = c["clip"], c["section"]
        if c.get("placeholder_s") or not (A.CLEAN / f"{name}.wav").exists():
            continue
        y, tmap, _, _, _ = A.build_clip(name, c.get("beats", []), c.get("end_after"),
                                        c.get("sentence_pause", cfg.get("sentence_pause", 0.0)),
                                        c.get("comma_pause", cfg.get("comma_pause", 0.0)))
        lst = out.setdefault(sec, [])
        off = 0.0 if not lst else lst[-1][1] + lst[-1][3] + c.get("gap_before", cfg["gap_same_section"])
        lst.append((name, off, tmap, len(y) / A.SR))
    return out


def out_to_raw(tmap, t):
    """Inverse of assemble.map_time: output time in the clip -> raw clip time."""
    best = None
    for s, e, o in tmap:
        if o <= t <= o + (e - s):
            return s + (t - o)
        if t < o:  # inside the pause before this chunk: snap to its start
            return s if best is None else best
        best = e
    return best


old_L, new_L = layout(old_cfg), layout(new_cfg)
for sec, fn in new_cfg["block_files"].items():
    block = fn[:-4]
    new_clips = new_L.get(sec, [])
    old_path = cue_dir / f"{block}.json"
    old_clips = old_L.get(sec)
    words = []
    if old_clips:  # carry the old (checked) words over
        for t, w in json.load(open(old_path)):
            k = max(i for i, c in enumerate(old_clips) if c[1] <= t + 1e-6) if t >= old_clips[0][1] else 0
            name, off, tmap, _ = old_clips[k]
            raw = out_to_raw(tmap, t - off)
            n_name, n_off, n_tmap, _ = next(c for c in new_clips if c[0] == name)
            words.append([round(n_off + A.map_time(n_tmap, raw), 2), w])
    else:  # words from Whisper on the raw clip
        for name, off, tmap, _ in new_clips:
            for t, w in json.load(open(raw_dir / f"{name}.json")):
                words.append([round(off + A.map_time(tmap, t), 2), w])
    json.dump(words, open(cue_dir / f"{block}.json", "w"))
    print(block, len(words), "words", "(carried over)" if old_clips else "(whisper on raw clip)")
