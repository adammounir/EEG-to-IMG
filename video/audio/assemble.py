"""Assemble the cleaned clips into one paced soundtrack.

Pacing rules:
  * Pauses are found from the energy of the cleaned audio. Breaths and mouth noise
    inside a pause are dropped, because the pause is rebuilt as silence.
  * Natural pauses are tightened by length: a short breath stays short and a
    sentence end stays a sentence end, just snappier.
  * "Beats" from cues.json lengthen chosen pauses. These are the moments where the
    picture has to speak alone: a result appears, a diagram builds, a question lands.
  * Gaps between clips: a small gap between parts of the same section, a larger
    one when a section or the speaker changes.

Outputs (in out/):
  soundtrack.wav  48 kHz mono
  timeline.csv    one row per sentence: section, clip, start, end, text
  timeline.md     the same, readable, with each section's start time and the beats
  soundtrack.srt  subtitles on the final timeline (Whisper text, to proofread)
"""
import csv, json, os, re, sys
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).parent
CLEAN = ROOT / os.environ.get("CLEAN", "clean")   # which cleaned version to assemble
OUT = ROOT / os.environ.get("OUT", "out")
TRANS = ROOT / os.environ.get("TRANSCRIPTS", "transcripts")
CUES = ROOT / os.environ.get("CUES", "cues.json")
SR = 48000
FRAME = 0.01
SPEECH_DB = -30.0      # frames above this are speech
MIN_PAUSE = 0.18       # shorter dips are part of the speech
MIN_BLIP = 0.07        # speech runs shorter than this inside a pause are breaths or clicks
# Kept around words. The tail is long on purpose: a sentence must be allowed to
# decay (last consonant, voice release) before the cut, or the cut sounds early.
TAIL, HEAD = 0.20, 0.10
FADE_IN, FADE_OUT = 0.015, 0.06
# Rebuilt pauses get a room tone at the clip's own background level (no "dead air"
# when the background is audible, e.g. without AI cleaning).


def tighten(d):
    """Natural pause length to new length (seconds): short pauses untouched,
    longer ones shortened gently (half of what exceeds 0.4 s), capped at 0.85 s."""
    if d < 0.40:
        return d
    return min(0.85, 0.40 + 0.5 * (d - 0.40))


def room_tone(rng, n, level_db):
    """Quiet pink-ish noise at level_db so a rebuilt pause is not digital silence."""
    w = rng.standard_normal(n + 64)
    p = np.convolve(w, np.ones(32) / 32, mode="same")[:n] * 0.6 + w[:n] * 0.08
    p *= 10 ** (level_db / 20) / (np.sqrt((p ** 2).mean()) + 1e-12)
    return p


def rms_db(x):
    h = int(SR * FRAME)
    n = len(x) // h
    r = np.sqrt((x[: n * h].reshape(n, h) ** 2).mean(1))
    return 20 * np.log10(r + 1e-9)


def find_pauses(x):
    sp = rms_db(x) > SPEECH_DB
    # remove short speech blips (breath peaks, clicks) surrounded by silence
    runs, i = [], 0
    while i < len(sp):
        j = i
        while j < len(sp) and sp[j] == sp[i]:
            j += 1
        runs.append([sp[i], i, j])
        i = j
    for k, (v, a, b) in enumerate(runs):
        if v and (b - a) * FRAME < MIN_BLIP and 0 < k < len(runs) - 1:
            sp[a:b] = False
    pauses, i = [], 0
    while i < len(sp):
        if not sp[i]:
            j = i
            while j < len(sp) and not sp[j]:
                j += 1
            pauses.append((i * FRAME, j * FRAME))
            i = j
        else:
            i += 1
    return pauses  # includes leading / trailing silence


def norm(w):
    return re.sub(r"[^a-z0-9.%]", "", w.lower()).strip(".")


def load_words(name):
    d = json.load(open(TRANS / f"{name}_words.json"))
    return [(s["offsets"]["from"] / 1000, s["offsets"]["to"] / 1000, s["text"].strip())
            for s in d["transcription"] if s["text"].strip()]


def load_segs(name):
    d = json.load(open(TRANS / f"{name}_segs.json"))
    return [(s["offsets"]["from"] / 1000, s["offsets"]["to"] / 1000, s["text"].strip())
            for s in d["transcription"] if s["text"].strip()]


def anchor_time(words, phrase):
    """Return (start of last anchor word, start of the word after it)."""
    target = [norm(w) for w in phrase.split()]
    toks = [norm(w[2]) for w in words]
    n = len(target)
    for i in range(len(toks) - n, -1, -1):
        if toks[i:i + n] == target:
            last = i + n - 1
            nxt = words[last + 1][0] if last + 1 < len(words) else words[last][1]
            return words[last][0], nxt
    raise SystemExit(f"anchor not found: {phrase!r}")


def floor_pauses(words, inner, target, secs, ends):
    """Every word ending with one of ``ends`` (e.g. ".?!") gets a pause of at least ``secs``
    after it: the longest pause between that word and the next one."""
    for k, (a, b, text) in enumerate(words[:-1]):
        if not text.endswith(tuple(ends)):
            continue
        nxt = words[k + 1][0]
        near = [p for p in inner if p[1] > b - 0.3 and p[0] < nxt + 0.3]
        if near:
            best = max(near, key=lambda p: p[1] - p[0])
            target[best] = max(target[best], secs)


def build_clip(name, beats, end_after=None, sentence_pause=0.0, comma_pause=0.0):
    x, sr = sf.read(CLEAN / f"{name}.wav")
    assert sr == SR, (name, sr)
    if x.ndim > 1:
        x = x.mean(1)
    words = load_words(name)
    dur = len(x) / SR
    pauses = find_pauses(x)
    db = rms_db(x)
    quiet = db[db < SPEECH_DB - 6]
    floor = float(np.clip(np.percentile(quiet, 15), -80, -45)) if len(quiet) else -70.0
    inner = [p for p in pauses if p[0] > 0.05 and p[1] < dur - 0.05 and p[1] - p[0] >= MIN_PAUSE]
    lead = pauses[0][1] if pauses and pauses[0][0] <= 0.05 else 0.0
    trail = pauses[-1][0] if pauses and pauses[-1][1] >= dur - 0.05 else dur
    if end_after:  # drop everything said after this phrase (e.g. a stray "Thank you.")
        a, _ = anchor_time(words, end_after)
        after = [p for p in pauses if p[0] > a and p[1] - p[0] >= MIN_PAUSE]
        if after:
            trail = min(trail, after[0][0])
            inner = [p for p in inner if p[1] <= trail]

    target = {p: tighten(p[1] - p[0]) for p in inner}
    # Room for the visuals (Adam, 19 Dec): a pause after every sentence and every comma,
    # so an animation never has to rush to keep up with the voice.
    if comma_pause:
        floor_pauses(words, inner, target, comma_pause, ",;:")
    if sentence_pause:
        floor_pauses(words, inner, target, sentence_pause, ".?!")
    beat_log, used = [], set()
    for phrase, secs in beats:
        a, b = anchor_time(words, phrase)
        # Whisper word times drift by up to ~0.5 s, so take the longest pause
        # around the anchor word: a sentence end is the longest pause nearby.
        # A pause already given to an earlier beat is not reused (two close
        # anchors would otherwise share the longest pause and lose a beat).
        near = [p for p in inner if p[1] > a - 0.8 and p[0] < b + 0.5 and p not in used]
        best = max(near, key=lambda p: p[1] - p[0]) if near else None
        if best is None:
            print(f"  ! no pause after {phrase!r} in {name}; beat skipped", file=sys.stderr)
            continue
        used.add(best)
        target[best] = max(target[best], secs)
        beat_log.append((phrase, secs, best[0]))

    # cut list: speech chunks [s, e) of the original, each followed by a pause of given length
    chunks, cur = [], max(0.0, lead - HEAD)
    for p in sorted(inner):
        s_end = p[0] + TAIL
        nxt = p[1] - HEAD
        if nxt <= s_end:  # pause too short to edit
            continue
        chunks.append((cur, s_end, max(0.0, target[p] - TAIL - HEAD)))
        cur = nxt
    chunks.append((cur, min(dur, trail + TAIL), 0.0))

    out, tmap, t = [], [], 0.0
    fi, fo = int(FADE_IN * SR), int(FADE_OUT * SR)
    rng = np.random.default_rng(0)
    for k, (s, e, gap) in enumerate(chunks):
        seg = x[int(s * SR): int(e * SR)].copy()
        if len(seg) > fi + fo:
            if k > 0:
                seg[:fi] *= np.linspace(0, 1, fi)
            if gap > 0:
                seg[-fo:] *= np.cos(np.linspace(0, np.pi / 2, fo)) ** 2
        out.append(seg)
        tmap.append((s, e, t))
        t += len(seg) / SR
        n = int(gap * SR)
        if n:
            out.append(room_tone(rng, n, floor))
        t += gap
    y = np.concatenate(out)
    return y, tmap, beat_log, dur, floor


def map_time(tmap, t):
    for s, e, o in tmap:
        if t < s:
            return o
        if t <= e:
            return o + (t - s)
    s, e, o = tmap[-1]
    return o + (e - s)


def fmt(t, srt=False):
    m, s = divmod(t, 60)
    if srt:
        h, m = divmod(int(m), 60)
        return f"{h:02d}:{m:02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"
    return f"{int(m)}:{s:05.2f}"


RNG = np.random.default_rng(1)


def main():
    cues = json.load(open(CUES))
    block_files = cues.get("block_files", {})
    blocks = {}  # section -> list of arrays (clips + same-section gaps), written to out/blocks/
    out_dir = OUT
    out_dir.mkdir(exist_ok=True)
    parts, rows, md, t = [], [], [], 0.0
    t += cues["lead_in"]
    lead_slot = len(parts)
    prev_section, prev_floor = None, None
    missing = []
    for i, c in enumerate(cues["clips"]):
        name, section = c["clip"], c["section"]
        if not (CLEAN / f"{name}.wav").exists():
            missing.append(name)
            hold = c.get("placeholder_s")
            if not hold:
                continue
            # Missing recording: keep its slot as quiet room tone of the planned length,
            # so the later blocks already sit near their final times.
            fl = prev_floor if prev_floor is not None else -70.0
            if prev_section is not None:
                gap = cues["gap_same_section"] if section == prev_section else cues["gap_new_section"]
                parts.append(room_tone(RNG, int(gap * SR), fl)); t += gap
            if section != prev_section:
                md.append(f"\n## {fmt(t)} · {section}\n")
            md.append(f"- **{fmt(t)}** `{name}` NOT RECORDED YET: {hold:.0f} s placeholder (room tone)")
            parts.append(room_tone(RNG, int(hold * SR), fl)); t += hold
            prev_section, prev_floor = section, fl
            continue
        y, tmap, beats, raw, floor = build_clip(name, c.get("beats", []), c.get("end_after"),
                                                  c.get("sentence_pause", cues.get("sentence_pause", 0.0)),
                                                  c.get("comma_pause", cues.get("comma_pause", 0.0)))
        if section in blocks:
            blocks[section].append(room_tone(RNG, int(c.get("gap_before", cues["gap_same_section"]) * SR), floor))
        blocks.setdefault(section, []).append(y)
        if prev_section is not None:
            # gap_before (per clip): more time for the picture after the previous take (Adam, 20 Dec)
            gap = c.get("gap_before", cues["gap_same_section"]) if section == prev_section else cues["gap_new_section"]
            parts.append(room_tone(RNG, int(gap * SR), min(prev_floor, floor)))
            t += gap
        else:
            parts.insert(lead_slot, room_tone(RNG, int(cues["lead_in"] * SR), floor))
        if section != prev_section:
            md.append(f"\n## {fmt(t)} · {section}\n")
        for a, b, text in load_segs(name):
            rows.append([section, name, round(t + map_time(tmap, a), 2), round(t + map_time(tmap, b), 2), text])
        md.append(f"- **{fmt(t)}** `{name}` ({raw:.1f} s raw → {len(y)/SR:.1f} s)")
        for phrase, secs, at in beats:
            md.append(f"  - beat {secs:.1f} s at {fmt(t + map_time(tmap, at))} after “…{phrase}”")
        parts.append(y)
        t += len(y) / SR
        prev_section, prev_floor = section, floor
    parts.append(room_tone(RNG, int(cues["tail"] * SR), prev_floor))
    t += cues["tail"]
    y = np.concatenate(parts)
    sf.write(out_dir / "soundtrack.wav", y.astype(np.float32), SR, subtype="PCM_24")

    if blocks:
        (out_dir / "blocks").mkdir(exist_ok=True)
        for sec, ys in blocks.items():
            fn = block_files.get(sec, re.sub(r"[^a-z0-9]+", "_", sec.lower()).strip("_") + ".wav")
            sf.write(out_dir / "blocks" / fn, np.concatenate(ys).astype(np.float32), SR, subtype="PCM_24")
    with open(out_dir / "timeline.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["section", "clip", "start_s", "end_s", "text"])
        w.writerows(rows)
    with open(out_dir / "soundtrack.srt", "w") as fh:
        for k, (_, _, a, b, text) in enumerate(rows, 1):
            fh.write(f"{k}\n{fmt(a, True)} --> {fmt(b, True)}\n{text}\n\n")
    head = [f"# Soundtrack timeline\n", f"Total: **{fmt(t)}** ({t:.1f} s)"]
    if missing:
        head.append(f"\nMissing clips (not in clean/ yet): {', '.join(missing)}")
    (out_dir / "timeline.md").write_text("\n".join(head + md) + "\n")
    print(f"total {fmt(t)} ({t:.1f} s); missing: {missing or 'none'}")


if __name__ == "__main__":
    main()
