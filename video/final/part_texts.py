"""Write the spoken text of each part next to its video: final/out/part_N.txt.

The text is script V2 (`script_v2.json`, the words to read, without the notes on the visuals). Each sentence carries
the time where the voice says it, in the part and in the whole video, found by aligning the script with the
Whisper word times of `cues/`. When the recording says something else than the script, the words heard are added
under the sentence.

    .venv/bin/python final/part_texts.py
"""
import difflib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUES = HERE / "cues"
OUT = HERE / "out"
PROVISIONAL = {"02_pipeline_kenzo", "03_encoder_gap_kenzo"}


def norm(w):
    return re.sub(r"[^a-z0-9%.]", "", w.lower()).strip(".")


def clock(t):
    return f"{int(t // 60)}:{t % 60:05.2f}"


def sentences(text):
    text = re.sub(r"\s*\(beat\)\s*", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+(?=[A-Z(])", text) if s.strip()]


def main():
    script = json.loads((HERE / "script_v2.json").read_text())
    spans = json.loads((CUES / "blocks.json").read_text())
    for n, (block, span) in enumerate(spans.items(), 1):
        entry = script[str(n)]
        heard = json.loads((CUES / f"{block}.json").read_text())
        offset = span["start"] - span["scene_start"]
        times = [t + offset for t, _ in heard]
        h_words = [w for _, w in heard]
        h_norm = [norm(w) for w in h_words]

        sents = sentences(" ".join(entry["text"]))
        s_tokens, owner = [], []
        for i, s in enumerate(sents):
            for w in s.split():
                s_tokens.append(norm(w))
                owner.append(i)
        match = {}
        for a, b, size in difflib.SequenceMatcher(None, s_tokens, h_norm, autojunk=False).get_matching_blocks():
            for k in range(size):
                match[a + k] = b + k

        starts = []
        for i in range(len(sents)):
            idx = [k for k in range(len(s_tokens)) if owner[k] == i]
            hit = next((k for k in idx if k in match), None)
            starts.append(None if hit is None else max(0, match[hit] - (hit - idx[0])))
        bounds = [s if s is not None else (starts[i - 1] if i else 0) for i, s in enumerate(starts)] + [len(h_words)]

        length = span["scene_end"] - span["scene_start"]
        lines = [f"Part {n}: {entry['title']}",
                 f"Voice: {entry['voice']}  |  {clock(span['scene_start'])} to {clock(span['scene_end'])} "
                 f"in the video ({length:.1f} s)", ""]
        if block in PROVISIONAL:
            lines += ["Not recorded yet: the times below are an estimate from the script at an even pace.", ""]
        lines += ["Time in part | in video | text", ""]
        for i, s in enumerate(sents):
            b0 = bounds[i]
            t = times[b0] if b0 < len(times) else length
            lines.append(f"{clock(t):>8} | {clock(span['scene_start'] + t):>8} | {s}")
            if block not in PROVISIONAL:
                said = " ".join(h_words[b0:max(b0, bounds[i + 1])])
                a, b = (norm(x.replace("colour", "color").replace("normalis", "normaliz")) for x in (s.replace(" ", ""), said.replace(" ", "")))
                if difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() < .9:
                    lines.append(f"{'':>8} | {'':>8} |   heard: {said}")
        (OUT / f"part_{n}.txt").write_text("\n".join(lines) + "\n")
        print(OUT / f"part_{n}.txt")


if __name__ == "__main__":
    main()
