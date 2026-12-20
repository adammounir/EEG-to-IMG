"""whisper-cli -ojf output (with -dtw) -> [[start, word], ...] for final/cues/<block>.json."""
import json, sys

d = json.load(open(sys.argv[1]))
out = []
for seg in d["transcription"]:
    toks = [t for t in seg.get("tokens", []) if not t["text"].startswith("[_")]
    txt = seg["text"].strip()
    if not txt or not toks:
        continue
    t = toks[0].get("t_dtw", -1)
    if t is None or t < 0:
        t = seg["offsets"]["from"] / 10
    out.append([round(t / 100, 2), txt])
json.dump(out, open(sys.argv[2], "w"))
print(len(out), "words;", " ".join(w for _, w in out))
