"""Drop from a THINGS-EEG1 file every image whose concept is a test concept of THINGS-EEG2,
so a model pre-trained on it has never trained on THINGS-EEG2's test concepts.
The test split is kept whole: it is only evaluated, never trained on (14 % of its trials,
15,456 of 110,400, are of those concepts).
Usage: drop_concepts.py things1.pt things-eeg2.pt out.pt"""
import sys
from pathlib import Path

import torch

src, ref, out = sys.argv[1:4]
d = torch.load(src, mmap=True, weights_only=False)
r = torch.load(ref, mmap=True, weights_only=False)
test = {Path(r["image_paths"][i]).parent.name.split("_", 1)[1] for i in r["stim"]["test"].unique().tolist()}
concept = [Path(p).parent.name for p in d["image_paths"]]
bad = torch.tensor([c in test for c in concept])
print(f"{len(test)} THINGS-EEG2 test concepts; {int(bad.sum())} of {len(concept)} THINGS-EEG1 images are of one")
for s in list(d["X"]):
    if s == "test":
        print(f"test: {int(bad[d['stim'][s]].sum())} of {len(d['stim'][s])} trials of those concepts, kept (evaluation only)")
        continue
    keep = ~bad[d["stim"][s]]
    for k in ("X", "stim", "subject"):
        d[k][s] = d[k][s][keep]
    print(f"{s}: {int(keep.sum())} of {len(keep)} trials kept", flush=True)
d["meta"] = {**d["meta"], "excluded": f"from train and val, concepts of the test images of {Path(ref).name}"}
torch.save(d, out)
print("saved", out)
