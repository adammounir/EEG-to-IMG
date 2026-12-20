"""Provisional word times for blocks that are not recorded yet (Kenzo's blocks 2 and 3).

The words of script V2 are spread over the length reserved in the soundtrack, at an even pace, with
one second for each (beat). Once the block is recorded, Whisper replaces these files (see README).

    .venv/bin/python final/script_cues.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

SCRIPT = {
    "02_pipeline_kenzo": """Why is EEG reconstruction so difficult? Compare it with fMRI. Scanners reconstruct images well
with CLIP and diffusion, but they are slow, costly, and not mobile. EEG is cheap, portable, and very fast. But the
skull filters the signal, so noise is high and we must average repeated trials. We use two datasets: THINGS-EEG2 with
10 subjects and 200 unseen concepts, and Alljoined-1 from another 64-electrode headset. (beat) On both, an encoder
feeds frozen SDXL-Turbo with an IP-Adapter. We use 1 step, an empty prompt, and fixed noise, so the image depends only
on the vector. (beat) This setup shows an interface problem. Standard encoders learn retrieval, not generation. Ours
gets 16.1% top-1 in normalised space, but drops to 7.2% in raw CLIP space. (beat) Instead of a bigger encoder or
fine-tuning the generator, we work directly in CLIP latent space. Inspired by MaskInversion, we keep both models
frozen and train a small network to shift each vector before generation, with no test targets.""",
    "03_encoder_gap_kenzo": """Before detailing this new approach, let's review the baseline encoder and evaluation. We use
a 0.7M-parameter ShallowCNN with temporal and spatial convolutions, pooling, and a linear head. We train it from
scratch with CLIP contrastive loss on normalised ViT-H/14 targets, ignoring repeated images. At test time, we average
trials, undo the normalisation, and rescale to the training mean norm. This gives the plain vector. (beat) We generate
images from these vectors and score them with MindEye's 8 metrics plus an independent model, DINOv2-Large, using 2-way
accuracy where chance is 0.5. (beat) Under this metric, ground-truth CLIP sets the ceiling at 1.000 for the 2-way and
97.5% top-1. (beat) Plain EEG is above chance in every subject, but averages only 0.636 on THINGS-EEG2 and 0.633 on
Alljoined-1.""",
}


def main():
    spans = json.loads((HERE / "cues" / "blocks.json").read_text())
    for block, script in SCRIPT.items():
        length = spans[block]["scene_end"] - spans[block]["scene_start"] - 1.6 - 0.2  # gap to the next block
        toks = script.split()
        beats = sum(t == "(beat)" for t in toks)
        words = [t for t in toks if t != "(beat)"]
        stops = sum(bool(re.search(r"[.?]$", w)) for w in words)
        # time of a word: its letters, plus a short pause after a full stop
        weight = lambda w: len(w) + 3
        total = sum(map(weight, words)) + 6 * stops
        k = (length - beats * 1.0) / total
        t, out = 0.2, []
        for tok in toks:
            if tok == "(beat)":
                t += 1.0
                continue
            out.append([round(t, 2), tok])
            t += weight(tok) * k + (6 * k if re.search(r"[.?]$", tok) else 0)
        (HERE / "cues" / f"{block}.json").write_text(json.dumps(out))
        print(f"{block}: {len(out)} words over {t:.1f} s (provisional)")


if __name__ == "__main__":
    main()
