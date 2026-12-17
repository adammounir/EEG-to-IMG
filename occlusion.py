"""Occlusion maps: which parts of the EEG drive the CLIP prediction, and which drive the generated image.

    python occlusion.py --data data/things-eeg2_clip-vit-h.pt --run runs/things-eeg2_clip-vit-h/cnn-clip-seed0-sub0
    python occlusion.py --data ... --run ... --encoder-only        # the CLIP map alone, in seconds

One mask at a time: a scalp region (from the 10-10 channel names), one electrode (--masks electrodes, for scalp
maps; best with --encoder-only, 63 masks) or a 100 ms window (epochs start at image onset).
In every test trial of the run's subject, the masked part is replaced by the same part of a trial of another test
image (--fill swap: the signal keeps its statistics but loses what is specific to the image) or by zeros (--fill zero).
The trained encoder predicts each masked trial; predictions are averaged per image, as `generate.py --average` does.
Two scores per image, both 2-way identification among the test images (chance 0.5):
- clip: the prediction against the CLIP embeddings of the test images (the encoder map);
- dino: the image generated from the prediction against the seen images, with DINOv2 (the generation map).
The map is the drop of each score from the unmasked EEG, per image, with a 95 % bootstrap interval over images.
Writes <run>/occlusion-<fill>.json (means, drops, intervals) and .pt (per-image scores).
"""
import argparse
import json
from pathlib import Path

import torch

from data import only_subject, zscore_images
from generate import generate, load_pipeline, to_clip_space
from metrics import average_repeats
from models import build_model
from score import DINO, bootstrap_ci, dino_embeddings, two_way

# 10-10 name prefix (the name without its number or z) -> scalp region
REGIONS = {"Fp": "prefrontal", "AF": "prefrontal", "F": "frontal", "FC": "fronto-central", "FT": "temporal",
           "T": "temporal", "TP": "temporal", "C": "central", "CP": "centro-parietal", "P": "parietal",
           "PO": "parieto-occipital", "O": "occipital", "I": "occipital"}


def regions(channels):
    """{region: channel indices}, from 10-10 names (Fp1, AFz, PO7...)."""
    out = {}
    for i, name in enumerate(channels):
        out.setdefault(REGIONS.get(name.rstrip("0123456789z"), "other"), []).append(i)
    return out


def windows(n_times, sfreq, width=0.1):
    """{'0-100 ms': slice, ...}: consecutive windows of `width` seconds from image onset."""
    step = round(width * sfreq)
    return {f"{round(1000 * a / sfreq)}-{round(1000 * min(a + step, n_times) / sfreq)} ms": slice(a, a + step)
            for a in range(0, n_times, step)}


def other_image_trials(stim, generator):
    """For each trial, the index of a random trial of another image."""
    donor = torch.randperm(len(stim), generator=generator)
    while (clash := stim[donor] == stim).any():
        donor[clash] = torch.randint(len(stim), (int(clash.sum()),), generator=generator)
    return donor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="the file the run was trained on")
    p.add_argument("--run", required=True, type=Path, help="run folder with model.pt and metrics.json")
    p.add_argument("--fill", default="swap", choices=["swap", "zero"])
    p.add_argument("--masks", nargs="+", default=["regions", "windows"], choices=["regions", "windows", "electrodes"])
    p.add_argument("--n", type=int, default=None, help="first n test images (default all)")
    p.add_argument("--encoder-only", action="store_true", help="skip the images: CLIP map only")
    p.add_argument("--seed", type=int, default=0, help="donor trials and starting noise")
    args = p.parse_args()

    result = json.loads((args.run / "metrics.json").read_text())
    if Path(result["args"]["data"]).stem != Path(args.data).stem:
        raise SystemExit(f"{args.run} was trained on {result['args']['data']}, not {args.data}")
    data = torch.load(args.data, mmap=True, weights_only=False)
    sub = data if result["subject"] is None else only_subject(data, result["subject"])
    zscored = not result["args"]["no_zscore"]
    ids = sub["stim"]["test"].unique()[:args.n]
    keep = torch.isin(sub["stim"]["test"], ids)
    X, stim = sub["X"]["test"][keep].float(), sub["stim"]["test"][keep]
    bank = (zscore_images(sub) if zscored else sub["image_emb"])[ids]  # the targets the encoder was trained on

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(result["encoder"], X.shape[1], X.shape[2], bank.shape[1])
    model.load_state_dict(torch.load(args.run / "model.pt", map_location="cpu"))
    model.to(device).eval()

    @torch.no_grad()
    def encode(x):
        """Mean prediction per test image, rows in the order of ids."""
        pred = torch.cat([model(x[i:i + 1024].to(device)).float().cpu() for i in range(0, len(x), 1024)])
        avg, avg_stim, _ = average_repeats(pred, stim, torch.zeros_like(stim))
        assert torch.equal(avg_stim, ids)
        return avg

    if not args.encoder_only:
        from transformers import AutoImageProcessor, AutoModel

        pipe = load_pipeline(1.0, device)
        processor = AutoImageProcessor.from_pretrained(DINO)
        dino = AutoModel.from_pretrained(DINO).to(device).eval()
        seen = dino_embeddings([data["image_paths"][i] for i in ids.tolist()], dino, processor)

    masks = {"none": (slice(None), slice(0, 0))}
    if {"regions", "electrodes"} & set(args.masks) and data.get("channels") is None:
        raise SystemExit(f"{args.data} has no channel names: can't build regions or electrode masks")
    if "regions" in args.masks:
        masks.update({r: (chans, slice(None)) for r, chans in regions(data["channels"]).items()})
    if "electrodes" in args.masks:
        masks.update({name: ([i], slice(None)) for i, name in enumerate(data["channels"])})
    if "windows" in args.masks:
        masks.update({w: (slice(None), t) for w, t in windows(X.shape[2], data["meta"]["sfreq"]).items()})

    g = torch.Generator().manual_seed(args.seed)
    donor = X[other_image_trials(stim, g)] if args.fill == "swap" else torch.zeros_like(X)
    scores, out = {}, {}
    for name, (chans, times) in masks.items():
        x = X.clone()
        x[:, chans, times] = donor[:, chans, times]
        avg = encode(x)
        scores[name] = {"clip": two_way(avg, bank)[0]}
        if not args.encoder_only:
            images = [generate(pipe, e, args.seed, 1) for e in to_clip_space(avg, sub, zscored)]
            scores[name]["dino"] = two_way(dino_embeddings(images, dino, processor), seen)[0]
        line, out[name] = f"{name:18s}", {}
        for k, v in scores[name].items():
            drop = scores["none"][k] - v
            ci = bootstrap_ci(drop)
            out[name].update({f"{k}_two_way": v.mean().item(), f"{k}_drop": drop.mean().item(), f"{k}_drop_ci": ci})
            line += f"  {k} 2-way {v.mean():.3f}, drop {drop.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
        print(line, flush=True)

    stem = args.run / ("occlusion-" + args.fill + ("-electrodes" if args.masks == ["electrodes"] else ""))
    meta = {"run": str(args.run), "fill": args.fill, "n": len(ids), "seed": args.seed,
            "regions": {r: [data["channels"][i] for i in c] for r, c in regions(data["channels"]).items()}
            if "regions" in args.masks else None}
    Path(f"{stem}.json").write_text(json.dumps({**meta, "masks": out}, indent=1))
    torch.save({**meta, "ids": ids, "scores": scores}, f"{stem}.pt")
    print(f"saved {stem}.json")


if __name__ == "__main__":
    main()
