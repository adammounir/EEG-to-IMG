"""Score generated images against the seen ones with DINOv2-large, a model the pipeline doesn't use.

    python score.py --data data/things-eeg2_clip-vit-h.pt data/generated/things-eeg2_clip-vit-h-true-test \
        data/generated/things-eeg2_clip-vit-h-cnn-clip-seed0-sub0-avg-test

Each folder comes from generate.py (<image id>.png). Each generated image is compared, by cosine similarity of
DINOv2 embeddings, with the seen images of the same folder:
- two_way: share of the other seen images it is less similar to than to its own (2-way identification over all
  pairs, chance 0.5);
- top1 / top5: its own seen image is the most similar / among the 5 most similar (chance 1/n, 5/n);
- cos_own / cos_other: mean cosine with its own seen image / with the others.
Each score has a 95 % interval (<score>_ci) from resampling the images with replacement (bootstrap).
--judge inception uses Inception-v3 pool features instead of DINOv2 (for images decoded toward DINOv2, E7).
Folders are only comparable on the same images (same --n). Writes <folder>/scores.json (scores-inception.json).
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

DINO = "facebook/dinov2-large"


@torch.no_grad()
def dino_embeddings(images, model, processor, batch_size=32):
    """DINOv2 CLS embeddings (1024-d) of image files or PIL images."""
    out = []
    for i in range(0, len(images), batch_size):
        images_ = [im if isinstance(im, Image.Image) else Image.open(im).convert("RGB")
                   for im in images[i:i + batch_size]]
        pixels = processor(images=images_, return_tensors="pt").pixel_values.to(model.device)
        out.append(model(pixel_values=pixels).pooler_output.float().cpu())
    return torch.cat(out)


@torch.no_grad()
def inception_embeddings(images, model, transform, batch_size=32):
    """Inception-v3 pool features (2048-d) of image files or PIL images."""
    out = []
    for i in range(0, len(images), batch_size):
        batch = [im if isinstance(im, Image.Image) else Image.open(im).convert("RGB") for im in images[i:i + batch_size]]
        out.append(model(torch.stack([transform(im) for im in batch]).to(next(model.parameters()).device)).float().cpu())
    return torch.cat(out)


def two_way(pred, bank):
    """Per row: share of the other bank rows less similar to pred[i] than bank[i] is (2-way identification)."""
    sim = F.normalize(pred, dim=-1) @ F.normalize(bank, dim=-1).T
    rank = (sim > sim.diag()[:, None]).sum(1).float()  # 0 = its own image is the most similar
    return 1 - rank / (len(bank) - 1), rank


def bootstrap_ci(values, n_boot=2000, seed=0):
    """95 % interval of the mean of values, resampling them with replacement."""
    g = torch.Generator().manual_seed(seed)
    means = values.float()[torch.randint(len(values), (n_boot, len(values)), generator=g)].mean(1)
    return [means.quantile(0.025).item(), means.quantile(0.975).item()]


def score(gen, seen):
    """Rank each generated embedding among the seen ones; row i of both is the same image."""
    tw, rank = two_way(gen, seen)
    out = {}
    for name, per_image in (("two_way", tw), ("top1", (rank < 1).float()), ("top5", (rank < 5).float())):
        out[name], out[f"{name}_ci"] = per_image.mean().item(), bootstrap_ci(per_image)
    sim = F.normalize(gen, dim=-1) @ F.normalize(seen, dim=-1).T
    out["cos_own"] = sim.diag().mean().item()
    out["cos_other"] = sim[~torch.eye(len(sim), dtype=torch.bool)].mean().item()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path, help="folders written by generate.py")
    p.add_argument("--data", required=True, help="the file the images were generated from (for the seen images)")
    p.add_argument("--judge", default="dino", choices=["dino", "inception"])
    args = p.parse_args()

    paths = torch.load(args.data, mmap=True, weights_only=False)["image_paths"]  # mmap: don't read the EEG
    ids = {f: sorted(int(png.stem) for png in f.glob("*.png") if png.stem.isdigit()) for f in args.folders}
    if len({tuple(v) for v in ids.values()}) > 1:
        print("warning: the folders don't hold the same images, their scores aren't comparable")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.judge == "dino":
        from transformers import AutoImageProcessor, AutoModel

        processor = AutoImageProcessor.from_pretrained(DINO)
        model = AutoModel.from_pretrained(DINO).to(device).eval()
        embed = lambda images: dino_embeddings(images, model, processor)
    else:
        from torch import nn
        from torchvision.models import Inception_V3_Weights, inception_v3

        weights = Inception_V3_Weights.DEFAULT
        model = inception_v3(weights=weights)
        model.fc = nn.Identity()
        model = model.to(device).eval()
        embed = lambda images: inception_embeddings(images, model, weights.transforms())
    union = sorted({i for v in ids.values() for i in v})
    seen = dict(zip(union, embed([paths[i] for i in union])))

    for folder, stims in ids.items():
        gen = embed([folder / f"{i}.png" for i in stims])
        result = {**score(gen, torch.stack([seen[i] for i in stims])), "n": len(stims), "data": str(args.data),
                  "judge": args.judge}
        (folder / ("scores.json" if args.judge == "dino" else f"scores-{args.judge}.json")).write_text(json.dumps(result, indent=1))
        lo, hi = result["two_way_ci"]
        print(f"{folder.name}: n {len(stims)}  2-way {result['two_way']:.3f} [{lo:.3f}, {hi:.3f}]  top1 {result['top1']:.3f}"
              f"  top5 {result['top5']:.3f}  cos own {result['cos_own']:.3f} / other {result['cos_other']:.3f}")


if __name__ == "__main__":
    main()
