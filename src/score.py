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

--floor K adds the shuffled-EEG floor of each score (brain_share.py): the score of the folder's images when each
is paired with the seen image of another one, mean and SD over K random pairings with no image left in place. As
generate.py starts every image from the same noise, the image of another image's EEG *is* that image's generated
image: this is scoring generate.py --control shuffle (up to GPU rounding), without generating anything. For 2-way scores the floor
is near chance (0.5); for PixCorr, SSIM, EffNet-B and SwAV there is no chance level, so only the floor says how
much of the score any image of this generator would get.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

DINO = "facebook/dinov2-large"
SWAV = "https://dl.fbaipublicfiles.com/deepcluster/swav_800ep_pretrain.pth.tar"  # facebookresearch/swav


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


def derangements(n, k, seed=0):
    """k random permutations of range(n) with no fixed point (about 1 draw in e is one)."""
    if n < 2:
        raise SystemExit("a floor needs at least 2 images")
    g, out = torch.Generator().manual_seed(seed), []
    while len(out) < k:
        perm = torch.randperm(n, generator=g)
        if not (perm == torch.arange(n)).any():
            out.append(perm)
    return out


def shuffled_floor(metrics, n, k, seed=0):
    """Mean and SD over k derangements perm of metrics(perm) (a dict of scores of the images gen[perm])."""
    runs = [metrics(perm) for perm in derangements(n, k, seed)]
    out = {"n_perm": k}
    for key in runs[0]:
        values = torch.tensor([r[key] for r in runs])
        out[key], out[f"{key}_sd"] = values.mean().item(), (values.std().item() if k > 1 else 0.0)
    return out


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


def pixels(paths, size=425):
    """Images as (n, 3, size, size) tensors in [0, 1], as MindEye's evaluation (425 px)."""
    from torchvision.transforms.functional import resize, to_tensor

    return torch.stack([resize(to_tensor(Image.open(p).convert("RGB")), [size, size], antialias=True) for p in paths])


def ssim(a, b):
    """SSIM per image of grayscale versions of (n, 3, h, w) images in [0, 1], with MindEye's skimage settings."""
    from skimage.color import rgb2gray
    from skimage.metrics import structural_similarity

    gray = lambda x: rgb2gray(x.permute(1, 2, 0).numpy())
    return torch.tensor([structural_similarity(gray(x), gray(y), gaussian_weights=True, sigma=1.5,
                                               use_sample_covariance=False, data_range=1.0) for x, y in zip(a, b)])


def feature_models(device):
    """name -> (function of (n, 3, 425, 425) images in [0, 1] -> flat features) for MindEye's network metrics."""
    from torchvision import transforms as T
    from torchvision.models import (AlexNet_Weights, EfficientNet_B1_Weights, Inception_V3_Weights, alexnet,
                                    efficientnet_b1, inception_v3, resnet50)
    from torchvision.models.feature_extraction import create_feature_extractor
    from transformers import CLIPVisionModelWithProjection

    imagenet = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    nets = {}

    def add(name, model, node, prep):
        ext = create_feature_extractor(model, return_nodes=[node]).to(device).eval()
        nets[name] = lambda x: ext(prep(x).to(device))[node].flatten(1).float().cpu()

    alex = alexnet(weights=AlexNet_Weights.DEFAULT)
    alex_prep = T.Compose([T.Resize(256, antialias=True), T.CenterCrop(224), imagenet])
    add("alexnet2", alex, "features.4", alex_prep)
    add("alexnet5", alex, "features.11", alex_prep)
    add("inception", inception_v3(weights=Inception_V3_Weights.DEFAULT), "avgpool",
        T.Compose([T.Resize(342, antialias=True), T.CenterCrop(299), imagenet]))
    add("effnet", efficientnet_b1(weights=EfficientNet_B1_Weights.DEFAULT), "avgpool",
        T.Compose([T.Resize(255, antialias=True), T.CenterCrop(240), imagenet]))
    swav = resnet50()  # SwAV weights only (as the official hub entry point does), no downloaded code is run
    state = torch.hub.load_state_dict_from_url(SWAV, map_location="cpu", weights_only=True)
    missing = swav.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=False).missing_keys
    assert set(missing) <= {"fc.weight", "fc.bias"}, missing  # every backbone weight is loaded
    add("swav", swav, "avgpool", T.Compose([T.Resize(224, antialias=True), imagenet]))
    clip = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_prep = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC, antialias=True), T.CenterCrop(224),
                           T.Normalize([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758])])
    nets["clip"] = lambda x: clip(pixel_values=clip_prep(x).to(device)).image_embeds.float().cpu()
    return nets


@torch.no_grad()
def features(images, nets, batch_size=32):
    out = {k: [] for k in nets}
    for i in range(0, len(images), batch_size):
        for k, f in nets.items():
            out[k].append(f(images[i:i + batch_size]))
    return {k: torch.cat(v) for k, v in out.items()}


def benchmark(gen_px, seen_px, gen_feat, seen_feat, shifts=5):
    """MindEye's 8 metrics: PixCorr and SSIM (mean over images); AlexNet(2), AlexNet(5), Inception, CLIP: 2-way
    identification with Pearson correlation of features; EffNet-B and SwAV: mean correlation distance (lower is better).
    <metric>_chance: the same metric between each generated image and the seen image of another trial (shifts 1..5),
    the floor of the metrics without a theoretical chance level (2-way: 0.5)."""
    center = lambda t: t - t.mean(1, keepdim=True)
    pix = lambda g, t: F.cosine_similarity(center(g.flatten(1)), center(t.flatten(1))).mean().item()
    dist = lambda g, t: (1 - F.cosine_similarity(center(g), center(t))).mean().item()
    others = lambda f, g, t: sum(f(g, t.roll(k, 0)) for k in range(1, shifts + 1)) / shifts
    out = {"pixcorr": pix(gen_px, seen_px), "ssim": ssim(gen_px, seen_px).mean().item()}
    for k in ("alexnet2", "alexnet5", "inception", "clip"):
        out[k] = two_way(center(gen_feat[k]), center(seen_feat[k]))[0].mean().item()
    for k in ("effnet", "swav"):
        out[k] = dist(gen_feat[k], seen_feat[k])
    out |= {"pixcorr_chance": others(pix, gen_px, seen_px),
            "ssim_chance": others(lambda g, t: ssim(g, t).mean().item(), gen_px, seen_px),
            "effnet_chance": others(dist, gen_feat["effnet"], seen_feat["effnet"]),
            "swav_chance": others(dist, gen_feat["swav"], seen_feat["swav"])}
    return out


def run_benchmark(args, paths, ids):
    """Writes <folder>/benchmark.json for every folder."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = feature_models(device)
    union = sorted({i for v in ids.values() for i in v})
    seen_px = pixels([paths[i] for i in union])
    seen_feat = features(seen_px, nets)
    row = {i: n for n, i in enumerate(union)}
    for folder, stims in ids.items():
        idx = torch.tensor([row[i] for i in stims])
        gen_px = pixels([folder / f"{i}.png" for i in stims])
        gen_feat, own_feat = features(gen_px, nets), {k: v[idx] for k, v in seen_feat.items()}
        result = benchmark(gen_px, seen_px[idx], gen_feat, own_feat)
        if args.floor:
            result["floor"] = shuffled_floor(
                lambda perm: benchmark(gen_px[perm], seen_px[idx], {k: v[perm] for k, v in gen_feat.items()}, own_feat),
                len(stims), args.floor)
        result |= {"n": len(stims), "data": str(args.data)}
        (folder / "benchmark.json").write_text(json.dumps(result, indent=1))
        print(f"{folder.name}: " + "  ".join(f"{k} {v:.3f}" for k, v in result.items() if isinstance(v, float)), flush=True)
        if args.floor:
            print("  floor: " + "  ".join(f"{k} {v:.3f}" for k, v in result["floor"].items() if not k.endswith("_sd")
                                       and isinstance(v, float)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path, help="folders written by generate.py")
    p.add_argument("--data", required=True, help="the file the images were generated from (for the seen images)")
    p.add_argument("--judge", default="dino", choices=["dino", "inception"])
    p.add_argument("--benchmark", action="store_true", help="MindEye's 8 metrics instead (benchmark.json)")
    p.add_argument("--floor", type=int, default=0, metavar="K",
                   help="also the shuffled-EEG floor, over K random pairings (e.g. 100; 10 with --benchmark: SSIM is slow)")
    args = p.parse_args()

    paths = torch.load(args.data, mmap=True, weights_only=False)["image_paths"]  # mmap: don't read the EEG
    ids = {f: sorted(int(png.stem) for png in f.glob("*.png") if png.stem.isdigit()) for f in args.folders}
    if len({tuple(v) for v in ids.values()}) > 1:
        print("warning: the folders don't hold the same images, their scores aren't comparable")
    if args.benchmark:
        return run_benchmark(args, paths, ids)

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
        own = torch.stack([seen[i] for i in stims])
        result = {**score(gen, own), "n": len(stims), "data": str(args.data), "judge": args.judge}
        if args.floor:
            result["floor"] = shuffled_floor(lambda perm: {"two_way": two_way(gen[perm], own)[0].mean().item()},
                                             len(stims), args.floor)
        (folder / ("scores.json" if args.judge == "dino" else f"scores-{args.judge}.json")).write_text(json.dumps(result, indent=1))
        lo, hi = result["two_way_ci"]
        print(f"{folder.name}: n {len(stims)}  2-way {result['two_way']:.3f} [{lo:.3f}, {hi:.3f}]  top1 {result['top1']:.3f}"
              f"  top5 {result['top5']:.3f}  cos own {result['cos_own']:.3f} / other {result['cos_other']:.3f}")
        if args.floor:
            print(f"  floor 2-way {result['floor']['two_way']:.3f} ± {result['floor']['two_way_sd']:.3f}")


if __name__ == "__main__":
    main()
