"""Generate images from CLIP ViT-H/14 image embeddings with frozen SDXL-Turbo + IP-Adapter.

    python generate.py --data data/alljoined1_clip-vit-h.pt --n 32                     # true embeddings
    python generate.py --data data/alljoined1_clip-vit-h.pt --n 32 --run runs/alljoined1_clip-vit-h/cnn-clip-seed0

Without --run, from the true embeddings of the seen images (the best case). With --run, from the EEG
predictions of a training run (made with `train.py --save-preds`, test split only): by default the first
test trial of each image, with --average the mean of all its test trials. Needs a file made with
`prepare_data.py --clip`. Every image starts from the same noise (--seed), so differences between
images come from the embedding only. Writes <out>/<image id>.png and <out>/grid.jpg (seen | generated).

Controls, for brain_share.py: --control shuffle gives each image the embedding of another image of the same
list (the EEG of the wrong image with --run), so it measures the score of an image unrelated to the seen one;
--control mean gives every image the mean training embedding (what the decoder knows without any EEG).
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import center_crop, resize, to_tensor
from torchvision.utils import make_grid, save_image

import torch.nn.functional as F

from data import load, only_subject, zscore_images, zscore_stats


def load_pipeline(scale, device):
    """SDXL-Turbo with the ViT-H IP-Adapter; no image encoder, we pass embeddings."""
    from diffusers import AutoPipelineForText2Image
    from diffusers.utils import logging

    logging.set_verbosity_error()  # silences the float32 VAE warning printed twice per image

    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16").to(device)
    pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models",
                         weight_name="ip-adapter_sdxl_vit-h.safetensors", image_encoder_folder=None)
    pipe.set_ip_adapter_scale(scale)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def to_clip_space(pred, data, zscored=True):
    """Predictions to raw CLIP embeddings with the mean norm of the true ones.

    The CLIP and cosine losses only fix the direction of a prediction, so its norm is set here: first to
    the mean norm of the z-scored train targets, to undo the z-scoring, then to the mean raw norm.
    """
    train = data["image_emb"][data["stim"]["train"]]
    if zscored:
        mean, std = zscore_stats(data)
        z_norm = ((train - mean) / std).norm(dim=1).mean()
        pred = pred / pred.norm(dim=1, keepdim=True) * z_norm * std + mean
    return pred / pred.norm(dim=1, keepdim=True) * train.norm(dim=1).mean()


def snap(pred, data, k, zscored=True, out_emb=None):
    """Mean raw CLIP embedding of the k training images nearest to each prediction, in the space the encoder learned
    (data["image_emb"], e.g. DINOv2 for a run trained with --targets; out_emb: the CLIP embeddings to average then)."""
    train_ids = data["stim"]["train"].unique()
    bank = (zscore_images(data) if zscored else data["image_emb"])[train_ids]
    top = (F.normalize(pred, dim=-1) @ F.normalize(bank, dim=-1).T).topk(k, dim=1).indices
    return (data["image_emb"] if out_emb is None else out_emb)[train_ids][top].mean(1)


def snap_raw(emb, data, k):
    """Mean raw CLIP embedding of the k training images nearest to raw embeddings (cosine around the mean image)."""
    bank = data["image_emb"][data["stim"]["train"].unique()]
    mean = bank.mean(0)
    top = (F.normalize(emb - mean, dim=-1) @ F.normalize(bank - mean, dim=-1).T).topk(k, dim=1).indices
    return bank[top].mean(1)


def eeg_embeddings(run, data_path, data, average, k=0, subject=None):
    """{image id: CLIP embedding} from a run's test predictions (train.py --save-preds); k > 0: snap() them.

    subject: keep the trials of this subject only (a run trained on all subjects, compared with per-subject runs).
    """
    result = json.loads((run / "metrics.json").read_text())
    own = result["args"].get("targets")  # the embeddings the encoder predicts, if not data_path's CLIP ones
    if Path(result["args"]["data"]).stem != Path(data_path).stem:
        own = result["args"]["data"]  # e.g. a DINOv2 file of the same images and trials
        other = torch.load(own, mmap=True, weights_only=False)
        if other["image_paths"] != data["image_paths"] or not torch.equal(other["stim"]["test"], data["stim"]["test"]):
            raise SystemExit(f"{run} was trained on {own}, whose images differ from {data_path}")
    if not (run / "test_preds.pt").exists():
        raise SystemExit(f"no {run / 'test_preds.pt'}: train with --save-preds")
    preds = torch.load(run / "test_preds.pt")
    pred, stim = preds["pred"].float(), preds["stim"]
    if subject is not None:
        keep = preds["subject"] == subject
        if not keep.any():
            raise SystemExit(f"{run} has no test trials of subject {subject}")
        pred, stim = pred[keep], stim[keep]
    if result["subject"] is not None:  # the run z-scored with this subject's train trials
        data = only_subject(data, result["subject"])
    ids, inverse = stim.unique(return_inverse=True)
    if average:  # all repeats and subjects of the image
        total = torch.zeros(len(ids), pred.shape[1]).index_add_(0, inverse, pred)
        pred = total / torch.bincount(inverse).unsqueeze(1)
    else:
        first = torch.full((len(ids),), len(stim)).scatter_reduce(0, inverse, torch.arange(len(stim)), "amin")
        pred = pred[first]
    zscored = not result["args"]["no_zscore"]
    if own:  # the encoder predicts other embeddings (e.g. DINOv2): neighbours are found there, CLIP ones averaged
        if not k:
            raise SystemExit(f"{run} predicts the embeddings of {own}, not CLIP: use --snap K")
        found = {**data, "image_emb": torch.load(own, mmap=True, weights_only=False)["image_emb"]}
        return dict(zip(ids.tolist(), to_clip_space(snap(pred, found, k, zscored, data["image_emb"]), data, zscored=False)))
    if k:
        return dict(zip(ids.tolist(), to_clip_space(snap(pred, data, k, zscored), data, zscored=False)))
    return dict(zip(ids.tolist(), to_clip_space(pred, data, zscored)))


def shuffled(embs, ids, seed=0):
    """Control: each image gets the embedding of another image of ids (a random permutation with no fixed point)."""
    if len(ids) < 2:
        raise SystemExit("--control shuffle needs at least 2 images")
    g = torch.Generator().manual_seed(seed)
    while True:  # about 1 draw in e is a derangement
        perm = torch.randperm(len(ids), generator=g)
        if not (perm == torch.arange(len(ids))).any():
            return {i: embs[j] for i, j in zip(ids.tolist(), ids[perm].tolist())}


def mean_embedding(data):
    """Control: the mean raw CLIP embedding of the training images, with the mean norm (the same for every image)."""
    train = data["image_emb"][data["stim"]["train"].unique()]
    return train.mean(0) / train.mean(0).norm() * train.norm(dim=1).mean()


@torch.no_grad()
def generate(pipe, emb, seed, steps):
    """One image from one embedding (1024,), always from the same starting noise."""
    # One call per image: diffusers gives every prompt of a batch all the embeddings of the batch.
    embeds = emb[None, None].to(pipe.device, torch.float16)  # (1 prompt, 1 image, dim)
    return pipe(prompt="", ip_adapter_image_embeds=[embeds], num_inference_steps=steps, guidance_scale=0.0,
                generator=torch.Generator(pipe.device).manual_seed(seed)).images[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="file from prepare_data.py --clip")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--n", type=int, default=None, help="first n images of the split (default all)")
    p.add_argument("--scale", type=float, default=1.0, help="IP-Adapter scale")
    p.add_argument("--steps", type=int, default=1, help="SDXL-Turbo works in 1 to 4 steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run", type=Path, default=None, help="run folder: generate from its EEG test predictions")
    p.add_argument("--average", action="store_true", help="with --run: average all test trials of an image")
    p.add_argument("--subject", type=int, default=None,
                   help="with --run: the test trials of this subject only (for a run trained on all subjects)")
    p.add_argument("--embeddings", type=Path, default=None,
                   help="with --run: a refine.py output (<run>/refined-<method>.pt) to generate from instead")
    p.add_argument("--snap", type=int, default=0, metavar="K",
                   help="with --run: replace each prediction by the mean CLIP embedding of its K nearest training images")
    p.add_argument("--control", default=None, choices=["shuffle", "mean"],
                   help="shuffle: each image gets the embedding of another image (EEG with --run, else true); "
                        "mean: every image gets the mean training embedding, no --run")
    p.add_argument("--shuffle-seed", type=int, default=0, help="with --control shuffle: the permutation")
    p.add_argument("--out", type=Path, default=None,
                   help="default data/generated/<data file name>-<true, mean or run name>[-shuffle]-<split>")
    args = p.parse_args()
    if args.run and args.split != "test" and not args.embeddings:
        raise SystemExit("--run: predictions are saved for the test split only")
    if args.control == "mean" and (args.run or args.embeddings):
        raise SystemExit("--control mean uses no predictions: leave out --run and --embeddings")

    data = load(args.data)
    if "IP-Adapter" not in data.get("meta", {}).get("target", ""):
        raise SystemExit(f"{args.data} has no CLIP ViT-H/14 targets: make it with prepare_data.py --clip")
    source = "true" if args.run is None else args.run.name + ("-avg" if args.average else "") + (f"-snap{args.snap}" if args.snap else "") + (f"-sub{args.subject}" if args.subject is not None else "") \
        + (f"-{args.embeddings.stem}" if args.embeddings else "")
    if args.control == "mean":
        source = "mean"
    elif args.control == "shuffle":
        source += "-shuffle" + (str(args.shuffle_seed) if args.shuffle_seed else "")
    out = args.out or Path("data/generated") / f"{Path(args.data).stem}-{source}-{args.split}"
    embs = eeg_embeddings(args.run, args.data, data, args.average, args.snap, args.subject) if args.run else data["image_emb"]
    if args.embeddings:
        refined = torch.load(args.embeddings)
        emb = refined["emb"]
        if args.snap:  # snap the refined embeddings (raw space) to real training-image embeddings
            emb = to_clip_space(snap_raw(emb, data, args.snap), data, zscored=False)
        embs = dict(zip(refined["ids"].tolist(), emb))
    out.mkdir(parents=True, exist_ok=True)

    ids = data["stim"][args.split].unique()[:args.n]
    if args.embeddings:  # the images the refined file covers (e.g. held-out validation images)
        ids = torch.tensor(sorted(embs))[:args.n]
    if args.control == "shuffle":  # among the images generated, so the score compares the same images
        embs = shuffled(embs, ids, args.shuffle_seed)
    elif args.control == "mean":
        embs = dict.fromkeys(ids.tolist(), mean_embedding(data))
    pipe = load_pipeline(args.scale, "cuda")
    pairs = []
    for i, stim in enumerate(ids.tolist(), 1):
        image = generate(pipe, embs[stim], args.seed, args.steps)
        image.save(out / f"{stim}.png")
        seen = Image.open(data["image_paths"][stim]).convert("RGB")
        pairs += [to_tensor(center_crop(resize(im, 256), 256)) for im in (seen, image)]
        if i % 8 == 0 or i == len(ids):
            print(f"{i}/{len(ids)} images")

    save_image(make_grid(pairs[:64], nrow=8, padding=4), out / "grid.jpg")  # 32 pairs: seen, generated
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
