"""Export the NeuralBench EEG image task to one file that train.py reads.

Run the NeuralBench steps first (see README), then:
    python prepare_data.py --out data/alljoined1_dinov2-large.pt
    python prepare_data.py --dataset gifford2022 --clip --out data/things-eeg2_clip-vit-h.pt

The file also holds the EEG channel names (`channels`), in the order of X. See data.py for the format.
"""
import argparse
from pathlib import Path

import torch
from neuralbench import get_default_dataloaders

from data import SPLITS, check_splits

DINO = {"large": "facebook/dinov2-large", "giant": "facebook/dinov2-giant"}
CLIP = ("h94/IP-Adapter", "models/image_encoder")  # the CLIP ViT-H/14 that ip-adapter_sdxl_vit-h expects


@torch.no_grad()
def clip_embeddings(paths, batch_size=64):
    """CLIP ViT-H/14 image embeddings (1024-d), computed as IP-Adapter does."""
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = CLIPVisionModelWithProjection.from_pretrained(CLIP[0], subfolder=CLIP[1], dtype=dtype).to(device)
    processor = CLIPImageProcessor()  # 224 px and CLIP mean/std, as diffusers' IP-Adapter pipelines
    out = []
    for i in range(0, len(paths), batch_size):
        images = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
        pixels = processor(images=images, return_tensors="pt").pixel_values.to(device, dtype)
        out.append(model(pixel_values=pixels).image_embeds.float().cpu())
    return torch.cat(out)


def channel_names(loader):
    """EEG channel names in the order of X's channel axis, or None if NeuralBench doesn't expose them."""
    slots = getattr(loader.dataset.extractors.get("neuro"), "_channels", None)
    return sorted(slots, key=slots.get) if slots else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="xu2024alljoined", help="xu2025alljoined for Alljoined-1.6M")
    parser.add_argument("--dino", default="large", choices=DINO)
    parser.add_argument("--clip", action="store_true", help="CLIP ViT-H/14 targets (for IP-Adapter) instead of DINOv2")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1,
                        help="EEG recordings processed in parallel; one took ~7 GB of RAM (THINGS-EEG2), so 6 fit in the 50 GB cap")
    args = parser.parse_args()

    overrides = {
        "neuro.infra.cluster": None,  # extract in this process, no SLURM
        "target.infra.cluster": None,
        "target.model_name": DINO[args.dino],
        "train_shuffle": False,
        "batch_size": 256,
        "num_workers": 0,
        "pin_memory": False,
    }
    if args.workers > 1:  # several recordings at once, each with 2 MNE filter processes instead of all cores
        overrides.update({"neuro.infra.cluster": "processpool", "neuro.infra.max_jobs": args.workers,
                          "neuro.mne_cpus": 2})
    loaders = get_default_dataloaders("eeg", "image", dataset=args.dataset, **overrides)

    raw = {}
    for split in SPLITS:
        X, y, nb_stim = [], [], []
        for batch in loaders[split]:
            X.append(batch.data["neuro"].half())
            y.append(batch.data["target"].float())
            nb_stim.append(batch.data["stimulus_id"].reshape(-1).long())
        triggers = loaders[split].dataset.triggers
        raw[split] = {
            "X": torch.cat(X), "y": torch.cat(y), "nb_stim": torch.cat(nb_stim),
            "paths": list(triggers["filepath"]), "subjects": list(triggers["subject"]),
        }
        if len(raw[split]["paths"]) != len(raw[split]["X"]):
            raise RuntimeError(f"{split}: {len(raw[split]['X'])} trials but {len(raw[split]['paths'])} triggers")

    paths = sorted({p for r in raw.values() for p in r["paths"]})
    subjects = sorted({s for r in raw.values() for s in r["subjects"]})
    path_id = {p: i for i, p in enumerate(paths)}
    subject_id = {s: i for i, s in enumerate(subjects)}

    data = {"X": {}, "stim": {}, "subject": {}}
    emb_sum = torch.zeros(len(paths), raw["train"]["y"].shape[1])
    emb_count = torch.zeros(len(paths))
    for split, r in raw.items():
        stim = torch.tensor([path_id[p] for p in r["paths"]])
        # Same image <-> same NeuralBench stimulus id, otherwise triggers and trials are misaligned.
        pairs = torch.stack([stim, r["nb_stim"]], 1).unique(dim=0)
        if len(pairs) != len(stim.unique()) or len(pairs) != len(r["nb_stim"].unique()):
            raise RuntimeError(f"{split}: trigger file paths do not line up with the stimulus ids")
        data["X"][split] = r["X"]
        data["stim"][split] = stim
        data["subject"][split] = torch.tensor([subject_id[s] for s in r["subjects"]])
        emb_sum.index_add_(0, stim, r["y"])
        emb_count += torch.bincount(stim, minlength=len(paths))
        print(f"{split}: {len(stim)} trials, {len(stim.unique())} images, X {tuple(r['X'].shape)}")

    data["image_emb"] = emb_sum / emb_count.unsqueeze(1)
    if args.clip:
        data["image_emb"] = clip_embeddings(paths)
    data["image_paths"] = paths
    data["subjects"] = subjects
    data["channels"] = channel_names(loaders["train"])
    if data["channels"] is not None and len(data["channels"]) != data["X"]["train"].shape[1]:
        print(f"warning: {len(data['channels'])} channel names for {data['X']['train'].shape[1]} channels, not saved")
        data["channels"] = None
    print("channels:", data["channels"])
    target = "/".join(CLIP) if args.clip else DINO[args.dino]
    data["meta"] = {"dataset": args.dataset, "target": target, "sfreq": 120.0}
    check_splits(data)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
