"""Export the NeuralBench EEG image task to one file that train.py reads.

Run the NeuralBench steps first (see README), then:
    python prepare_data.py --out data/alljoined1_dinov2-large.pt
"""
import argparse
from pathlib import Path

import torch
from neuralbench import get_default_dataloaders

from data import SPLITS

DINO = {"large": "facebook/dinov2-large", "giant": "facebook/dinov2-giant"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="xu2024alljoined", help="xu2025alljoined for Alljoined-1.6M")
    parser.add_argument("--dino", default="large", choices=DINO)
    parser.add_argument("--out", type=Path, required=True)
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
    data["image_paths"] = paths
    data["subjects"] = subjects
    data["meta"] = {"dataset": args.dataset, "dino": DINO[args.dino], "sfreq": 120.0}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
