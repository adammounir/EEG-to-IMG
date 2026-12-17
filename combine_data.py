"""Combine two files of prepare_data.py (e.g. THINGS-EEG2 + Alljoined-1) into one file that train.py reads.

    python combine_data.py data/alljoined1_clip-vit-h.pt data/things-eeg2_clip-vit-h.pt --subjects2 0 1 2 \
        --out data/alljoined1+things3_clip-vit-h.pt

The test split is the first file's only, so train.py's test scores are those of the first dataset and compare with a
run trained on it alone (same images, same candidates); the second file adds train and val trials. Keeps the EEG
channels common to both files (names, case ignored, in the order of the first file). Image ids and subjects of the
second file come after those of the first. Drops the second file's trials on an image whose file name is also a test
image of the first (e.g. THINGS-EEG1 holds the THINGS-EEG2 test images). --subjects1 / --subjects2 keep some
subjects only (indexes into each file's `subjects`): train.py puts every trial on the GPU. Both files need the same
targets (e.g. CLIP ViT-H/14), sampling rate and number of time samples.
"""
import argparse
from pathlib import Path

import torch

from data import SPLITS, check_splits


def common_channels(a, b):
    """Names of a's channels that b also has (case ignored), in a's order."""
    if a is None or b is None:
        raise SystemExit("both files need their channel names (`channels`): make them again with prepare_data.py")
    lower_b = {c.lower() for c in b}
    return [c for c in a if c.lower() in lower_b]


def keep_trials(data, split, channels, subjects=None, drop_images=()):
    """X, stim, subject of one split: channels by name, some subjects, without the images of drop_images."""
    names = [c.lower() for c in data["channels"]]
    chans = [names.index(c.lower()) for c in channels]
    keep = torch.ones(len(data["stim"][split]), dtype=torch.bool)
    if subjects is not None:
        keep &= torch.isin(data["subject"][split], torch.tensor(subjects))
    if len(drop_images):
        keep &= ~torch.isin(data["stim"][split], torch.tensor(sorted(drop_images)))
    idx = keep.nonzero().squeeze(1)
    return data["X"][split][idx][:, chans], data["stim"][split][idx], data["subject"][split][idx]


def combine(first, second, subjects1=None, subjects2=None):
    """One dataset dict: train and val of both, test of first; second's image ids and subjects shifted after first's."""
    for key in ("sfreq",):
        if first["meta"].get(key) != second["meta"].get(key):
            raise SystemExit(f"meta {key} differs: {first['meta'].get(key)} vs {second['meta'].get(key)}")
    if first["meta"].get("target") != second["meta"].get("target"):
        raise SystemExit(f"targets differ: {first['meta'].get('target')} vs {second['meta'].get('target')}")
    if first["X"]["train"].shape[2] != second["X"]["train"].shape[2]:
        raise SystemExit("the files don't have the same number of time samples")
    if first["image_emb"].shape[1] != second["image_emb"].shape[1]:
        raise SystemExit("the targets don't have the same dimension")

    channels = common_channels(first["channels"], second["channels"])
    test_names = {Path(first["image_paths"][i]).name for i in first["stim"]["test"].unique().tolist()}
    leak = {i for i, p in enumerate(second["image_paths"]) if Path(p).name in test_names}
    n_images, n_subjects = len(first["image_emb"]), len(first["subjects"])

    out = {"X": {}, "stim": {}, "subject": {}}
    dropped = 0
    for split in SPLITS:
        X, stim, subject = keep_trials(first, split, channels, subjects1)
        if split != "test":
            X2, stim2, subject2 = keep_trials(second, split, channels, subjects2, leak)
            dropped += len(keep_trials(second, split, channels, subjects2)[1]) - len(stim2)
            X, stim, subject = torch.cat([X, X2]), torch.cat([stim, stim2 + n_images]), torch.cat([subject, subject2 + n_subjects])
        out["X"][split], out["stim"][split], out["subject"][split] = X, stim, subject
    out["image_emb"] = torch.cat([first["image_emb"], second["image_emb"]])
    out["image_paths"] = list(first["image_paths"]) + list(second["image_paths"])
    out["subjects"] = [f"{first['meta'].get('dataset', '1')}/{s}" for s in first["subjects"]] \
        + [f"{second['meta'].get('dataset', '2')}/{s}" for s in second["subjects"]]
    out["channels"] = channels
    out["meta"] = {**first["meta"], "dataset": f"{first['meta'].get('dataset')}+{second['meta'].get('dataset')}",
                   "combined": {"test_from": first["meta"].get("dataset"), "subjects1": subjects1,
                                "subjects2": subjects2, "dropped_trials": dropped}}
    check_splits(out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("first", type=Path, help="its test split is the combined file's test split")
    p.add_argument("second", type=Path, help="adds train and val trials")
    p.add_argument("--subjects1", nargs="+", type=int, default=None, help="subjects of the first file to keep (default all)")
    p.add_argument("--subjects2", nargs="+", type=int, default=None, help="subjects of the second file to keep (default all)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    load = lambda path: torch.load(path, mmap=True, weights_only=False)  # mmap: only the kept trials are read
    first, second = load(args.first), load(args.second)
    data = combine(first, second, args.subjects1, args.subjects2)
    print(f"{len(data['channels'])} common channels (of {len(first['channels'])} and {len(second['channels'])}), "
          f"{data['meta']['combined']['dropped_trials']} trials of the second file dropped (test images of the first)")
    for split in SPLITS:
        print(f"{split}: {len(data['stim'][split])} trials, {len(data['stim'][split].unique())} images, "
              f"X {tuple(data['X'][split].shape)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.out)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
