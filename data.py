"""The exported dataset is one dict saved with torch.save (see prepare_data.py):

    X[split]        float16 (n_trials, n_chans, n_times)
    stim[split]     int64 (n_trials,)  image id of each trial
    subject[split]  int64 (n_trials,)
    image_emb       float32 (n_images, dim)  DINOv2 vector of each image id (CLIP ViT-H/14 with --clip)
    image_paths     list of n_images file paths
    channels        list of n_chans EEG channel names, in the order of X (None if unknown)
    meta            dict
"""
import torch

SPLITS = ("train", "val", "test")


def load(path):
    return torch.load(path, weights_only=False)


def check_splits(data):
    """Raise if an image id is in two splits: splits must be by image."""
    ids = {s: set(data["stim"][s].tolist()) for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            if shared := ids[a] & ids[b]:
                raise ValueError(f"{len(shared)} images are in both {a} and {b}")


def only_subject(data, subject):
    """Keep the trials of one subject (an index into data['subjects'])."""
    out = {**data, "X": {}, "stim": {}, "subject": {}}
    for s in SPLITS:
        keep = data["subject"][s] == subject
        if not keep.any():
            raise ValueError(f"subject {subject} has no {s} trials")
        for k in ("X", "stim", "subject"):
            out[k][s] = data[k][s][keep]
    return out


def zscore_images(data):
    """Standardize each embedding dimension with train statistics (as NeuralBench does)."""
    train_targets = data["image_emb"][data["stim"]["train"]]
    mean, std = train_targets.mean(0), train_targets.std(0).clamp_min(1e-6)
    return (data["image_emb"] - mean) / std


def make_synthetic(n_images=400, repeats=4, n_subjects=2, n_chans=64, n_times=120, dim=1024,
                   latent=16, noise=2.0, seed=0):
    """Fake data with the same layout: each EEG trial is a noisy linear trace of its image."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n_images, latent, generator=g)
    image_emb = z @ torch.randn(latent, dim, generator=g) + 0.1 * torch.randn(n_images, dim, generator=g)
    spatial = torch.randn(latent, n_chans, generator=g)
    t = torch.linspace(0, 1, n_times)
    waves = torch.stack([torch.sin(2 * torch.pi * (k + 1) * t) for k in range(latent)])

    order = torch.randperm(n_images, generator=g)
    cut = [0, int(0.6 * n_images), int(0.8 * n_images), n_images]
    data = {"X": {}, "stim": {}, "subject": {}}
    for split, lo, hi in zip(SPLITS, cut[:-1], cut[1:]):
        stim = order[lo:hi].repeat(repeats * n_subjects)
        subject = torch.arange(n_subjects).repeat_interleave(repeats * (hi - lo))
        signal = torch.einsum("nl,lc,lt->nct", z[stim], spatial, waves)
        X = signal + noise * torch.randn(signal.shape, generator=g)
        data["X"][split] = X.half()
        data["stim"][split] = stim
        data["subject"][split] = subject
    data["image_emb"] = image_emb
    data["image_paths"] = [f"synthetic/{i}.jpg" for i in range(n_images)]
    data["meta"] = {"dataset": "synthetic", "sfreq": 120.0}
    return data
