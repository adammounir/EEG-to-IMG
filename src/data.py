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
    return torch.load(path, mmap=True, weights_only=False)  # mmap: the file stays on disk until read (data larger than RAM)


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


def select_inputs(data, channels=None, window=None):
    """Keep some EEG channels (names, case ignored, in the given order) and a window (start, end) in s from onset."""
    if channels is None and window is None:
        return data
    chans, times = slice(None), slice(None)
    out = dict(data)
    if channels is not None:
        names = [n.lower() for n in data.get("channels") or []]
        if missing := [c for c in channels if c.lower() not in names]:
            raise ValueError(f"channels not in this file: {missing}")
        chans = [names.index(c.lower()) for c in channels]
        out["channels"] = [data["channels"][i] for i in chans]
    if window is not None:
        sfreq = data["meta"]["sfreq"]
        times = slice(round(window[0] * sfreq), round(window[1] * sfreq))
    out["X"] = {s: x[:, chans, times] for s, x in data["X"].items()}
    return out


def subtract_subject_mean(data):
    """Remove each subject's mean response (electrode x time, over its train trials) from all its trials.

    The mean over all images is the response to "an image appeared": the same for every image, different per subject.
    """
    out = {**data, "X": {s: x.clone() for s, x in data["X"].items()}}
    for subject in torch.cat([data["subject"][s] for s in SPLITS]).unique():
        train = data["X"]["train"][data["subject"]["train"] == subject]
        if not len(train):
            raise ValueError(f"subject {subject} has no train trials to compute its mean")
        mean = sum(x.float().sum(0) for x in train.split(4096)) / len(train)
        for s in SPLITS:
            keep = data["subject"][s] == subject
            out["X"][s][keep] = (data["X"][s][keep].float() - mean).to(data["X"][s].dtype)
    return out


def hold_out_subject(data, subject):
    """Train and validate on the other subjects; test on this one only (an unseen person)."""
    out = {**data, "X": {}, "stim": {}, "subject": {}}
    for s in SPLITS:
        keep = (data["subject"][s] == subject) if s == "test" else (data["subject"][s] != subject)
        for k in ("X", "stim", "subject"):
            out[k][s] = data[k][s][keep]
    return out


def euclidean_align(data, copy=True):
    """Euclidean alignment (He & Wu 2019): whiten each subject's trials so its mean train-trial covariance is identity."""
    out = {**data, "X": {s: x.clone() if copy else x for s, x in data["X"].items()}}
    for subject in torch.cat([data["subject"][s] for s in SPLITS]).unique():
        train = data["X"]["train"][data["subject"]["train"] == subject]
        if not len(train):
            raise ValueError(f"subject {subject} has no train trials to align with")
        R = sum(torch.einsum("nct,ndt->cd", x, x) for x in train.float().split(1024)) / (len(train) * train.shape[-1])
        vals, vecs = torch.linalg.eigh(R)
        W = vecs @ torch.diag(vals.clamp_min(1e-6 * vals.max()).rsqrt()) @ vecs.T  # R^(-1/2)
        for s in SPLITS:
            keep = data["subject"][s] == subject
            out["X"][s][keep] = torch.einsum("cd,ndt->nct", W, out["X"][s][keep].float()).to(data["X"][s].dtype)
    return out


def zscore_stats(data):
    """Per-dimension mean and std of the train targets (one row per train trial)."""
    train_targets = data["image_emb"][data["stim"]["train"]]
    return train_targets.mean(0), train_targets.std(0).clamp_min(1e-6)


def zscore_images(data):
    """Standardize each embedding dimension with train statistics (as NeuralBench does)."""
    mean, std = zscore_stats(data)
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
