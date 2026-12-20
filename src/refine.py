"""Learn a correction of EEG-predicted CLIP embeddings on THINGS-EEG2, then apply it to THINGS-EEG2 test and Alljoined.

    python refine.py --things-runs runs/things-eeg2_clip-vit-h/cnn-clip-seed0-sub{0..9} \
        --alljoined-runs runs/alljoined-clip-sel-e/cnn-clip-seed{0,1,2}

Training pairs: each THINGS run's encoder predicts its subject's validation trials (images it never trained on; they
only chose the epoch), averaged per image and put in raw CLIP space as generate.py does; the target is the image's true
CLIP embedding. Pairs of all runs are pooled; 10 % of the images are held out to stop training. Three refiners, all
from raw CLIP space to raw CLIP space (shared by both datasets, so a refiner learned on THINGS applies to Alljoined
unchanged):
- ridge: linear map, ridge penalty chosen on the held-out images;
- mlp: residual MLP, loss = MSE to the true embedding + contrastive term (keeps images apart);
- prior: conditional diffusion model (as DALL-E 2 / MindEye) that samples a plausible embedding given the EEG one,
  instead of predicting the mean of the plausible ones; trained with the EEG dropped 10 % of the time, sampled with
  classifier-free guidance w = 1, 3, 6 (w > 1 pushes the sample away from the unconditional one, toward the EEG);
- mlp-mse: the MLP without the contrastive term (pure regression, realistic but closer to the mean).
For method selection without touching the test set, the held-out validation images of the first THINGS run are also
refined and saved (<run>/refined-<method>-val.pt): generate and score them before reading any test image score.
Writes <run>/refined-<method>.pt ({ids, emb}) for every run, for `generate.py --embeddings`, and refine-<method>.pt.
refine-report.json: CLIP-space scores of every method (and of the true embeddings, method "true"), with cos_mean and
cos_nn (cosine with the mean and the nearest training-image embedding) to show how real the embeddings look.
"""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from data import only_subject
from generate import to_clip_space
from metrics import average_repeats
from models import build_model
from score import two_way


@torch.no_grad()
def run_embeddings(run, data, split, device):
    """(image ids, raw CLIP embeddings) predicted by a run's encoder for one split, averaged per image."""
    result = json.loads((run / "metrics.json").read_text())
    if any(result["args"].get(k) for k in ("align", "channels", "window", "demean", "subject_layer")):
        raise ValueError(f"{run}: inputs were aligned or selected in training; run_embeddings uses the raw inputs")
    sub = data if result["subject"] is None else only_subject(data, result["subject"])
    X, stim = sub["X"][split], sub["stim"][split]
    model = build_model(result["encoder"], X.shape[1], X.shape[2], data["image_emb"].shape[1])
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
    model.to(device).eval()
    pred = torch.cat([model(X[i:i + 256].float().to(device)).float().cpu() for i in range(0, len(X), 256)])
    avg, ids, _ = average_repeats(pred, stim, torch.zeros_like(stim))  # all trials of an image, all subjects
    return ids, to_clip_space(avg, sub, not result["args"]["no_zscore"])


class Residual(nn.Module):
    """x + MLP(x), the MLP refiner and the diffusion prior's denoiser both use it."""

    def __init__(self, dim_in, dim_out, width=2048, depth=2, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(dim_in, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                                  nn.Dropout(dropout), nn.Linear(width, width))
                                    for _ in range(depth))
        self.out = nn.Linear(width, dim_out)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


class Refiner(nn.Module):
    """Normalises inputs and targets with the training-image statistics, then corrects the input with an MLP."""

    def __init__(self, mean, std, **arch):  # arch: width, depth, dropout of Residual
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.mlp = Residual(len(mean), len(mean), **arch)

    def forward(self, x):  # x, output: raw CLIP space
        z = (x - self.mean) / self.std
        return (z + self.mlp(z)) * self.std + self.mean


def contrastive(a, b, temperature=0.05):
    """InfoNCE between rows of a and b (row i matches row i)."""
    logits = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T / temperature
    return F.cross_entropy(logits, torch.arange(len(a), device=a.device))


def train_mlp(x, y, x_val, y_val, mean, std, device, epochs=200, patience=20, contrastive_weight=1.0, net=None, lr=3e-4,
              temperature=0.05, **arch):
    """Residual MLP refiner, stopped on the held-out images (MSE in normalised space + contrastive); net: fine-tune it."""
    net = (Refiner(mean, std, **arch) if net is None else net).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    x, y, x_val, y_val = (t.to(device) for t in (x, y, x_val, y_val))
    loss_fn = lambda out, tgt: (F.mse_loss((out - net.mean) / net.std, (tgt - net.mean) / net.std)
                                + contrastive_weight * contrastive(out, tgt, temperature))
    best, best_state, wait = math.inf, None, 0
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(x), device=device).split(256):
            loss = loss_fn(net(x[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            val = loss_fn(net(x_val), y_val).item()
        if val < best:
            best, best_state, wait = val, {k: v.clone() for k, v in net.state_dict().items()}, 0
        elif (wait := wait + 1) >= patience:
            break
    net.load_state_dict(best_state)
    return net.eval()


def fit_ridge(x, y, x_val, y_val, mean, std):
    """Linear map in normalised space, penalty chosen on the held-out images (MSE)."""
    norm = lambda t: (t - mean) / std
    A = F.pad(norm(x), (0, 1), value=1.0)
    best = None
    for lam in (0.01, 0.1, 1, 10, 100, 1000, 10000):
        W = torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1]), A.T @ norm(y))
        err = F.mse_loss(F.pad(norm(x_val), (0, 1), value=1.0) @ W, norm(y_val)).item()
        if best is None or err < best[0]:
            best = (err, lam, W)
    W = best[2]
    return lambda t: (F.pad(norm(t), (0, 1), value=1.0) @ W) * std + mean


class Prior(nn.Module):
    """Conditional diffusion over normalised CLIP embeddings: the denoiser predicts the clean embedding (as DALL-E 2)."""

    def __init__(self, mean, std, steps=1000):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        t = torch.linspace(0, 1, steps + 1)
        abar = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2  # cosine schedule
        self.register_buffer("abar", (abar / abar[0])[1:].clamp(1e-5, 1))
        self.net = Residual(2 * len(mean) + 128, len(mean), depth=4, dropout=0.0)

    def denoise(self, y_t, x, t):
        freqs = torch.exp(-math.log(1e4) * torch.arange(64, device=t.device) / 64)
        emb = torch.cat([torch.sin(t[:, None] * freqs), torch.cos(t[:, None] * freqs)], 1)
        return self.net(torch.cat([y_t, x, emb], 1))

    def loss(self, x, y, p_uncond=0.1):
        x, y = (x - self.mean) / self.std, (y - self.mean) / self.std
        x = torch.where(torch.rand(len(x), 1, device=x.device) < p_uncond, torch.zeros_like(x), x)  # 0 = no EEG
        t = torch.randint(len(self.abar), (len(y),), device=y.device)
        a = self.abar[t][:, None]
        y_t = a.sqrt() * y + (1 - a).sqrt() * torch.randn_like(y)
        return F.mse_loss(self.denoise(y_t, x, t.float()), y)

    @torch.no_grad()
    def sample(self, x, n_steps=50, seed=0, guidance=1.0):
        """Deterministic DDIM from a fixed starting noise, classifier-free guidance; x and output in raw CLIP space."""
        x = (x - self.mean) / self.std
        g = torch.Generator(device=x.device).manual_seed(seed)
        y = torch.randn(x.shape, generator=g, device=x.device)
        ts = torch.linspace(len(self.abar) - 1, 0, n_steps).long()
        for i, t in enumerate(ts):
            a = self.abar[t]
            tt = torch.full((len(x),), float(t), device=x.device)
            y0 = self.denoise(y, x, tt)
            if guidance != 1.0:
                y0_free = self.denoise(y, torch.zeros_like(x), tt)
                y0 = y0_free + guidance * (y0 - y0_free)
            eps = (y - a.sqrt() * y0) / (1 - a).sqrt()
            a_next = self.abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=x.device)
            y = a_next.sqrt() * y0 + (1 - a_next).sqrt() * eps
        return y * self.std + self.mean


def train_prior(x, y, x_val, y_val, mean, std, device, epochs=400, patience=40):
    """Diffusion prior, stopped on the held-out images' denoising loss (averaged over 4 noise draws)."""
    prior = Prior(mean, std).to(device)
    opt = torch.optim.AdamW(prior.parameters(), lr=1e-4, weight_decay=0.01)
    x, y, x_val, y_val = (t.to(device) for t in (x, y, x_val, y_val))
    best, best_state, wait = math.inf, None, 0
    for _ in range(epochs):
        prior.train()
        for idx in torch.randperm(len(x), device=device).split(512):
            loss = prior.loss(x[idx], y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        prior.eval()
        with torch.no_grad():
            torch.manual_seed(0)
            val = sum(prior.loss(x_val, y_val).item() for _ in range(4)) / 4
        if val < best:
            best, best_state, wait = val, {k: v.clone() for k, v in prior.state_dict().items()}, 0
        elif (wait := wait + 1) >= patience:
            break
    prior.load_state_dict(best_state)
    return prior.eval()


def describe(name, emb, true, bank=None):
    """CLIP-space agreement of refined embeddings with the true ones, as in the earlier checks.

    bank (training-image embeddings): also how real the embeddings look, cosine with the mean training image (cos_mean)
    and with the nearest training image (cos_nn).
    """
    tw, rank = two_way(emb, true)
    sim = F.normalize(emb, dim=-1) @ F.normalize(true, dim=-1).T
    off = ~torch.eye(len(sim), dtype=torch.bool)
    out = {"method": name, "two_way": tw.mean().item(), "top1": (rank < 1).float().mean().item(),
           "top5": (rank < 5).float().mean().item(), "cos_own": sim.diag().mean().item(),
           "cos_other": sim[off].mean().item()}
    if bank is not None:
        out["cos_mean"] = F.cosine_similarity(emb, bank.mean(0, keepdim=True)).mean().item()
        out["cos_nn"] = (F.normalize(emb, dim=-1) @ F.normalize(bank, dim=-1).T).max(1).values.mean().item()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--things-data", default="data/things-eeg2_clip-vit-h.pt")
    p.add_argument("--alljoined-data", default="data/alljoined1_clip-vit-h.pt")
    p.add_argument("--things-runs", nargs="+", type=Path, required=True)
    p.add_argument("--alljoined-runs", nargs="*", type=Path, default=[])
    p.add_argument("--methods", nargs="+", default=["ridge", "mlp", "mlp-mse", "prior"], choices=["ridge", "mlp", "mlp-mse", "prior"])
    p.add_argument("--out", type=Path, default=Path("runs/refine"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    things = torch.load(args.things_data, mmap=True, weights_only=False)
    xs, ys, ids_all, test = [], [], [], {}
    for run in args.things_runs:
        ids, emb = run_embeddings(run, things, "val", device)
        xs.append(emb); ys.append(things["image_emb"][ids]); ids_all.append(ids)
        test[run] = run_embeddings(run, things, "test", device)
        print(f"{run}: {len(ids)} validation images", flush=True)
    x, y, ids = torch.cat(xs), torch.cat(ys), torch.cat(ids_all)
    images = ids.unique()
    held = images[torch.randperm(len(images))[: len(images) // 10]]
    is_val = torch.isin(ids, held)  # held-out images, whatever the subject
    train_imgs = things["image_emb"][things["stim"]["train"].unique()]
    mean, std = train_imgs.mean(0), train_imgs.std(0).clamp_min(1e-6)
    print(f"{int((~is_val).sum())} training pairs, {int(is_val.sum())} held-out pairs", flush=True)

    refiners = {"none": lambda t: t}
    if "ridge" in args.methods:
        refiners["ridge"] = fit_ridge(x[~is_val], y[~is_val], x[is_val], y[is_val], mean, std)
    if "mlp" in args.methods:
        net = train_mlp(x[~is_val], y[~is_val], x[is_val], y[is_val], mean, std, device)
        torch.save(net.state_dict(), args.out / "refine-mlp.pt")
        refiners["mlp"] = lambda t: net(t.to(device)).cpu()
    if "mlp-mse" in args.methods:
        net_mse = train_mlp(x[~is_val], y[~is_val], x[is_val], y[is_val], mean, std, device, contrastive_weight=0.0)
        refiners["mlp-mse"] = lambda t: net_mse(t.to(device)).cpu()
    if "prior" in args.methods:
        prior = train_prior(x[~is_val], y[~is_val], x[is_val], y[is_val], mean, std, device)
        torch.save(prior.state_dict(), args.out / "refine-prior.pt")
        for w in (1, 3, 6):
            refiners[f"prior-w{w}"] = lambda t, w=w: prior.sample(t.to(device), seed=args.seed, guidance=w).cpu()

    first = args.things_runs[0]  # held-out validation images of the first run: for choosing a method
    held_first = is_val[: len(xs[0])]
    val_ids, val_x = ids_all[0][held_first], xs[0][held_first]
    report = []
    with torch.no_grad():
        for name, f in refiners.items():
            out = f(val_x)
            torch.save({"ids": val_ids, "emb": out}, first / f"refined-{name}-val.pt")
            report.append({"run": str(first), "split": "heldout-val",
                           **describe(name, out, things["image_emb"][val_ids], train_imgs)})
            r = report[-1]
            print(f"held-out val {name:9s} 2-way {r['two_way']:.3f} top1 {r['top1']:.3f} cos own {r['cos_own']:.3f} "
                  f"other {r['cos_other']:.3f}", flush=True)
    datasets = [(run, things, emb) for run, emb in test.items()]
    if args.alljoined_runs:
        alljoined = torch.load(args.alljoined_data, mmap=True, weights_only=False)
        datasets += [(run, alljoined, run_embeddings(run, alljoined, "test", device)) for run in args.alljoined_runs]
    with torch.no_grad():
        for run, data, (ids, emb) in datasets:
            bank = data["image_emb"][data["stim"]["train"].unique()]
            true = data["image_emb"][ids]  # reference row: how real embeddings score
            report.append({"run": str(run), "split": "test", **describe("true", true, true, bank)})
            for name, f in refiners.items():
                out = f(emb)
                report.append({"run": str(run), "split": "test", **describe(name, out, true, bank)})
                if name != "none":
                    torch.save({"ids": ids, "emb": out}, run / f"refined-{name}.pt")
                r = report[-1]
                print(f"{run.parent.name}/{run.name} {name:9s} 2-way {r['two_way']:.3f} top1 {r['top1']:.3f} "
                      f"top5 {r['top5']:.3f} cos own {r['cos_own']:.3f} other {r['cos_other']:.3f}", flush=True)
    (args.out / "refine-report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
