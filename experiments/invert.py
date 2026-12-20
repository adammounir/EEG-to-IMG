"""E10: make the CLIP embedding of the *generated image* match the target, not only the input vector.

    python invert.py loop --data D --emb <run>/refined-mlp-val.pt --etas 0.5 1 --iters 4 --out data/generated/e10-val
    python invert.py trainset --data D --runs <10 runs> --exclude <run0>/refined-mlp-val.pt --out runs/e10/trainset.pt
    python invert.py pairs --data D --trainset runs/e10/trainset.pt --keys x m y --out runs/e10/pairs-r1.pt
    python invert.py fit --data D --trainset runs/e10/trainset.pt --pairs runs/e10/pairs-r1.pt --out runs/e10/r1
    python invert.py apply --g runs/e10/r1/g-trust1.pt --emb <run>/refined-mlp.pt --out <run>/refined-e10.pt

The generator does not reproduce its input: the CLIP embedding of G(v) differs from v, most for vectors unlike real
image embeddings (E6's MLP outputs). Two ways to correct the input v given to the generator:
- loop (test time, MaskInversion-like, no gradient through SDXL): the target t is the refined EEG embedding (never the
  true image). v_0 = t; v_{k+1} = v_k + eta (t - CLIP(G(v_k))), norm kept at |t|. Saves the images of every step,
  and how close CLIP(G(v_k)) gets to t and to the true embedding (<out>-loop.json).
- learned (g): S, an MLP emulating v -> CLIP(G(v)), is fitted on real generations (pairs); then g, a residual MLP
  starting at identity, learns m -> g(m) on training pairs (m = MLP output, y = true embedding) with the loss on
  S(g(m)) vs y (MSE + contrastive), plus trust * |g(m) - m|^2 to stay where S is reliable. Round 2: generate g's
  outputs, add them to S's pairs, fit again. g needs no target at test time; it applies to Alljoined unchanged.
CLIP is the IP-Adapter image encoder, as prepare_data.py --clip.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from generate import generate, load_pipeline  # noqa: E402
from prepare_data import CLIP  # noqa: E402
from refine import Refiner, contrastive, run_embeddings, train_mlp  # noqa: E402
from score import two_way  # noqa: E402


class Clip:
    """The CLIP ViT-H/14 image encoder of the targets, for PIL images."""

    def __init__(self, device):
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self.model = CLIPVisionModelWithProjection.from_pretrained(CLIP[0], subfolder=CLIP[1], dtype=torch.float16)
        self.model = self.model.to(device).eval()
        self.processor = CLIPImageProcessor()

    @torch.no_grad()
    def __call__(self, image):
        pixels = self.processor(images=[image], return_tensors="pt").pixel_values.to(self.model.device, torch.float16)
        return self.model(pixel_values=pixels).image_embeds.float().cpu()[0]


def image_stats(data):
    train = data["image_emb"][data["stim"]["train"].unique()]
    return train.mean(0), train.std(0).clamp_min(1e-6)


def loop(args, data):
    """Test-time correction: the generated image's CLIP embedding is pulled toward the target."""
    file = torch.load(args.emb)
    ids, targets = file["ids"], file["emb"]
    pipe, clip = load_pipeline(1.0, "cuda"), Clip("cuda")
    folders = {(eta, k): Path(f"{args.out}-it0" if k == 0 else f"{args.out}-eta{eta:g}-it{k}")
               for eta in args.etas for k in range(args.iters + 1)}
    for f in set(folders.values()):
        f.mkdir(parents=True, exist_ok=True)
    gen = {key: [] for key in folders}
    for n, (i, t) in enumerate(zip(ids.tolist(), targets), 1):
        image = generate(pipe, t, args.seed, 1)
        image.save(folders[(args.etas[0], 0)] / f"{i}.png")
        e0 = clip(image)
        for eta in args.etas:
            v, e = t.clone(), e0
            gen[(eta, 0)].append(e0)
            for k in range(1, args.iters + 1):
                v = v + eta * (t - e)
                v = v / v.norm() * t.norm()
                image = generate(pipe, v, args.seed, 1)
                image.save(folders[(eta, k)] / f"{i}.png")
                e = clip(image)
                gen[(eta, k)].append(e)
        if n % 20 == 0:
            print(f"{n}/{len(ids)} images", flush=True)
    true = data["image_emb"][ids]
    report = []
    for (eta, k), es in gen.items():
        es = torch.stack(es)
        report.append({"eta": eta, "iter": k, "cos_to_target": F.cosine_similarity(es, targets).mean().item(),
                       "cos_to_true": F.cosine_similarity(es, true).mean().item(),
                       "clip_two_way_vs_true": two_way(es, true)[0].mean().item()})
        print(json.dumps(report[-1]), flush=True)
    Path(f"{args.out}-loop.json").write_text(json.dumps(report, indent=1))


def trainset(args, data):
    """(x, m, y) on validation images of every run: EEG prediction, MLP output, true embedding; held-out images left out."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    refiner = Refiner(torch.zeros(data["image_emb"].shape[1]), torch.ones(data["image_emb"].shape[1]))
    refiner.load_state_dict(torch.load(args.refiner, map_location="cpu"))
    refiner.to(device).eval()
    exclude = torch.load(args.exclude)["ids"]
    xs, ids_all = [], []
    for run in args.runs:
        ids, x = run_embeddings(run, data, "val", device)
        keep = ~torch.isin(ids, exclude)
        xs.append(x[keep]); ids_all.append(ids[keep])
    x, ids = torch.cat(xs), torch.cat(ids_all)
    pick = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[: args.n]
    x, ids = x[pick], ids[pick]
    with torch.no_grad():
        m = torch.cat([refiner(c.to(device)).cpu() for c in x.split(512)])
    torch.save({"x": x, "m": m, "y": data["image_emb"][ids], "ids": ids}, args.out)
    print(f"saved {args.out}: {len(x)} rows, {len(ids.unique())} images")


def pairs(args, data):
    """Real generations: (input v, CLIP(G(v))) for the chosen columns of the training set (g: g applied to m)."""
    ts = torch.load(args.trainset)
    if "g" in args.keys:
        ts["g"] = apply_g(args.g, ts["m"])
    pipe, clip = load_pipeline(1.0, "cuda"), Clip("cuda")
    v = torch.cat([ts[k] for k in args.keys])
    e = []
    for n, row in enumerate(v, 1):
        e.append(clip(generate(pipe, row, args.seed, 1)))
        if n % 500 == 0:
            print(f"{n}/{len(v)} generations", flush=True)
    torch.save({"v": v, "e": torch.stack(e), "keys": args.keys}, args.out)


def train_g(S, m, y, held, mean, std, trust, device, epochs=300, patience=30):
    """g: residual MLP from identity; loss on the emulated generated embedding S(g(m)) vs y, plus the trust term."""
    g = Refiner(mean, std).to(device)
    torch.nn.init.zeros_(g.mlp.out.weight)
    torch.nn.init.zeros_(g.mlp.out.bias)  # starts as identity
    for p in S.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(g.parameters(), lr=1e-4, weight_decay=0.05)
    m, y = m.to(device), y.to(device)
    norm = lambda t: (t - mean.to(device)) / std.to(device)

    def loss_fn(idx):
        out = g(m[idx])
        gen = S(out)
        return (F.mse_loss(norm(gen), norm(y[idx])) + contrastive(gen, y[idx])
                + trust * F.mse_loss(norm(out), norm(m[idx])))

    train_idx, val_idx = (~held).nonzero()[:, 0].to(device), held.nonzero()[:, 0].to(device)
    best, best_state, wait = float("inf"), None, 0
    for _ in range(epochs):
        g.train()
        for idx in train_idx[torch.randperm(len(train_idx), device=device)].split(256):
            loss = loss_fn(idx)
            opt.zero_grad(); loss.backward(); opt.step()
        g.eval()
        with torch.no_grad():
            val = loss_fn(val_idx).item()
        if val < best:
            best, best_state, wait = val, {k: v.clone() for k, v in g.state_dict().items()}, 0
        elif (wait := wait + 1) >= patience:
            break
    g.load_state_dict(best_state)
    return g.eval()


def fit(args, data):
    """Emulator S on all pairs files, then one g per trust weight."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    mean, std = image_stats(data)
    ps = [torch.load(f) for f in args.pairs]
    v, e = torch.cat([p["v"] for p in ps]), torch.cat([p["e"] for p in ps])
    held_p = torch.rand(len(v)) < 0.1
    S = train_mlp(v[~held_p], e[~held_p], v[held_p], e[held_p], mean, std, device, contrastive_weight=0.0)
    with torch.no_grad():
        s_cos = F.cosine_similarity(S(v[held_p].to(device)).cpu(), e[held_p]).mean().item()
        id_cos = F.cosine_similarity(v[held_p], e[held_p]).mean().item()
    report = {"pairs": len(v), "emulator_cos_heldout": s_cos, "identity_cos_heldout": id_cos, "g": []}
    print(f"emulator: cos(S(v), CLIP(G(v))) {s_cos:.3f} on held-out generations (cos(v, CLIP(G(v))) {id_cos:.3f})")
    ts = torch.load(args.trainset)
    held = torch.isin(ts["ids"], ts["ids"].unique()[torch.randperm(len(ts["ids"].unique()))[: len(ts["ids"].unique()) // 10]])
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(S.state_dict(), args.out / "emulator.pt")
    for trust in args.trust:
        g = train_g(S, ts["m"], ts["y"], held, mean, std, trust, device)
        torch.save(g.state_dict(), args.out / f"g-trust{trust:g}.pt")
        with torch.no_grad():
            m, y = ts["m"][held].to(device), ts["y"][held]
            out = g(m)
            before, after, shift = S(m).cpu(), S(out).cpu(), F.cosine_similarity(out, m).mean().item()
        r = {"trust": trust, "emulated_cos_to_true_before": F.cosine_similarity(before, y).mean().item(),
             "emulated_cos_to_true_after": F.cosine_similarity(after, y).mean().item(),
             "emulated_two_way_before": two_way(before, y)[0].mean().item(),
             "emulated_two_way_after": two_way(after, y)[0].mean().item(),
             "shift_cos": shift}
        report["g"].append(r)
        print(json.dumps(r), flush=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))


def apply_g(path, emb):
    d = emb.shape[1]
    g = Refiner(torch.zeros(d), torch.ones(d))
    g.load_state_dict(torch.load(path, map_location="cpu"))
    with torch.no_grad():
        return g.eval()(emb)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["loop", "trainset", "pairs", "fit", "apply"])
    p.add_argument("--data")
    p.add_argument("--emb", type=Path, help="loop, apply: {ids, emb} file (refine.py / adapt.py)")
    p.add_argument("--etas", nargs="+", type=float, default=[0.5, 1.0])
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", nargs="*", type=Path, default=[])
    p.add_argument("--refiner", type=Path, default=Path("runs/refine/refine-mlp.pt"))
    p.add_argument("--exclude", type=Path, help="trainset: {ids} file of the images kept for choosing a method")
    p.add_argument("--n", type=int, default=1500)
    p.add_argument("--trainset", type=Path)
    p.add_argument("--keys", nargs="+", default=["x", "m", "y"])
    p.add_argument("--g", type=Path, help="pairs with key g, apply: a g file from fit")
    p.add_argument("--pairs", nargs="*", type=Path, default=[])
    p.add_argument("--trust", nargs="+", type=float, default=[0.1, 1.0])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.step == "apply":
        f = torch.load(args.emb)
        torch.save({"ids": f["ids"], "emb": apply_g(args.g, f["emb"])}, args.out)
        return
    data = torch.load(args.data, mmap=True, weights_only=False)
    {"loop": loop, "trainset": trainset, "pairs": pairs, "fit": fit}[args.step](args, data)


if __name__ == "__main__":
    main()
