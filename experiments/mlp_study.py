"""E16: the correction network (refine.py's MLP) trained on 5 times more pairs (crossfit.py), and how far it can go.

    python mlp_study.py pairs --runs runs/things-eeg2_clip-vit-h/cnn-clip-seed0-sub{0..9} --crossfit runs/crossfit
    python mlp_study.py grid --alljoined-runs runs/alljoined-clip-sel-e/cnn-clip-seed{0,1,2}

pairs: as refine.py, each run's encoder predicts its subject's validation images, and 10 % of the images are held out
(E6's, read from <first run>/refined-mlp-val.pt when it exists). The cross-fitted predictions of every training image (the
5 fold encoders of crossfit.py per subject) are added to the training pairs. Saved to <out>/pairs.pt.
grid: one MLP per configuration of CONFIGS, all stopped on the held-out pairs. "main" (E6's recipe on every pair,
fixed in advance) is the correction network of the report; the others vary one thing at a time. Per configuration:
CLIP-space scores of the held-out pairs (mean over subjects), <out>/val/<name>.pt (subject 0's held-out images, for
generate.py --split val --embeddings), <out>/nets/<name>.pt. "main" is also applied to the test predictions of every
run (THINGS-EEG2 and Alljoined, zero-shot): <run>/refined-e16.pt. Scores in <out>/report.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crossfit import N_FOLDS, make_fold  # noqa: E402
from data import only_subject  # noqa: E402
from refine import describe, run_embeddings, train_mlp  # noqa: E402

DEFAULT = {"pairs": 1.0, "width": 2048, "depth": 2, "dropout": 0.1, "contrastive_weight": 1.0, "temperature": 0.05,
           "seed": 0}
CONFIGS = {"main": {}, "val-only": {"pairs": "val"}}  # val-only: E6's pairs (E6 retrained)
CONFIGS |= {f"pairs{f}": {"pairs": f} for f in (0.0625, 0.125, 0.25, 0.5)}
CONFIGS |= {f"width{w}": {"width": w} for w in (512, 1024, 4096)}
CONFIGS |= {f"depth{d}": {"depth": d} for d in (1, 4)}
CONFIGS |= {f"dropout{p}": {"dropout": p} for p in (0.0, 0.3)}
CONFIGS |= {f"contrastive{c}": {"contrastive_weight": c} for c in (0.0, 0.5, 2.0)}
CONFIGS |= {f"temperature{t}": {"temperature": t} for t in (0.02, 0.1)}
CONFIGS |= {f"seed{s}": {"seed": s} for s in (1, 2)}


def pairs(args):
    """Validation pairs (refine.py's, same held-out images) and cross-fitted training pairs, saved in one file."""
    torch.manual_seed(0)  # refine.py --seed 0: the encoders are built in the same order, so randperm draws the same
    device = "cuda" if torch.cuda.is_available() else "cpu"
    things = torch.load(args.data, mmap=True, weights_only=False)
    val, test, subjects = [], {}, []
    for run in args.runs:
        val.append(run_embeddings(run, things, "val", device))
        test[str(run)] = run_embeddings(run, things, "test", device)
        subjects.append(json.loads((run / "metrics.json").read_text())["subject"])
    ids = torch.cat([i for i, _ in val])
    images = ids.unique()
    held = images[torch.randperm(len(images))[: len(images) // 10]]
    e6 = args.runs[0] / "refined-mlp-val.pt"  # E6's held-out images (of the first run): the same ones, whatever the RNG
    if e6.exists():
        e6_held = torch.load(e6)["ids"].unique()
        print(f"held-out images: E6's ({len(e6_held)}; the draw here gives {torch.isin(held, e6_held).sum()} of them)")
        held = e6_held
    x_cross, ids_cross, sub_cross = [], [], []
    for s in subjects:
        sub = only_subject(things, s)
        for k in range(N_FOLDS):
            i, e = run_embeddings(args.crossfit / f"sub{s}" / f"fold{k}" / args.run_name, make_fold(sub, k), "test", device)
            x_cross.append(e); ids_cross.append(i); sub_cross.append(torch.full_like(i, s))
        print(f"subject {s}: {sum(len(i) for i in ids_cross[-N_FOLDS:])} cross-fitted training images", flush=True)
    train_imgs = things["image_emb"][things["stim"]["train"].unique()]
    out = {"val_x": torch.cat([e for _, e in val]), "val_ids": ids,
           "val_subject": torch.cat([torch.full_like(i, s) for (i, _), s in zip(val, subjects)]),
           "held": held, "cross_x": torch.cat(x_cross), "cross_ids": torch.cat(ids_cross),
           "cross_subject": torch.cat(sub_cross), "test": test, "runs": [str(r) for r in args.runs],
           "mean": train_imgs.mean(0), "std": train_imgs.std(0).clamp_min(1e-6)}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out / "pairs.pt")
    print(f"{len(ids)} validation pairs ({int(torch.isin(ids, held).sum())} held out), "
          f"{len(out['cross_ids'])} cross-fitted pairs -> {args.out / 'pairs.pt'}", flush=True)


def grid(args):
    """One MLP per configuration; CLIP-space scores on the held-out pairs; main applied to every run's test set."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    things = torch.load(args.data, mmap=True, weights_only=False)
    P = torch.load(args.out / "pairs.pt", weights_only=False)
    emb = things["image_emb"]
    is_held = torch.isin(P["val_ids"], P["held"])
    x_h, y_h, s_h = P["val_x"][is_held], emb[P["val_ids"][is_held]], P["val_subject"][is_held]
    pool_x = torch.cat([P["val_x"][~is_held], P["cross_x"]])
    pool_y = emb[torch.cat([P["val_ids"][~is_held], P["cross_ids"]])]
    n_val = int((~is_held).sum())
    bank = emb[things["stim"]["train"].unique()]
    first = int(P["val_subject"][0])
    (args.out / "val").mkdir(parents=True, exist_ok=True)
    (args.out / "nets").mkdir(parents=True, exist_ok=True)
    torch.save({"ids": P["val_ids"][is_held & (P["val_subject"] == first)],
                "emb": x_h[s_h == first]}, args.out / "val" / "none.pt")
    names = args.configs or list(CONFIGS)
    report = []
    for name in names:
        c = DEFAULT | CONFIGS[name]
        if c["pairs"] == "val":
            keep = torch.arange(n_val)
        else:  # a random share of every training pair (validation and cross-fitted), the same draw for each share
            order = torch.randperm(len(pool_x), generator=torch.Generator().manual_seed(0))
            keep = order[: round(c["pairs"] * len(pool_x))]
        torch.manual_seed(c["seed"])
        t0 = time.time()
        net = train_mlp(pool_x[keep], pool_y[keep], x_h, y_h, P["mean"], P["std"], device,
                        contrastive_weight=c["contrastive_weight"], temperature=c["temperature"],
                        width=c["width"], depth=c["depth"], dropout=c["dropout"])
        seconds = time.time() - t0
        torch.save(net.state_dict(), args.out / "nets" / f"{name}.pt")
        with torch.no_grad():
            out = torch.cat([net(x_h[i:i + 4096].to(device)).cpu() for i in range(0, len(x_h), 4096)])
        rows = [describe(name, out[s_h == s], y_h[s_h == s], bank) for s in s_h.unique().tolist()]
        row = {"config": name, **c, "n_pairs": len(keep), "seconds": round(seconds),
               "params": sum(p.numel() for p in net.parameters()), "split": "heldout-val",
               **{k: sum(r[k] for r in rows) / len(rows) for k in rows[0] if k != "method"},
               "two_way_sub": [r["two_way"] for r in rows]}
        report.append(row)
        torch.save({"ids": P["val_ids"][is_held & (P["val_subject"] == first)], "emb": out[s_h == first]},
                   args.out / "val" / f"{name}.pt")
        print(f"{name:16s} {len(keep):7d} pairs {seconds:5.0f} s  held-out 2-way {row['two_way']:.3f} "
              f"top1 {row['top1']:.3f} cos own {row['cos_own']:.3f}", flush=True)
        if name == "main":
            report += apply(net, P, things, args, device)
        (args.out / "report.json").write_text(json.dumps(report, indent=1))


@torch.no_grad()
def apply(net, P, things, args, device):
    """The main MLP on the test predictions of every THINGS run and, zero-shot, of every Alljoined run."""
    rows = []
    sets = [(Path(r), things, ie) for r, ie in P["test"].items()]
    if args.alljoined_runs:
        alljoined = torch.load(args.alljoined_data, mmap=True, weights_only=False)
        sets += [(r, alljoined, run_embeddings(r, alljoined, "test", device)) for r in args.alljoined_runs]
    for run, data, (ids, e) in sets:
        true, bank = data["image_emb"][ids], data["image_emb"][data["stim"]["train"].unique()]
        out = net(e.to(device)).cpu()
        torch.save({"ids": ids, "emb": out}, run / "refined-e16.pt")
        for name, v in (("true", true), ("none", e), ("main", out)):
            rows.append({"config": name, "run": str(run), "split": "test", **describe(name, v, true, bank)})
        r = rows[-1]
        print(f"{run.parent.name}/{run.name} main: 2-way {r['two_way']:.3f} top1 {r['top1']:.3f} "
              f"cos own {r['cos_own']:.3f} (none {rows[-2]['cos_own']:.3f})", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["pairs", "grid"])
    p.add_argument("--data", default="data/things-eeg2_clip-vit-h.pt")
    p.add_argument("--alljoined-data", default="data/alljoined1_clip-vit-h.pt")
    p.add_argument("--runs", nargs="+", type=Path, help="pairs: the 10 THINGS-EEG2 runs (E2)")
    p.add_argument("--crossfit", type=Path, default=Path("runs/crossfit"), help="pairs: sub<s>/fold<k>/<run name>")
    p.add_argument("--run-name", default="cnn-clip-seed0")
    p.add_argument("--alljoined-runs", nargs="*", type=Path, default=[], help="grid: main is applied zero-shot")
    p.add_argument("--configs", nargs="*", help=f"grid: default all of {list(CONFIGS)}")
    p.add_argument("--out", type=Path, default=Path("runs/e16"))
    args = p.parse_args()
    pairs(args) if args.step == "pairs" else grid(args)


if __name__ == "__main__":
    main()
