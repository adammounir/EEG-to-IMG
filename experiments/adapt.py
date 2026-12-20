"""E8: adapt the correction of EEG embeddings (refine.py) to Alljoined, with cross-validated Alljoined predictions.

    python adapt.py folds --data data/alljoined1_clip-vit-h.pt --out data/alljoined-folds   # then train.py on each
    python adapt.py fit --data data/alljoined1_clip-vit-h.pt --fold-runs runs/e8-folds/fold{0..4}/cnn-clip-seed0 \
        --things-mlp runs/refine/refine-mlp.pt --val-run runs/alljoined-clip-sel-e/cnn-clip-seed0 \
        --test-runs runs/alljoined-clip-sel-e/cnn-clip-seed{0,1,2}

folds: K files, each with one fold of the training images (by image) moved to the test split; the encoder trained
on file k predicts images it never saw. fit: these out-of-sample predictions give one (prediction, true embedding)
pair per training image; 10 % of the images stop training. Refiners: things-mlp (E6, zero-shot), ridge and mlp
(Alljoined pairs only), ft-mlp (E6's MLP fine-tuned on Alljoined pairs). Writes <val run>/refined-e8-<m>-val.pt
(validation images, to choose a method by its images) and <test run>/refined-e8-<m>.pt (e8: --tag).
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from refine import Refiner, describe, fit_ridge, run_embeddings, train_mlp  # noqa: E402


def make_fold(data, k, n_folds=5, seed=0):
    """Data with fold k of the training images (random, by image) as the test split."""
    images = data["stim"]["train"].unique()
    images = images[torch.randperm(len(images), generator=torch.Generator().manual_seed(seed))]
    keep = ~torch.isin(data["stim"]["train"], images[k::n_folds])
    out = {**data, "X": dict(data["X"]), "stim": dict(data["stim"]), "subject": dict(data["subject"])}
    for key in ("X", "stim", "subject"):
        out[key]["train"], out[key]["test"] = data[key]["train"][keep], data[key]["train"][~keep]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["folds", "fit"])
    p.add_argument("--data", required=True)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--out", type=Path, default=Path("runs/e8"))
    p.add_argument("--fold-runs", nargs="*", type=Path, default=[], help="fit: run k trained on fold file k")
    p.add_argument("--things-mlp", type=Path, default=Path("runs/refine/refine-mlp.pt"))
    p.add_argument("--val-run", type=Path, help="fit: run whose validation predictions choose the method")
    p.add_argument("--test-runs", nargs="*", type=Path, default=[])
    p.add_argument("--val-pairs", action="store_true",
                   help="fit: also train on the val run's validation predictions (as crossfit.py on THINGS); the "
                        "validation images then no longer choose a method")
    p.add_argument("--tag", default="e8", help="fit: files are refined-<tag>-<method>.pt (E16: e16)")
    args = p.parse_args()
    data = torch.load(args.data, mmap=True, weights_only=False)

    if args.step == "folds":
        args.out.mkdir(parents=True, exist_ok=True)
        for k in range(args.n_folds):
            torch.save(make_fold(data, k, args.n_folds), args.out / f"fold{k}.pt")
            print(f"saved {args.out}/fold{k}.pt")
        return

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = [run_embeddings(run, make_fold(data, k, len(args.fold_runs)), "test", device)
             for k, run in enumerate(args.fold_runs)]
    ids = torch.cat([i for i, _ in pairs])
    x, y = torch.cat([e for _, e in pairs]), data["image_emb"][ids]
    assert len(ids.unique()) == len(ids) == len(data["stim"]["train"].unique()), "each training image once"
    if args.val_pairs:
        val_ids, val_x = run_embeddings(args.val_run, data, "val", device)
        x, y, ids = torch.cat([x, val_x]), torch.cat([y, data["image_emb"][val_ids]]), torch.cat([ids, val_ids])
    is_val = torch.zeros(len(ids), dtype=torch.bool)
    is_val[torch.randperm(len(ids))[: len(ids) // 10]] = True
    train_imgs = data["image_emb"][data["stim"]["train"].unique()]
    mean, std = train_imgs.mean(0), train_imgs.std(0).clamp_min(1e-6)
    print(f"{int((~is_val).sum())} training pairs, {int(is_val.sum())} held-out pairs", flush=True)

    things = Refiner(torch.zeros(x.shape[1]), torch.ones(x.shape[1]))
    things.load_state_dict(torch.load(args.things_mlp, map_location="cpu"))
    things.eval()
    split = (x[~is_val], y[~is_val], x[is_val], y[is_val])
    nets = {"things-mlp": things.to(device),
            "mlp": train_mlp(*split, mean, std, device),
            "ft-mlp": train_mlp(*split, things.mean, things.std, device, net=copy.deepcopy(things), lr=1e-4)}
    refiners = {"none": lambda t: t, "ridge": fit_ridge(*split, mean, std)}
    refiners |= {name: (lambda t, net=net: net(t.to(device)).cpu()) for name, net in nets.items()}

    report = []
    with torch.no_grad():
        sets = [(args.val_run, "val", "-val")] + [(run, "test", "") for run in args.test_runs]
        for run, part, suffix in sets:
            ids, emb = run_embeddings(run, data, part, device)
            for name, f in refiners.items():
                out = f(emb)
                torch.save({"ids": ids, "emb": out}, run / f"refined-{args.tag}-{name}{suffix}.pt")
                report.append({"run": str(run), "split": part, **describe(name, out, data["image_emb"][ids])})
                r = report[-1]
                print(f"{run.name} {part} {name:10s} 2-way {r['two_way']:.3f} top1 {r['top1']:.3f} "
                      f"cos own {r['cos_own']:.3f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
