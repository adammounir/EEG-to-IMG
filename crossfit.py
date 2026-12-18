"""More training pairs for refine.py's refiners (E6): cross-fitted THINGS-EEG2 predictions of the training images.

    python crossfit.py fold --data data/things-eeg2_clip-vit-h.pt --subject 3 --fold 2 --out $TMPDIR/sub3-fold2.pt
    python train.py --data $TMPDIR/sub3-fold2.pt --seed 0 --out runs/crossfit/sub3/fold2   # every subject and fold
    python crossfit.py fit --data data/things-eeg2_clip-vit-h.pt --runs runs/crossfit --out runs/crossfit-refine

refine.py trains its refiners on the encoders' validation predictions only (about 3.3k images per subject): the
encoder has seen the training images, so its predictions of them are too good to learn from. fold: one subject's
trials, with fold k of the training images moved to the test split (as adapt.make_fold: by image, the same folds for
every subject); the encoder trained on it predicts images it never saw, so the 5 folds give one out-of-sample
prediction per training image (about 16.5k per subject).
fit: each refiner is trained twice, on (a) the validation pairs only, as E6, and (b) the validation pairs and the
cross-fitted training pairs. Both use the same held-out images (10 % of the validation images: they stop training and
are never trained on) and the same test inputs (the real test predictions of every fold encoder), so (b) - (a) is
the effect of more pairs alone. Writes <out>/report.json, the refiners, and for subject 0's fold-0 encoder
refined-<pairs>-<method>.pt (test) and refined-<pairs>-<method>-val.pt (held-out images), for generate.py --embeddings.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from data import only_subject

N_FOLDS = 5


def make_fold(data, k, n_folds=N_FOLDS, seed=0):
    """Data with fold k of the training images (random, by image) as the test split (same as adapt.make_fold)."""
    images = data["stim"]["train"].unique()
    images = images[torch.randperm(len(images), generator=torch.Generator().manual_seed(seed))]
    keep = ~torch.isin(data["stim"]["train"], images[k::n_folds])
    out = {**data, "X": dict(data["X"]), "stim": dict(data["stim"]), "subject": dict(data["subject"])}
    for key in ("X", "stim", "subject"):
        out[key]["train"], out[key]["test"] = data[key]["train"][keep], data[key]["train"][~keep]
    return out


def with_real_test(fold, sub):
    """A fold's data (its train split sets the z-scoring) with the subject's real test trials back as test split."""
    return {**fold, **{key: {**fold[key], "test": sub[key]["test"]} for key in ("X", "stim", "subject")}}


def fit(args):
    from refine import describe, fit_ridge, run_embeddings, train_mlp, train_prior  # needs the generator's packages

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    things = torch.load(args.data, mmap=True, weights_only=False)
    subjects = [s for s in range(int(things["subject"]["train"].max()) + 1)
                if all((args.runs / f"sub{s}" / f"fold{k}" / args.run_name / "model.pt").exists() for k in range(N_FOLDS))]
    print(f"subjects with all {N_FOLDS} folds: {subjects}", flush=True)
    val, cross, test = {}, {}, {}  # subject -> (ids, raw CLIP predictions); test: (subject, fold) -> ...
    for s in subjects:
        sub = only_subject(things, s)
        parts = []
        for k in range(N_FOLDS):
            run, fold = args.runs / f"sub{s}" / f"fold{k}" / args.run_name, make_fold(sub, k)
            parts.append(run_embeddings(run, fold, "test", device))
            if k == 0:  # no fold encoder trained on the validation images: fold 0's predicts them
                val[s] = run_embeddings(run, fold, "val", device)
            test[s, k] = run_embeddings(run, with_real_test(fold, sub), "test", device)
        ids = torch.cat([i for i, _ in parts])
        assert len(ids) == len(ids.unique()) == len(sub["stim"]["train"].unique()), "each training image once"
        cross[s] = (ids, torch.cat([e for _, e in parts]))
        print(f"subject {s}: {len(val[s][0])} validation and {len(ids)} cross-fitted training images", flush=True)

    val_images = torch.cat([val[s][0] for s in subjects]).unique()
    held = val_images[torch.randperm(len(val_images))[: len(val_images) // 10]]
    pairs = lambda d, keep: (torch.cat([d[s][1][keep(d[s][0])] for s in subjects]),
                             things["image_emb"][torch.cat([d[s][0][keep(d[s][0])] for s in subjects])])
    x_val, y_val = pairs(val, lambda i: torch.isin(i, held))
    x_a, y_a = pairs(val, lambda i: ~torch.isin(i, held))
    x_c, y_c = pairs(cross, lambda i: torch.ones_like(i, dtype=torch.bool))
    train_sets = {"val": (x_a, y_a), "crossfit": (torch.cat([x_a, x_c]), torch.cat([y_a, y_c]))}
    train_imgs = things["image_emb"][things["stim"]["train"].unique()]
    mean, std = train_imgs.mean(0), train_imgs.std(0).clamp_min(1e-6)
    print(f"held-out pairs {len(x_val)}; training pairs: val {len(x_a)}, crossfit {len(x_a) + len(x_c)}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    refiners = {("none", "none"): lambda t: t}
    for name, (x, y) in train_sets.items():
        t0 = time.time()
        if "ridge" in args.methods:
            refiners[name, "ridge"] = fit_ridge(x, y, x_val, y_val, mean, std)
        if "mlp" in args.methods:
            net = train_mlp(x, y, x_val, y_val, mean, std, device)
            torch.save(net.state_dict(), args.out / f"refine-{name}-mlp.pt")
            refiners[name, "mlp"] = lambda t, net=net: net(t.to(device)).cpu()
        if "prior" in args.methods:
            prior = train_prior(x, y, x_val, y_val, mean, std, device)
            torch.save(prior.state_dict(), args.out / f"refine-{name}-prior.pt")
            for w in (1, 3, 6):
                refiners[name, f"prior-w{w}"] = lambda t, w=w, p=prior: p.sample(t.to(device), seed=args.seed,
                                                                                  guidance=w).cpu()
        print(f"{name} pairs: refiners trained in {time.time() - t0:.0f} s", flush=True)

    report = []
    first = args.runs / f"sub{subjects[0]}" / "fold0" / args.run_name
    with torch.no_grad():
        for (pairs_name, method), f in refiners.items():
            tag = method if pairs_name == "none" else f"{pairs_name}-{method}"
            rows = []
            for s in subjects:  # held-out images, per subject (an image appears once per subject)
                ids, emb = val[s]
                keep = torch.isin(ids, held)
                out = f(emb[keep])
                rows.append({"subject": s, "split": "heldout-val", **describe(tag, out, things["image_emb"][ids[keep]])})
                if s == subjects[0] and method != "none":
                    torch.save({"ids": ids[keep], "emb": out}, first / f"refined-{tag}-val.pt")
            for (s, k), (ids, emb) in test.items():
                out = f(emb)
                rows.append({"subject": s, "fold": k, "split": "test", **describe(tag, out, things["image_emb"][ids])})
                if s == subjects[0] and k == 0 and method != "none":
                    torch.save({"ids": ids, "emb": out}, first / f"refined-{tag}.pt")
            report += rows
            for split in ("heldout-val", "test"):
                tw = torch.tensor([r["two_way"] for r in rows if r["split"] == split])
                c = torch.tensor([r["cos_own"] for r in rows if r["split"] == split])
                print(f"{tag:18s} {split:11s} 2-way {tw.mean():.3f} ± {tw.std():.3f}  cos own {c.mean():.3f}  "
                      f"(n={len(tw)})", flush=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["fold", "fit"])
    p.add_argument("--data", default="data/things-eeg2_clip-vit-h.pt")
    p.add_argument("--subject", type=int, help="fold: subject index")
    p.add_argument("--fold", type=int, help="fold: fold index")
    p.add_argument("--out", type=Path, help="fold: file to write; fit: folder")
    p.add_argument("--runs", type=Path, default=Path("runs/crossfit"), help="fit: runs/<sub s>/<fold k>/<run name>")
    p.add_argument("--run-name", default="cnn-clip-seed0")
    p.add_argument("--methods", nargs="+", default=["ridge", "mlp", "prior"], choices=["ridge", "mlp", "prior"])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.step == "fit":
        return fit(args)
    data = torch.load(args.data, mmap=True, weights_only=False)
    fold = make_fold(only_subject(data, args.subject), args.fold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fold, args.out)
    print(f"subject {args.subject} fold {args.fold}: " + ", ".join(f"{s} {len(fold['stim'][s])} trials, "
          f"{len(fold['stim'][s].unique())} images" for s in ("train", "val", "test")), flush=True)


if __name__ == "__main__":
    main()
