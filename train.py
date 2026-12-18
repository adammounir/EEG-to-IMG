"""Train EEG encoders to predict the image embedding (DINOv2 or CLIP) of the seen image.

    python train.py --data data/alljoined1_dinov2-large.pt --encoder cnn --loss clip --seed 0
    python train.py --data data/alljoined1_dinov2-large.pt --encoder cnn transformer --loss mse clip --seed 0 1 2
    python train.py --data data/things-eeg2_clip-vit-h.pt --subject 0 1 2 3 4 5 6 7 8 9
    python train.py --data data/things-eeg2_clip-vit-h.pt --demean --align --subject-layer       # one model, all subjects
    python train.py --data ... --encoder mapcnn --map-runs runs/things-eeg2_clip-vit-h/cnn-clip-seed0-sub*
    python train.py --data data/things-eeg2_clip-vit-h.pt --loss mix --clip-weight 0.5 0.1 --subject 0   # CLIP + cosine

Several values per flag run the whole grid. Each run writes runs/<data file name>/<encoder>-<loss>-seed<seed>[-sub<subject>]/
(<loss> = mix<clip weight> for --loss mix).
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from data import (check_splits, euclidean_align, hold_out_subject, load, make_synthetic, only_subject, select_inputs,
                  subtract_subject_mean, zscore_images)
from losses import LOSSES, build_loss
from metrics import average_repeats, retrieval
from models import MODELS, build_model, encode


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="file from prepare_data.py, or 'synthetic'")
    p.add_argument("--targets", type=Path, default=None,
                   help="other image embeddings to predict (a .pt with image_emb, one row per image of --data)")
    p.add_argument("--encoder", nargs="+", default=["cnn"], choices=MODELS)
    p.add_argument("--loss", nargs="+", default=["clip"], choices=LOSSES)
    p.add_argument("--clip-weight", nargs="+", type=float, default=[0.5],
                   help="--loss mix: weight of the CLIP loss, the rest goes to the cosine to the target (losses.MixedLoss)")
    p.add_argument("--seed", nargs="+", type=int, default=[0])
    p.add_argument("--subject", nargs="+", type=int, default=[None], help="one model per subject (index into data['subjects'])")
    p.add_argument("--channels", nargs="+", default=None, help="keep only these EEG channels (names, case ignored)")
    p.add_argument("--window", nargs=2, type=float, default=None, metavar=("START", "END"),
                   help="keep only this time window, in s from image onset")
    p.add_argument("--align", action="store_true", help="Euclidean alignment of each subject's trials (data.euclidean_align)")
    p.add_argument("--demean", action="store_true", help="remove each subject's mean response (data.subtract_subject_mean)")
    p.add_argument("--subject-layer", action="store_true", help="a learned electrode mixing per subject (models.SubjectLayer)")
    p.add_argument("--holdout", type=int, default=None, help="train on the other subjects, test on this one")
    p.add_argument("--map-runs", nargs="+", type=Path, default=None,
                   help="mapcnn: runs whose occlusion-val-swap.json give the start weights (occlusion.map_weights)")
    p.add_argument("--map-init", default="real", choices=["real", "shuffled", "inverted", "equal"])
    p.add_argument("--map-floor", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--monitor", default="top5", choices=["top1", "top5", "inv_norm_rank"])
    p.add_argument("--no-zscore", action="store_true", help="keep raw DINOv2 vectors as targets")
    p.add_argument("--save-preds", action="store_true", help="save test predictions for analysis")
    p.add_argument("--out", type=Path, default=None, help="default runs/<data file name>")
    p.add_argument("--init", type=Path, default=None,
                   help="start from these weights (model.pt of a run with the same inputs), e.g. pre-trained on another dataset")
    p.add_argument("--device", default=None)
    p.add_argument("--stream", action="store_true",
                   help="keep the EEG in CPU memory and send it to the device one batch at a time (data larger than the GPU)")
    return p.parse_args()


def pick_device(name):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, X, subject, batch_size, device):
    model.eval()
    return torch.cat([encode(model, X[i:i + batch_size].to(device).float(), subject[i:i + batch_size].to(device))
                      for i in range(0, len(X), batch_size)])


def evaluate(model, data, split, images, batch_size, device):
    """Retrieval among the images of this split only: they were never seen in training."""
    pred = predict(model, data["X"][split], data["subject"][split], batch_size, device)
    stim, subject = data["stim"][split].to(device), data["subject"][split].to(device)
    return retrieval_scores(pred, stim, subject, images), pred


def retrieval_scores(pred, stim, subject, images):
    """Single-trial and averaged-repeat retrieval among the images present in stim."""
    bank_stim = stim.unique()
    bank = images[bank_stim]
    scores = {"trial": retrieval(pred, stim, bank, bank_stim)}
    avg, avg_stim, _ = average_repeats(pred, stim, subject)
    if len(avg) < len(pred):
        scores["avg_repeats"] = retrieval(avg, avg_stim, bank, bank_stim)
    return scores


def run(args, data, encoder, loss_name, seed, device, subject=None, clip_weight=None):
    set_seed(seed)
    loss_kw = {} if clip_weight is None else {"clip_weight": clip_weight}
    label = loss_name if clip_weight is None else f"{loss_name}{clip_weight:g}"
    name = f"{encoder}-{label}-seed{seed}" + ("" if subject is None else f"-sub{subject}")
    if args.channels:  # a selection never overwrites a full run; give --out for two selections of the same size
        name += f"-{len(args.channels)}ch"
    if args.window:
        name += f"-{args.window[0]:g}-{args.window[1]:g}s"
    if args.demean:
        name += "-dm"
    if args.align:
        name += "-ea"
    if args.subject_layer:
        name += "-sl"
    if encoder == "mapcnn":
        name += f"-map{args.map_init}"
    if args.holdout is not None:
        name += f"-ho{args.holdout}"
    if subject is not None:
        data = only_subject(data, subject)
    data = select_inputs(data, args.channels, args.window)
    if args.demean:
        data = subtract_subject_mean(data)
    if args.align:  # in place on the demeaned copy: the 12 GB THINGS-EEG2 file is not copied twice
        data = euclidean_align(data, copy=not args.demean)
    n_subjects = int(max(data["subject"][s].max() for s in data["subject"])) + 1
    if args.holdout is not None:  # after alignment: the held-out subject is aligned with its own (unlabelled) trials
        data = hold_out_subject(data, args.holdout)
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)

    images = data["image_emb"] if args.no_zscore else zscore_images(data)
    images = images.to(device)
    # All subjects of THINGS-EEG2 (12 GB) don't fit on the GPU next to the model: their trials stay in RAM, by batch
    small = sum(x.nbytes for x in data["X"].values()) < 4e9
    x_device = device if small and not args.stream else torch.device("cpu")
    split_data = {k: {s: v.to(x_device if k == "X" else device) for s, v in data[k].items()}
                  for k in ("X", "stim", "subject")}
    _, n_chans, n_times = split_data["X"]["train"].shape

    kw, map_info = {}, None
    if encoder == "mapcnn":
        if args.map_init != "equal" and not args.map_runs:
            raise SystemExit("--encoder mapcnn needs --map-runs (or --map-init equal)")
        from occlusion import map_weights
        channels = data.get("channels") or [f"ch{i}" for i in range(n_chans)]  # names matter only for a map
        kw["chan_w"], kw["time_w"], map_info = map_weights(args.map_runs or [], channels, n_times,
                                                           data["meta"]["sfreq"], args.map_init, args.map_floor)
    model = build_model(encoder, n_chans, n_times, images.shape[1],
                        n_subjects if args.subject_layer else None, **kw).to(device)
    if args.init is not None:
        model.load_state_dict(torch.load(args.init, map_location=device))
    criterion = build_loss(loss_name, **loss_kw).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2] + list(criterion.parameters())
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
    )
    print(f"\n{name}: {n_params:,} parameters on {device}")

    X, stim, subj = split_data["X"]["train"], split_data["stim"]["train"], split_data["subject"]["train"]
    g = torch.Generator().manual_seed(seed)
    best, best_epoch, best_state, history = (-1.0, -1.0), 0, None, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(X), generator=g).to(x_device)
        losses = []
        for i in range(0, len(X) - args.batch_size + 1, args.batch_size):  # drop the last partial batch
            idx = order[i:i + args.batch_size]
            xb = X[idx].to(device, non_blocking=True).float()
            idx = idx.to(device)
            loss = criterion(encode(model, xb, subj[idx]), images[stim[idx]], stim[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())

        val, _ = evaluate(model, split_data, "val", images, args.batch_size * 4, device)
        score = (val["trial"][args.monitor], val["trial"]["inv_norm_rank"])  # rank breaks ties
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val["trial"].items()}}
        if hasattr(criterion, "temperature"):
            row["temperature"] = criterion.temperature
        history.append(row)
        print(f"epoch {epoch:3d}  loss {row['train_loss']:.4f}  val top1 {val['trial']['top1']:.4f}"
              f"  top5 {val['trial']['top5']:.4f}  rank {val['trial']['inv_norm_rank']:.3f}  {time.time() - t0:.0f}s")

        if score > best:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(best_state)
    val, _ = evaluate(model, split_data, "val", images, args.batch_size * 4, device)
    test, test_pred = evaluate(model, split_data, "test", images, args.batch_size * 4, device)
    test_subject = split_data["subject"]["test"]
    per_subject = {}
    if len(test_subject.unique()) > 1:  # one model for several subjects: scores per subject, as per-subject models
        for s in test_subject.unique().tolist():
            keep = test_subject == s
            per_subject[s] = retrieval_scores(test_pred[keep], split_data["stim"]["test"][keep], test_subject[keep], images)
            print(f"  subject {s}: test top5 {per_subject[s]['trial']['top5']:.4f}"
                  f"  averaged top1 {per_subject[s]['avg_repeats']['top1']:.4f}")
    print(f"best epoch {best_epoch}  test top1 {test['trial']['top1']:.4f}  top5 {test['trial']['top5']:.4f}"
          f"  (chance top1 {1 / test['trial']['n_candidates']:.4f})")

    torch.save(model.state_dict(), out / "model.pt")
    if args.save_preds:
        torch.save({"pred": test_pred.half().cpu(), "stim": data["stim"]["test"],
                    "subject": data["subject"]["test"]}, out / "test_preds.pt")
    result = {
        "encoder": encoder, "loss": label, "seed": seed, "subject": subject, "n_params": n_params,
        "best_epoch": best_epoch, "val": val, "test": test, "test_per_subject": per_subject, "map": map_info,
        "history": history,
        "args": json.loads(json.dumps(vars(args), default=str)),  # paths (also in lists) as strings
        "data": data.get("meta", {}),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    return result


def main():
    args = parse_args()
    device = pick_device(args.device)
    data = make_synthetic() if args.data == "synthetic" else load(args.data)
    check_splits(data)
    if args.targets:  # e.g. DINOv2 features of the same images (bridge.py targets)
        targets = torch.load(args.targets)
        if len(targets["image_emb"]) != len(data["image_emb"]):
            raise SystemExit(f"{args.targets} has {len(targets['image_emb'])} images, {args.data} {len(data['image_emb'])}")
        data = {**data, "image_emb": targets["image_emb"], "meta": {**data.get("meta", {}), **targets.get("meta", {})}}
    if args.out is None:  # synthetic and real runs, and each dataset or target, in their own folder
        args.out = Path("runs") / Path(args.targets or args.data).stem
    for encoder in args.encoder:
        for loss_name in args.loss:
            for clip_weight in args.clip_weight if loss_name == "mix" else [None]:
                for seed in args.seed:
                    for subject in args.subject:
                        run(args, data, encoder, loss_name, seed, device, subject, clip_weight)


if __name__ == "__main__":
    main()
