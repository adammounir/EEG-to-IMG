"""Brain share: the part of an image score that comes from the EEG, between a floor and the true-embedding ceiling.

    python score.py --data data/things-eeg2_clip-vit-h.pt --benchmark --floor 10 data/generated/*-test
    python brain_share.py --benchmark --true data/generated/things-eeg2_clip-vit-h-true-test \
        data/generated/things-eeg2_clip-vit-h-cnn-clip-seed0-sub*-avg-test

For each folder of images made from EEG predictions, and each score:

    brain share = (score - floor) / (ceiling - floor)

- ceiling: the score of the images made from the true CLIP embeddings (--true): what the generator gives with a
  perfect decoder;
- floor: the score of the same folder's images paired with other seen images (score.py --floor: the images of
  shuffled EEG). It holds everything the generator gives any image (its style, framing, colours), so the share
  counts only what is specific to the seen image.

0: the images are no closer to their own seen image than to another one; 1: as close as with a perfect decoder.
The formula also holds for scores where lower is better (EffNet-B, SwAV). Each method gets its own floor: a method
that only makes images more realistic raises its floor as much as its score, and its brain share does not move.

Without --benchmark: the DINOv2 2-way of scores.json; the floor is the folder's own (score.py --floor), else the
mean of the --floor folders (generate.py --control shuffle), else chance, 0.5; the interval comes from the 95 %
interval of the 2-way only (ceiling and floor held fixed).

With --benchmark: MindEye's 8 metrics of benchmark.json, grouped as the papers do into low-level (PixCorr, SSIM,
AlexNet(2), AlexNet(5)) and high-level (Inception, CLIP, EffNet-B, SwAV). The table gives each folder's share per
metric, their mean and SD over folders, and the mean share of each group. A share is only meaningful when the
ceiling is well above the floor: the gap is printed, and shares are left out when it is below --min-gap.
Folders are only comparable on the same images (same n).
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

METRICS = ["pixcorr", "ssim", "alexnet2", "alexnet5", "inception", "clip", "effnet", "swav"]
LOW, HIGH = METRICS[:4], METRICS[4:]
LOWER_IS_BETTER = {"effnet", "swav"}


def read_json(folder, name):
    path = folder / name
    if not path.exists():
        raise SystemExit(f"no {path}: run score.py{' --benchmark' if name == 'benchmark.json' else ''} on {folder}")
    return json.loads(path.read_text())


def read_scores(folder, judge="dino"):
    """The scores.json (scores-<judge>.json) of a folder written by score.py."""
    return read_json(folder, "scores.json" if judge == "dino" else f"scores-{judge}.json")


def brain_share(eeg, true, floor=0.5, lower_is_better=False):
    """(eeg - floor) / (true - floor), for a score or one end of its interval."""
    if (true >= floor) if lower_is_better else (true <= floor):
        raise ValueError(f"the ceiling ({true:.3f}) is not better than the floor ({floor:.3f})")
    return (eeg - floor) / (true - floor)


def mean_sd(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def two_way_table(args):
    true = read_scores(args.true, args.judge)
    floors = [read_scores(f, args.judge)["two_way"] for f in args.floor]
    print(f"ceiling {true['two_way']:.3f} ({args.true.name})")
    rows, ns = [], {true["n"]}
    for folder in args.folders:
        s = read_scores(folder, args.judge)
        ns.add(s["n"])
        if floors:
            floor, source = statistics.mean(floors), f"mean of {len(floors)} control folders"
        elif "floor" in s:
            floor, source = s["floor"]["two_way"], f"shuffled, {s['floor']['n_perm']} pairings"
        else:
            floor, source = 0.5, "chance"
        lo, hi = s.get("two_way_ci", (s["two_way"], s["two_way"]))
        r = {"folder": folder.name, "n": s["n"], "two_way": s["two_way"], "floor": floor, "ceiling": true["two_way"],
             "brain_share": brain_share(s["two_way"], true["two_way"], floor),
             "brain_share_lo": brain_share(lo, true["two_way"], floor),
             "brain_share_hi": brain_share(hi, true["two_way"], floor)}
        rows.append(r)
        print(f"{folder.name}: 2-way {r['two_way']:.3f}  floor {floor:.3f} ({source})  brain share "
              f"{r['brain_share']:.2f} [{r['brain_share_lo']:.2f}, {r['brain_share_hi']:.2f}]")
    if len(rows) > 1:
        m, sd = mean_sd([r["brain_share"] for r in rows])
        print(f"mean brain share over {len(rows)} folders: {m:.2f} ± {sd:.2f}")
    return rows, ns


def benchmark_table(args):
    true = read_json(args.true, "benchmark.json")
    rows, ns = [], {true["n"]}
    for folder in args.folders:
        s = read_json(folder, "benchmark.json")
        if "floor" not in s:
            raise SystemExit(f"{folder}/benchmark.json has no floor: run score.py --benchmark --floor 10 on it")
        ns.add(s["n"])
        r = {"folder": folder.name, "n": s["n"]}
        for m in METRICS:
            floor, gap = s["floor"][m], abs(true[m] - s["floor"][m])
            share = brain_share(s[m], true[m], floor, m in LOWER_IS_BETTER) if gap >= args.min_gap else None
            r |= {m: s[m], f"{m}_floor": floor, f"{m}_ceiling": true[m], f"{m}_share": share}
        for name, group in (("low", LOW), ("high", HIGH)):
            shares = [r[f"{m}_share"] for m in group if r[f"{m}_share"] is not None]
            r[f"{name}_level_share"] = statistics.mean(shares) if shares else None
        rows.append(r)

    width = max(len("ceiling"), *(len(r["folder"]) for r in rows))
    fmt = lambda v: f"{v:9.3f}" if v is not None else f"{'-':>9}"
    print(f"{'':{width}}  " + "  ".join(f"{m:>9}" for m in METRICS) + "  low-level  high-level")
    print(f"{'ceiling':{width}}  " + "  ".join(fmt(true[m]) for m in METRICS) + f"  ({args.true.name})")
    for key, label in ((None, "score"), ("_floor", "floor"), ("_share", "brain share")):
        print(f"\n{label}:")
        for r in rows:
            cols = [r[m + (key or "")] for m in METRICS]
            extra = f"  {fmt(r['low_level_share'])}  {fmt(r['high_level_share'])}" if key == "_share" else ""
            print(f"{r['folder']:{width}}  " + "  ".join(fmt(v) for v in cols) + extra)
    print(f"\nmean ± SD over {len(rows)} folders:")
    for label, key in (("score", ""), ("floor", "_floor"), ("brain share", "_share")):
        cells = []
        for m in METRICS:
            values = [r[m + key] for r in rows if r[m + key] is not None]
            cells.append(f"{m} {mean_sd(values)[0]:.3f} ± {mean_sd(values)[1]:.3f}" if values else f"{m} -")
        print(f"  {label}: " + "  ".join(cells))
    for name in ("low", "high"):
        values = [r[f"{name}_level_share"] for r in rows if r[f"{name}_level_share"] is not None]
        if values:
            m, sd = mean_sd(values)
            print(f"  {name}-level brain share: {m:.2f} ± {sd:.2f}")
    small = [m for m in METRICS if abs(true[m] - statistics.mean(r[f"{m}_floor"] for r in rows)) < args.min_gap]
    if small:
        print(f"  no share for {', '.join(small)}: ceiling within {args.min_gap} of the floor")
    return rows, ns


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path, help="folders of images generated from EEG predictions")
    p.add_argument("--true", required=True, type=Path, help="folder of images generated from the true embeddings")
    p.add_argument("--benchmark", action="store_true", help="MindEye's 8 metrics (benchmark.json) instead of the 2-way")
    p.add_argument("--floor", nargs="*", type=Path, default=[],
                   help="2-way only: folders of generate.py --control shuffle (default: the floor of score.py --floor, "
                        "else chance, 0.5)")
    p.add_argument("--judge", default="dino", choices=["dino", "inception"])
    p.add_argument("--min-gap", type=float, default=0.02, help="--benchmark: no share when |ceiling - floor| is smaller")
    p.add_argument("--csv", type=Path, default=None, help="also write the table here")
    args = p.parse_args()

    rows, ns = benchmark_table(args) if args.benchmark else two_way_table(args)
    if len(ns) > 1:
        print(f"warning: the folders don't hold the same number of images ({sorted(ns)}), the shares aren't comparable")
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"saved to {args.csv}")


if __name__ == "__main__":
    main()
