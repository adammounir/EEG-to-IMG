"""Collect runs/*/metrics.json into the results table of the proposal (mean +- sd over seeds)."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def fmt(values):
    values = 100 * np.array(values)
    sd = values.std(ddof=1) if len(values) > 1 else 0.0
    return f"{values.mean():.2f} ± {sd:.2f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--scores", default="trial", choices=["trial", "avg_repeats"])
    args = p.parse_args()

    groups = defaultdict(list)
    for f in sorted(args.runs.glob("*/metrics.json")):
        r = json.loads(f.read_text())
        groups[r["encoder"]].append(r)
    if not groups:
        raise SystemExit(f"no metrics.json under {args.runs}")

    n = next(iter(groups.values()))[0][args.split][args.scores]["n_candidates"]
    print(f"{args.split} set, {n} candidate images, {args.scores} scores, in %\n")
    print("| Encoder | Parameters | Top-1 / Top-5 with MSE | Top-1 / Top-5 with CLIP |")
    print("|---|---|---|---|")
    print(f"| Chance level | – | {100 / n:.2f} / {500 / n:.2f} | {100 / n:.2f} / {500 / n:.2f} |")
    for encoder, runs in groups.items():
        cells = []
        for loss in ("mse", "clip"):
            rs = [r[args.split][args.scores] for r in runs if r["loss"] == loss]
            cells.append(f"{fmt([r['top1'] for r in rs])} / {fmt([r['top5'] for r in rs])} (n={len(rs)})" if rs else "–")
        print(f"| {encoder} | {runs[0]['n_params']:,} | {cells[0]} | {cells[1]} |")


if __name__ == "__main__":
    main()
