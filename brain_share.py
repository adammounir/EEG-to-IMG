"""Brain share: the part of the image score that comes from the EEG, between a floor and the true-embedding ceiling.

    python brain_share.py --true data/generated/things-eeg2_clip-vit-h-true-test \
        --floor data/generated/things-eeg2_clip-vit-h-cnn-clip-seed0-sub0-avg-shuffle-test \
        data/generated/things-eeg2_clip-vit-h-cnn-clip-seed0-sub*-avg-test

Each folder holds the scores.json of score.py. For each EEG folder:

    brain share = (2-way EEG - floor) / (2-way true - floor)

0 means the images are no closer to their own seen image than an unrelated image is; 1 means as close as the
images made from the true CLIP embeddings. The floor is the mean 2-way of the --floor folders (generate.py
--control shuffle: images from the embedding of another image); without --floor it is chance, 0.5. The interval
comes from the 95 % interval of the EEG 2-way only (the ceiling and the floor are held fixed). Works on the
copies in results/generated too. Folders are only comparable on the same images (same n).
"""
import argparse
import csv
import json
from pathlib import Path


def read_scores(folder, judge="dino"):
    """The scores.json (scores-<judge>.json) of a folder written by score.py."""
    path = folder / ("scores.json" if judge == "dino" else f"scores-{judge}.json")
    if not path.exists():
        raise SystemExit(f"no {path}: run score.py on {folder}")
    return json.loads(path.read_text())


def brain_share(eeg, true, floor=0.5):
    """(eeg - floor) / (true - floor), for a 2-way score or one end of its interval."""
    if true <= floor:
        raise ValueError(f"the ceiling ({true:.3f}) is not above the floor ({floor:.3f})")
    return (eeg - floor) / (true - floor)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path, help="folders of images generated from EEG predictions")
    p.add_argument("--true", required=True, type=Path, help="folder of images generated from the true embeddings")
    p.add_argument("--floor", nargs="*", type=Path, default=[],
                   help="folders from generate.py --control shuffle (default: chance, 0.5)")
    p.add_argument("--judge", default="dino", choices=["dino", "inception"])
    p.add_argument("--csv", type=Path, default=None, help="also write the table here")
    args = p.parse_args()

    true = read_scores(args.true, args.judge)
    floors = [read_scores(f, args.judge) for f in args.floor]
    floor = sum(s["two_way"] for s in floors) / len(floors) if floors else 0.5
    ns = {true["n"], *(s["n"] for s in floors)}
    print(f"ceiling {true['two_way']:.3f} ({args.true.name}), floor {floor:.3f} "
          + (f"(mean of {len(floors)} control folders)" if floors else "(chance)"))

    rows = []
    for folder in args.folders:
        s = read_scores(folder, args.judge)
        ns.add(s["n"])
        lo, hi = s.get("two_way_ci", (s["two_way"], s["two_way"]))
        rows.append({"folder": folder.name, "n": s["n"], "two_way": s["two_way"], "floor": floor,
                     "ceiling": true["two_way"], "brain_share": brain_share(s["two_way"], true["two_way"], floor),
                     "brain_share_lo": brain_share(lo, true["two_way"], floor),
                     "brain_share_hi": brain_share(hi, true["two_way"], floor)})
        r = rows[-1]
        print(f"{folder.name}: 2-way {r['two_way']:.3f}  brain share {r['brain_share']:.2f} "
              f"[{r['brain_share_lo']:.2f}, {r['brain_share_hi']:.2f}]")
    if len(ns) > 1:
        print(f"warning: the folders don't hold the same number of images ({sorted(ns)}), the shares aren't comparable")
    if len(rows) > 1:
        print(f"mean brain share over {len(rows)} folders: {sum(r['brain_share'] for r in rows) / len(rows):.2f}")
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"saved to {args.csv}")


if __name__ == "__main__":
    main()
