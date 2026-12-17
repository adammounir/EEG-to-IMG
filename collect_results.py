"""Collect the small result files into results/, to commit them (runs/, data/ and docs/ are git-ignored).

    python collect_results.py

- results/runs/: every JSON of runs/ (metrics.json of each encoder; reports of refine.py, bridge.py, adapt.py);
- results/generated/<folder>/: the image scores of score.py (scores.json, scores-inception.json);
- results/runs.csv: one row per trained encoder (settings, best epoch, retrieval on test);
- results/images.csv: one row per scored image folder (judge, 2-way with its 95 % interval, top-1, top-5);
- results/experiments/: the experiment write-ups and their figures (docs/experiments).
The folder is rebuilt each time. Absolute paths to the repository are made relative.
"""
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def copy_json(src, dst):
    """Copy a JSON file, with absolute repository paths made relative."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = src.read_text().replace(f"{ROOT}/", "")
    if "/home/" in text or "/Users/" in text:
        print(f"warning: {dst.relative_to(ROOT)} still holds an absolute path")
    dst.write_text(text)
    return json.loads(text)


def run_row(path, m):
    """Settings and test retrieval of one encoder (metrics.json)."""
    a, test = m.get("args", {}), m.get("test", {})
    window = a.get("window")
    return {"run": str(path.parent.relative_to(ROOT / "runs")), "data": a.get("data"), "targets": a.get("targets"),
            "encoder": m.get("encoder"), "loss": m.get("loss"), "seed": m.get("seed"), "subject": m.get("subject"),
            "n_channels": len(a["channels"]) if a.get("channels") else "all",
            "window_s": f"{window[0]:g}-{window[1]:g}" if window else "all", "align": a.get("align", False),
            "no_zscore": a.get("no_zscore", False), "best_epoch": m.get("best_epoch"),
            "test_trial_top1": test.get("trial", {}).get("top1"), "test_trial_top5": test.get("trial", {}).get("top5"),
            "test_avg_top1": test.get("avg_repeats", {}).get("top1"),
            "test_avg_top5": test.get("avg_repeats", {}).get("top5"),
            "n_test_images": test.get("trial", {}).get("n_candidates")}


def image_row(path, s):
    """Scores of one folder of generated images (score.py)."""
    lo, hi = s.get("two_way_ci", (None, None))  # older files have no interval
    return {"folder": path.parent.name, "judge": s.get("judge", "dino"), "data": s.get("data"), "n": s["n"],
            "two_way": s["two_way"], "two_way_lo": lo, "two_way_hi": hi, "top1": s.get("top1"), "top5": s.get("top5"),
            "cos_own": s.get("cos_own"), "cos_other": s.get("cos_other")}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{path.relative_to(ROOT)}: {len(rows)} rows")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    runs, images = [], []
    for src in sorted((ROOT / "runs").rglob("*.json")):
        if "synthetic" in src.relative_to(ROOT / "runs").parts:
            continue
        m = copy_json(src, OUT / src.relative_to(ROOT))
        if src.name == "metrics.json":
            runs.append(run_row(src, m))
    for src in sorted((ROOT / "data" / "generated").glob("*/scores*.json")):
        images.append(image_row(src, copy_json(src, OUT / "generated" / src.parent.name / src.name)))
    write_csv(OUT / "runs.csv", runs)
    write_csv(OUT / "images.csv", images)
    if (ROOT / "docs" / "experiments").exists():
        shutil.copytree(ROOT / "docs" / "experiments", OUT / "experiments")
        print(f"results/experiments: {len(list((OUT / 'experiments').glob('*.md')))} write-ups")


if __name__ == "__main__":
    main()
