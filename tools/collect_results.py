"""Collect the small result files into results/, to commit them (runs/, data/ and docs/ are git-ignored).

    python collect_results.py

- results/runs/: every JSON of runs/ (metrics.json of each encoder; reports of refine.py, bridge.py, adapt.py);
- results/generated/<folder>/: the image scores of score.py (scores.json, scores-inception.json);
- results/runs.csv: one row per trained encoder (settings, best epoch, retrieval on test);
- results/images.csv: one row per scored image folder (judge, 2-way with its 95 % interval, top-1, top-5);
- results/benchmark.csv and results/benchmark.md: MindEye's 8 metrics (score.py --benchmark) per folder, and per
  method (mean ± SD over subjects or seeds; subjects better than the plain prediction, Wilcoxon p);
- results/experiments/: the experiment write-ups and their figures (docs/experiments).
The folder is rebuilt each time. Absolute paths to the repository are made relative.
"""
import csv
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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


METRICS = [("pixcorr", "PixCorr ↑"), ("ssim", "SSIM ↑"), ("alexnet2", "AlexNet(2) ↑"), ("alexnet5", "AlexNet(5) ↑"),
           ("inception", "Inception ↑"), ("clip", "CLIP ↑"), ("effnet", "EffNet-B ↓"), ("swav", "SwAV ↓")]
METHODS = {  # dataset -> [(method, folder pattern, group = subject or seed)], the first is the reference "plain"
    "THINGS-EEG2 (10 subjects, 200 test images)": [
        ("E2 plain prediction", r"things-eeg2_clip-vit-h-cnn-clip-seed0-sub(\d)-avg-test"),
        ("E5 snap, K = 20", r"things-eeg2_clip-vit-h-cnn-clip-seed0-sub(\d)-avg-snap20-test"),
        ("E6 MLP correction", r"e6-mlp-sub(\d)"),
        ("E7 DINOv2 route", r"e7-dino-route-sub(\d)"),
        ("E12 DINOv2 encoder + snap", r"e12-dino-snap20-sub(\d)"),
        ("E10 generator-side correction", r"e10-test-sub(\d)\b.*"),
        ("E16 MLP on 5x more pairs", r"e16-mlp-sub(\d)"),
        ("E16 generator-side correction", r"e16-e10-test-sub(\d)\b.*"),
        ("Ceiling: true CLIP embeddings", r"things-eeg2_clip-vit-h-true-test()")],
    "Alljoined (seeds 0-2, 192 test images)": [
        ("E2 plain prediction", r"e6-alljoined-none-seed(\d)"),
        ("E5 snap, K = 20", r"e5-alljoined-snap20-seed(\d)"),
        ("E6 MLP, zero-shot", r"e6-alljoined-mlp-seed(\d)"),
        ("E8 MLP fine-tuned on Alljoined", r"e8-ft-mlp-seed(\d)"),
        ("E9 Euclidean alignment", r"e9-alljoined-ea-seed(\d)"),
        ("E9 alignment + E5 snap", r"e9-alljoined-ea-snap20-seed(\d)"),
        ("E12 DINOv2 encoder + snap", r"e12-alljoined-dino-snap20-seed(\d)"),
        ("E10 generator-side correction", r"e10-alljoined-seed(\d)\b.*"),
        ("E16 MLP, zero-shot", r"e16-alljoined-zeroshot-seed(\d)"),
        ("E16 MLP adapted to Alljoined (E8 choice)", r"e16-alljoined-e8-[\w-]+-seed(\d)"),
        ("E16 MLP from scratch on Alljoined (768 pairs)", r"e16v-alljoined-mlp-seed(\d)"),
        ("E16 generator-side correction", r"e16-e10-alljoined-seed(\d)\b.*"),
        ("Ceiling: true CLIP embeddings", r"alljoined1_clip-vit-h-true-all-test()")]}


def benchmark_table(bench):
    """Markdown tables: per method, mean ± SD over subjects/seeds; then how many beat the plain prediction."""
    from scipy.stats import wilcoxon

    lines = ["# Benchmark: MindEye's 8 metrics", "",
             "PixCorr, SSIM: pixels (425 px). AlexNet(2), AlexNet(5), Inception, CLIP: 2-way identification (chance 0.5). "
             "EffNet-B, SwAV: correlation distance (lower is better). `score.py --benchmark`.", ""]
    for dataset, methods in METHODS.items():
        found = {}
        for name, pattern in methods:
            rows = {m.group(1): r for f, r in bench.items() if (m := re.fullmatch(pattern, f))}
            if rows:
                found[name] = rows
        if not found:
            continue
        lines += [f"## {dataset}", "", "| Method | n | " + " | ".join(h for _, h in METRICS) + " |",
                  "|---|---|" + "---|" * len(METRICS)]
        for name, rows in found.items():
            cells = []
            for k, _ in METRICS:
                v = [r[k] for r in rows.values()]
                mean = sum(v) / len(v)
                sd = (sum((x - mean) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else None
                cells.append(f"{mean:.3f}" + (f" ± {sd:.3f}" if sd is not None else ""))
            lines.append(f"| {name} | {len(rows)} | " + " | ".join(cells) + " |")
        plain_name = methods[0][0]
        if plain_name in found:
            lines += ["", f"Better than the plain prediction (same subjects/seeds), Wilcoxon p when n ≥ 6:", "",
                      "| Method | " + " | ".join(h for _, h in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
            plain = found[plain_name]
            for name, rows in found.items():
                common = sorted(set(rows) & set(plain) - {""})
                if name == plain_name or not common:
                    continue
                cells = []
                for k, _ in METRICS:
                    sign = -1 if k in ("effnet", "swav") else 1
                    d = [sign * (rows[g][k] - plain[g][k]) for g in common]
                    p = f", p = {wilcoxon(d).pvalue:.3f}" if len(d) >= 6 else ""
                    cells.append(f"{sum(x > 0 for x in d)}/{len(d)}{p}")
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += normalised(found, methods[-1][0])
        lines.append("")
    return "\n".join(lines)


LOW, HIGH = ("pixcorr", "ssim", "alexnet2", "alexnet5"), ("inception", "clip", "effnet", "swav")


def normalised(found, ceiling_name):
    """Each metric as % of the way from chance (2-way: 0.5; others: the generated image vs another trial's seen image,
    mean over all folders of the dataset) to the ceiling (images from the true embeddings): 0 % = an unrelated image,
    100 % = what the generator does with the true embedding."""
    if ceiling_name not in found or any(f"{k}_chance" not in r for rows in found.values() for r in rows.values()
                                        for k in ("pixcorr", "ssim", "effnet", "swav")):
        return []
    rows_all = [r for rows in found.values() for r in rows.values()]
    floor = {k: 0.5 for k in ("alexnet2", "alexnet5", "inception", "clip")}
    floor |= {k: sum(r[f"{k}_chance"] for r in rows_all) / len(rows_all) for k in ("pixcorr", "ssim", "effnet", "swav")}
    ceil = next(iter(found[ceiling_name].values()))
    pct = lambda r, k: 100 * (r[k] - floor[k]) / (ceil[k] - floor[k])
    lines = ["", "As % of the way from chance (0 %) to the generator's ceiling with the true embedding (100 %); "
             "chance of PixCorr, SSIM, EffNet-B, SwAV measured on unrelated pairs: "
             + ", ".join(f"{k} {floor[k]:.3f}" for k in ("pixcorr", "ssim", "effnet", "swav")) + ":", "",
             "| Method | " + " | ".join(h.split(" ")[0] for _, h in METRICS) + " | Low level | High level |",
             "|---|" + "---|" * (len(METRICS) + 2)]
    for name, rows in found.items():
        if name == ceiling_name:
            continue
        mean = {k: sum(pct(r, k) for r in rows.values()) / len(rows) for k, _ in METRICS}
        lines.append(f"| {name} | " + " | ".join(f"{mean[k]:.0f} %" for k, _ in METRICS)
                     + f" | **{sum(mean[k] for k in LOW) / 4:.0f} %** | **{sum(mean[k] for k in HIGH) / 4:.0f} %** |")
    return lines


def main():
    for part in ("runs", "generated", "experiments"):  # only what it rebuilds: other folders (teammates' branches) stay
        if (OUT / part).exists():
            shutil.rmtree(OUT / part)
    runs, images = [], []
    for src in sorted((ROOT / "runs").rglob("*.json")):
        if "synthetic" in src.relative_to(ROOT / "runs").parts:
            continue
        m = copy_json(src, OUT / src.relative_to(ROOT))
        if src.name == "metrics.json":
            runs.append(run_row(src, m))
    for src in sorted((ROOT / "data" / "generated").glob("*/scores*.json")):
        images.append(image_row(src, copy_json(src, OUT / "generated" / src.parent.name / src.name)))
    bench = {}
    for src in sorted((ROOT / "data" / "generated").glob("*/benchmark.json")):
        bench[src.parent.name] = copy_json(src, OUT / "generated" / src.parent.name / src.name)
    write_csv(OUT / "runs.csv", runs)
    write_csv(OUT / "images.csv", images)
    if bench:
        write_csv(OUT / "benchmark.csv", [{"folder": f, **r} for f, r in bench.items()])
        (OUT / "benchmark.md").write_text(benchmark_table(bench))
    if (ROOT / "docs" / "experiments").exists():
        shutil.copytree(ROOT / "docs" / "experiments", OUT / "experiments")
        print(f"results/experiments: {len(list((OUT / 'experiments').glob('*.md')))} write-ups")


if __name__ == "__main__":
    main()
