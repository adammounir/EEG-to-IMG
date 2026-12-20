# Results

Committed metrics, summaries, and experiment write-ups used in the [final report](../docs/report/main.pdf). Raw checkpoints (`runs/`) and generated PNGs (`data/generated/`) are git-ignored; their JSON scores and CSV summaries are tracked here.

## Summary tables

- [benchmark.md](benchmark.md) / [benchmark.csv](benchmark.csv) — MindEye's 8 reconstruction metrics (PixCorr, SSIM, AlexNet(2/5), Inception, CLIP, EffNet-B, SwAV) and chance-to-ceiling percentages across methods and datasets.
- [images.csv](images.csv) — DINOv2-large image-identification scores (`two_way`, `top1`, `top5`, 95% bootstrap intervals) for every generated folder.
- [runs.csv](runs.csv) — Training and retrieval metrics (`top1`, `top5`, `inv_norm_rank`) across encoder runs.

## Folders

| Folder | Contents |
|---|---|
| [experiments/](experiments/README.md) | Detailed write-ups for experiments **E1–E16**, plus supporting figure grids (`figures/`) and vector-analysis JSONs (`E15-generator-cosines.json`, `E16-vectors.json`). |
| [crossfit/](crossfit/README.md) | Metrics from the 50 cross-fitted THINGS-EEG2 fold encoders (`crossfit/`) and refiner comparison on validation vs. cross-fitted pairs (`crossfit-refine/`). |
| [combine-datasets/](combine-datasets/README.md) | Joint training and THINGS-EEG2 → Alljoined-1 transfer runs (`combo/`, `transfer/`). |
| [transfer-eeg1/](transfer-eeg1/README.md) | Pre-training on THINGS-EEG1 (48 subjects) and fine-tuning on THINGS-EEG2 and Alljoined-1 (`transfer/`). |
| `generated/` | Per-run `scores.json` and `benchmark.json` files collected by `tools/collect_results.py` from `data/generated/`. |
