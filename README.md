# EEG-to-IMG: Learning to Correct EEG Embeddings for Image Generation

Deep Learning course project — CentraleSupélec, MSc AI (Julien Pigeon, Adam Mounir, Kenzo Dubreuil).

**Report:** [docs/report/main.pdf](docs/report/main.pdf) (LaTeX source in [docs/report/](docs/report/)) · **Presentation video:** [YouTube](https://www.youtube.com/watch?v=oKtGLLAkAak) (Manim code in [video/](video/README.md)) · **Results & experiment logs:** [results/README.md](results/README.md)

![Pipeline overview: learning to correct the CLIP vector between frozen EEG encoder and SDXL-Turbo generator](docs/report/fig/pipeline.png)

*Figure 1 — An encoder (`ShallowCNN`) maps 1 s of EEG to a CLIP ViT-H/14 embedding (the plain vector), from which a frozen SDXL-Turbo + IP-Adapter generator produces an image. We insert a residual MLP trained on the encoder's out-of-sample errors between them. Right: THINGS-EEG2 test image (subject 4) generated from the plain vector vs. after MLP correction, with the same starting noise.*

## Overview

EEG-to-image pipelines encode the brain response to a viewed image into a CLIP ViT-H/14 embedding and pass it to a frozen diffusion generator (SDXL-Turbo + IP-Adapter). We show that a substantial share of the reconstruction gap occurs at the interface between the two models: information learned by the EEG encoder (`ShallowCNN`) is not fully exposed in the vector read by the generator.

Keeping both the encoder and generator frozen, we train a residual **MLP correction** on the encoder's out-of-sample errors `(plain vector, true CLIP embedding)` — first on validation pairs (~30k) and then on 5× more pairs (~162k) generated via 5-fold **cross-fitting** without new recordings.

### Headline results

Evaluation of generated test images against target stimuli (mean over 10 subjects on THINGS-EEG2, 200 test images; 3 seeds on Alljoined-1, 192 test images). Full tables and experiment write-ups (E1–E16) live in [results/](results/README.md) and [results/benchmark.md](results/benchmark.md).

| Dataset & method | Alex(2) ↑ | Alex(5) ↑ | Incep ↑ | CLIP ↑ | Eff ↓ | SwAV ↓ | DINOv2 2-way ↑ | DINOv2 Top-1 (%) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **THINGS-EEG2** — Plain vector | 0.716 | 0.783 | 0.645 | 0.666 | 0.942 | 0.624 | 0.636 | 3.8 |
| **THINGS-EEG2** — Snapping (K=20) | 0.713 | 0.800 | 0.696 | 0.735 | **0.897** | **0.578** | 0.714 | 7.1 |
| **THINGS-EEG2** — MLP, 30k pairs | **0.762** | 0.840 | 0.706 | 0.753 | 0.910 | 0.589 | 0.724 | **7.8** |
| **THINGS-EEG2** — MLP, 162k pairs (cross-fit) | 0.753 | **0.843** | **0.715** | **0.758** | 0.908 | 0.584 | **0.738** | **7.8** |
| *THINGS-EEG2 — True CLIP embedding (ceiling)* | *0.931* | *0.991* | *0.999* | *1.000* | *0.388* | *0.267* | *1.000* | *97.5* |
| **Alljoined-1** — Plain vector | 0.641 | 0.701 | 0.623 | 0.647 | 0.946 | 0.567 | 0.633 | 2.6 |
| **Alljoined-1** — Snapping (K=20) | 0.664 | 0.745 | 0.685 | 0.692 | **0.876** | **0.514** | **0.712** | **4.9** |
| **Alljoined-1** — MLP, 768 pairs | **0.689** | **0.777** | **0.691** | **0.714** | 0.918 | 0.556 | 0.711 | 4.7 |
| *Alljoined-1 — True CLIP embedding (ceiling)* | *0.920* | *0.981* | *0.996* | *0.999* | *0.425* | *0.244* | *0.999* | *84.9* |

## Setup

Needs an NVIDIA GPU (tested on RTX 5070 Ti locally and RTX 5080 / 2080 Ti / GTX 1080 Ti on CentraleSupélec's DCE cluster), Linux or WSL, Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/), and [uv](https://docs.astral.sh/uv/). The environment in `uv.lock` uses Python 3.12, PyTorch 2.11 (CUDA 13.0), NeuralBench, and Diffusers.

Once per machine, from the repo root:

```bash
printf 'UID=%s\nGID=%s\nREPO_DIR=%s\n' "$(id -u)" "$(id -g)" "$PWD" > .env   # your user and the repo path
mkdir -p ~/.neuralbench ~/.cache/huggingface ~/.cache/neuralset              # shared with the containers
uv sync                                                # local environment (.venv)
docker compose build                                   # rebuild when pyproject.toml or uv.lock change
docker compose run --rm job pytest tests               # run the unit tests (~1 min)
```

**Local and Docker see the same files at the same paths.** Containers mount the repo at its host path and share `~/.neuralbench`, `~/.cache/huggingface`, and `~/.cache/neuralset`. Keep data, caches, and run outputs inside `data/` and `runs/` (both git-ignored).

Any command below runs either with `uv run <command>` on the host, or `docker compose run --rm job <command>` in a container (add `-d --name <name>` to run in the background). For SLURM cluster runs on DCE, see [jobs/dce/README.md](jobs/dce/README.md).

## Data

Done once. The first NeuralBench command prompts for three folders — answer with full paths inside the repo:

```
CACHE_DIR: <repo>/data/neuralbench/cache
SAVE_DIR:  <repo>/data/neuralbench/results
DATA_DIR:  <repo>/data/neuralbench/data
WANDB_HOST: (leave empty)
```

Run this first command in the foreground (`uv run ...` or `docker compose run --rm -it job ...`); answers are saved to `~/.neuralbench/config.json`.

**Alljoined-1** (with CLIP ViT-H/14 or DINOv2-large targets):

```bash
uv run neuralbench eeg image --dataset xu2024alljoined --download   # ~5 GB, no GPU needed
uv run neuralbench eeg image --dataset xu2024alljoined --prepare
uv run python src/prepare_data.py --clip --out data/alljoined1_clip-vit-h.pt
```

**THINGS-EEG2** (with CLIP ViT-H/14 targets, the image embedding IP-Adapter reads):

```bash
mkdir -p data/neuralbench/data/THINGS-images    # skips the full THINGS archive (not needed for THINGS-EEG2)
uv run neuralbench eeg image --dataset gifford2022 --download   # ~117 GB from Figshare
docker compose run -d --name prep-things job python src/prepare_data.py --dataset gifford2022 --clip --out data/things-eeg2_clip-vit-h.pt
```

`prepare_data.py` extracts in its own process with `--workers 6` within Docker's 50 GB RAM / 20 CPU cap (`compose.yaml`). All splits are by image (never by trial), so test images are never seen during training.

## Reproducing the main pipeline

### 1. Train EEG encoders

```bash
# Quick smoke test on synthetic data (no download required)
python src/train.py --data synthetic --epochs 3

# THINGS-EEG2: one ShallowCNN per subject, CLIP ViT-H/14 targets, save test predictions
python src/train.py --data data/things-eeg2_clip-vit-h.pt --encoder cnn --loss clip --seed 0 --subject 0 1 2 3 4 5 6 7 8 9 --save-preds

# Alljoined-1: 3 seeds
python src/train.py --data data/alljoined1_clip-vit-h.pt --encoder cnn --loss clip --seed 0 1 2 --save-preds
```

Each run writes `runs/<dataset>/<encoder>-<loss>-seed<seed>[-sub<subject>]/` with `metrics.json`, `model.pt`, and `test_preds.pt` (when `--save-preds` is set).

### 2. Learn the MLP correction (validation pairs and cross-fitting)

**Validation pairs only (~30k pairs, E6):**

```bash
python src/refine.py \
  --things-runs runs/things-eeg2_clip-vit-h/cnn-clip-seed0-sub{0..9} \
  --alljoined-runs runs/alljoined1_clip-vit-h/cnn-clip-seed{0,1,2}
```

**5× more pairs via 5-fold cross-fitting (~162k pairs, E16):**

```bash
# For each subject s in 0..9 and fold k in 0..4 (parallelized on SLURM in jobs/dce/crossfit.sh):
python src/crossfit.py fold --data data/things-eeg2_clip-vit-h.pt --subject 0 --fold 0 --out /tmp/sub0-fold0.pt
python src/train.py --data /tmp/sub0-fold0.pt --seed 0 --out runs/crossfit/sub0/fold0

# Fit and evaluate refiners on validation vs. cross-fitted pairs, and run the E16 pair-count/architecture study:
python src/crossfit.py fit --data data/things-eeg2_clip-vit-h.pt --runs runs/crossfit --out runs/crossfit-refine
python experiments/mlp_study.py pairs --runs runs/things-eeg2_clip-vit-h/cnn-clip-seed0-sub{0..9} --crossfit runs/crossfit
python experiments/mlp_study.py grid --alljoined-runs runs/alljoined1_clip-vit-h/cnn-clip-seed{0,1,2}
```

**Alljoined-1 from-scratch / adapted MLP (768 cross-fitted pairs, E8 & E16):** see `experiments/adapt.py` (`python experiments/adapt.py --help`).

### 3. Generate images

Frozen SDXL-Turbo (1 step, 512 px) with the ViT-H IP-Adapter, empty prompt, fixed starting noise:

```bash
# Ceiling: true CLIP embeddings of the test images
python src/generate.py --data data/things-eeg2_clip-vit-h.pt --n 200

# Plain EEG predictions (averaged over test repeats)
python src/generate.py --data data/things-eeg2_clip-vit-h.pt --n 200 \
  --run runs/things-eeg2_clip-vit-h/cnn-clip-seed0-sub0 --average

# Snapping (K = 20 nearest training embeddings)
python src/generate.py --data data/things-eeg2_clip-vit-h.pt --n 200 \
  --run runs/things-eeg2_clip-vit-h/cnn-clip-seed0-sub0 --average --snap 20

# MLP-corrected embeddings (from refine.py or mlp_study.py)
python src/generate.py --data data/things-eeg2_clip-vit-h.pt --n 200 \
  --embeddings runs/things-eeg2_clip-vit-h/cnn-clip-seed0-sub0/refined-e16.pt
```

### 4. Score generated images & rebuild report figures

```bash
# Independent DINOv2-large evaluation (2-way identification, top-1/5, 95% bootstrap CIs -> scores.json)
python src/score.py --data data/things-eeg2_clip-vit-h.pt data/generated/<folder>

# MindEye's 8 standard reconstruction metrics (-> benchmark.json)
python src/score.py --benchmark --data data/things-eeg2_clip-vit-h.pt data/generated/<folder>

# Brain share: EEG contribution between a shuffled-EEG floor and the true-embedding ceiling
python src/score.py --data data/things-eeg2_clip-vit-h.pt --benchmark --floor 10 data/generated/<folder>
python experiments/brain_share.py --benchmark --true data/generated/things-eeg2_clip-vit-h-true-test data/generated/<folder>

# Rebuild the report figures (docs/report/fig/{pipeline,examples,pairs}.pdf)
python docs/report/make_figures.py
```

## Protocol summary

- **Input:** 63 electrodes (THINGS-EEG2) or 64 electrodes (Alljoined-1) × 120 samples (0–1 s post-onset at 120 Hz), with NeuralBench preprocessing (0.1–75 Hz band-pass, 50/60 Hz notch, robust scaling, clamp at 20).
- **Targets:** CLIP ViT-H/14 (1024-d, `--clip`) for generation, or DINOv2-large (1024-d) for target-space comparisons. Standardized per dimension with train statistics (`--no-zscore` disables).
- **Split:** Strictly by image (no image shared across train, val, and test).
- **Contrastive loss (`ClipLoss`):** Learned temperature; duplicate images within a batch (repeats or other subjects) are masked out as negatives.
- **Metrics:** Per-trial and repeat-averaged (`avg_repeats`) cosine retrieval, independent DINOv2-large 2-way / top-k identification on generated images, and MindEye's 8 metrics (PixCorr, SSIM, AlexNet(2), AlexNet(5), Inception, CLIP, EffNet-B, SwAV).

## Codebase structure

### Core library & main pipeline (`src/`)

| File | Role |
|---|---|
| [src/prepare_data.py](src/prepare_data.py) | Extracts NeuralBench datasets into a single `.pt` file (EEG, image IDs, subjects, CLIP or DINOv2 targets, channel names). |
| [src/data.py](src/data.py) | `.pt` loader (with memory-mapping), split leakage checks, subject/channel/time selection, Euclidean alignment, target z-scoring, synthetic data. |
| [src/models.py](src/models.py) | EEG encoders (`ShallowCNN`, `EEGTransformer`, `MapCNN`, optional `SubjectLayer`), registered in `MODELS`. |
| [src/losses.py](src/losses.py) | `CosineMSE`, `ClipLoss` (learned temperature, duplicate-image masking), and `MixedLoss`, registered in `LOSSES`. |
| [src/metrics.py](src/metrics.py) | Top-k and inverse-normalized-rank retrieval, repeat averaging. |
| [src/occlusion.py](src/occlusion.py) | Spatial (scalp region) and temporal (100 ms window) occlusion maps and `map_weights` for `MapCNN` (E3, E4, E13). |
| [src/train.py](src/train.py) | Training loop (`encoder × loss × seed × subject`) with AdamW, gradient clipping, early stopping on val top-5, `--stream`, and `--init`. |
| [src/crossfit.py](src/crossfit.py) | 5-fold cross-fitting on THINGS-EEG2 training images to produce 5× more out-of-sample pairs for correction training. |
| [src/refine.py](src/refine.py) | Embedding-space correction networks (residual `MLP`, ridge regression, conditional diffusion prior). |
| [src/generate.py](src/generate.py) | Image generation from true, EEG-predicted, snapped (`--snap`), or corrected (`--embeddings`) CLIP ViT-H/14 vectors via SDXL-Turbo + IP-Adapter (plus `--control shuffle\|mean`). |
| [src/score.py](src/score.py) | DINOv2-large 2-way/top-k evaluation with 95% bootstrap intervals, `--benchmark` for MindEye's 8 metrics, and `--floor` for shuffled-EEG baselines. |

### Experiments & ablations (`experiments/`)

| File | Role |
|---|---|
| [experiments/mlp_study.py](experiments/mlp_study.py) | E16 study: scaling the MLP across pair counts (10k–162k), widths, depths, dropout, and loss weights. |
| [experiments/adapt.py](experiments/adapt.py) | Adapting and training the correction network on Alljoined-1 with cross-validated predictions (E8). |
| [experiments/brain_share.py](experiments/brain_share.py) | Measures the EEG share of each image score between a shuffled-EEG floor and the true-embedding ceiling. |
| [experiments/bridge.py](experiments/bridge.py) | Decode EEG into DINOv2, then translate DINOv2 → CLIP with an image-only mapper (E7). |
| [experiments/invert.py](experiments/invert.py) | Generator-side correction via test-time optimization or a learned generator emulator (E10). |
| [experiments/combine_data.py](experiments/combine_data.py) | Merges two prepared datasets on their common electrodes for joint training / transfer experiments. |

### Utilities (`tools/`)

| File | Role |
|---|---|
| [tools/summarize.py](tools/summarize.py) | Aggregates `runs/*/metrics.json` into mean ± SD summary tables across seeds. |
| [tools/collect_results.py](tools/collect_results.py) | Collects run JSONs, image scores, and benchmark tables into `results/` (`runs.csv`, `images.csv`, `benchmark.csv/.md`). |

### Repository layout

```
├── README.md                  <- Project overview, headline results, setup, and commands.
├── pyproject.toml / uv.lock   <- Locked Python 3.12 + PyTorch 2.11 (cu130) + NeuralBench + Diffusers environment.
├── Dockerfile / compose.yaml  <- GPU container setup (`job` and `jupyter` services; 50 GB RAM, 20 CPUs).
├── .env.example               <- Template for UID, GID, REPO_DIR, and optional HF_TOKEN.
├── src/                       <- Core library & main pipeline (data, models, losses, train, crossfit, refine, generate, score).
├── experiments/               <- Ablations, scaling studies, dataset transfer, and shuffled-EEG controls.
├── tools/                     <- Result aggregation scripts (`summarize.py`, `collect_results.py`).
├── tests/
│   └── test_basics.py         <- Unit and end-to-end synthetic tests (`pytest tests`).
├── jobs/dce/                  <- SLURM batch scripts for CentraleSupélec's DCE cluster (see jobs/dce/README.md).
├── results/                   <- Committed metrics, CSV/MD summaries, and E1–E16 write-ups (see results/README.md).
├── docs/report/               <- Final CVPR-format LaTeX report (`main.tex`, `main.pdf`, `sec/`, `fig/`, `make_figures.py`).
├── video/                     <- Manim code, voice-sync cues, and assets for the presentation video (see video/README.md).
├── data/                      <- Git-ignored: downloaded datasets, `.pt` files, and generated images.
└── runs/                      <- Git-ignored: checkpoints (`model.pt`), `metrics.json`, and saved predictions.
```
