# EEG-to-IMG

An experimental project mapping EEG signals to the images participants were looking at. Two EEG encoders written from scratch, a CNN and a small Transformer, trained to map 1 s of EEG to the DINOv2 vector of the image being viewed, with an MSE or a CLIP loss. Data and reference score come from [NeuralBench](https://facebookresearch.github.io/neuroai/neuralbench/index.html) (Alljoined-1). Deep Learning course project, CentraleSupélec.

## Setup

Needs an NVIDIA GPU (tested on an RTX 5070 Ti), Linux or WSL, Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/), and [uv](https://docs.astral.sh/uv/). The image installs the environment of `uv.lock`: Python 3.12, PyTorch 2.11 with CUDA 13.0 (RTX 20xx to 50xx), NeuralBench.

Once per machine, from the repo root:

```bash
printf 'UID=%s\nGID=%s\nREPO_DIR=%s\n' "$(id -u)" "$(id -g)" "$PWD" > .env   # your user and the repo path
mkdir -p ~/.neuralbench ~/.cache/huggingface ~/.cache/neuralset              # shared with the containers
uv sync                                                # local environment (.venv), for the notebook kernel
docker compose build                                   # rebuild when pyproject.toml or uv.lock change
docker compose run --rm job pytest tests               # ~1 min
```

**Local and Docker see the same files at the same paths.** Containers mount the repo at its real path, and share your NeuralBench settings (`~/.neuralbench`) and model caches (`~/.cache/huggingface`, `~/.cache/neuralset`). So anything done with `uv run` on the host works in a container, and the reverse. Keep data, caches and results inside the repo's `data/` folder (git-ignored). A path outside the repo or these folders is not visible in the containers.

Jupyter: open [notebooks/explore.ipynb](notebooks/explore.ipynb) in VS Code with the `.venv` kernel, or run JupyterLab in a container:

```bash
docker compose up -d jupyter                           # http://localhost:8888, restarts with the machine
docker compose logs jupyter | grep token               # the login link
docker compose stop jupyter
```

Background jobs (they keep running when you close the terminal):

```bash
docker compose run -d --name cnn-clip job python train.py --data data/alljoined1_dinov2-large.pt --encoder cnn --loss clip --seed 0
docker logs -f cnn-clip                                # follow; Ctrl-C stops following, not the job
docker ps                                              # running jobs
docker rm cnn-clip                                     # once finished
```

Any command below runs either way: `uv run <command>` on the host, or `docker compose run --rm job <command>` in a container (add `-d --name <name>` for the background).

## Data

Done once. The first NeuralBench command asks for three folders; answer with folders inside the repo, written with the full path:

```
CACHE_DIR: <repo>/data/neuralbench/cache
SAVE_DIR:  <repo>/data/neuralbench/results
DATA_DIR:  <repo>/data/neuralbench/data
WANDB_HOST: (leave empty)
```

where `<repo>` is the output of `pwd` in the repo root. Do this first run in the foreground (`uv run ...`, or `docker compose run --rm -it job ...`): a background container cannot answer the questions. The answers are saved in `~/.neuralbench/config.json`.

```bash
uv run neuralbench eeg image --dataset xu2024alljoined --download   # ~5 GB, no GPU needed
uv run neuralbench eeg image --dataset xu2024alljoined --prepare    # computes the DINOv2 vectors on the GPU
uv run python prepare_data.py --out data/alljoined1_dinov2-large.pt
```

The `.pt` file is all `train.py` needs. It also holds the EEG channel names, for the scalp maps.

THINGS-EEG2 with CLIP ViT-H/14 targets, the image embedding IP-Adapter takes (`--prepare` also computes DINOv2 vectors, which `--clip` replaces):

```bash
mkdir -p data/neuralbench/data/THINGS-images    # skips the full THINGS database: it needs a license password and isn't used here
uv run neuralbench eeg image --dataset gifford2022 --download   # 117 GB from Figshare, more while unzipping
docker compose run -d --name prep-things job python prepare_data.py --dataset gifford2022 --clip --out data/things-eeg2_clip-vit-h.pt
```

No `neuralbench --prepare` here: `prepare_data.py` extracts in its own process. `--prepare` hands the work to background workers and returns at once, so chained with `&&` both extractions ran together and filled the 61 GB of RAM. In Docker, jobs are capped at 50 GB and 20 cores; `--workers 6` processes 6 recordings at once within that cap (`compose.yaml`).

Reference score from the same cache: `neuralbench eeg image --dataset xu2024alljoined -m eegnet`.

## Train

```bash
python train.py --data synthetic --epochs 3                                    # no download needed
python train.py --data data/alljoined1_dinov2-large.pt --encoder cnn --loss clip --seed 0
python train.py --data data/alljoined1_dinov2-large.pt --encoder cnn transformer --loss mse clip --seed 0 1 2
python train.py --data data/things-eeg2_clip-vit-h.pt --subject 0 1 2         # one model per subject
python summarize.py --runs runs/alljoined1_dinov2-large                        # results table, mean ± sd over seeds
```

Each run writes `runs/<data file name>/<encoder>-<loss>-seed<seed>[-sub<subject>]/` with `metrics.json` (args, history, val and test scores) and `model.pt`. Add `--save-preds` to keep the test predictions for figures (retrieved images, errors).

## Generate

From the true CLIP embeddings of the seen images, the best case (needs a file made with `prepare_data.py --clip`):

```bash
python generate.py --data data/things-eeg2_clip-vit-h.pt --n 32     # data/generated/<name>-true-test/: one PNG per image, grid.jpg (seen | generated)
```

From the EEG predictions of a run trained on the same file with `--save-preds` (test images only):

```bash
python train.py --data data/alljoined1_clip-vit-h.pt --encoder cnn --loss clip --seed 0 --save-preds
python generate.py --data data/alljoined1_clip-vit-h.pt --n 32 --run runs/alljoined1_clip-vit-h/cnn-clip-seed0            # first test trial of each image
python generate.py --data data/alljoined1_clip-vit-h.pt --n 32 --run runs/alljoined1_clip-vit-h/cnn-clip-seed0 --average  # mean of all its test trials
```

The losses only fix the direction of a prediction, so `generate.py` undoes the z-scoring and gives it the mean norm of the true embeddings. Output in `data/generated/<name>-<run name>[-avg]-test/`.

Frozen SDXL-Turbo (1 step, 512 px) with the ViT-H IP-Adapter, empty prompt, the same starting noise for every image.

## Score

How close the generated images are to the seen ones, measured with DINOv2-large, which the pipeline doesn't use (CLIP would judge it with its own ruler):

```bash
python score.py --data data/things-eeg2_clip-vit-h.pt data/generated/things-eeg2_clip-vit-h-true-test data/generated/things-eeg2_clip-vit-h-cnn-clip-seed0-sub0-avg-test
```

Per folder: `two_way`, the share of other seen images a generated image is less similar to than to its own (2-way identification over all pairs, chance 0.5); top-1 / top-5 among the folder's seen images; mean cosine with its own seen image and with the others. Written to `<folder>/scores.json`. Compare folders generated with the same `--n` only.

Each score comes with a 95 % interval from resampling the images (bootstrap).

## Brain share

How much of an image score comes from the EEG: `(score − floor) / (ceiling − floor)`, between 0 (no closer to its own seen image than to another one) and 1 (as close as the images made from the true embeddings, the ceiling). The floor is the score of the same images paired with other seen images, i.e. of images made from shuffled EEG: every image starts from the same noise, so the image of another image's EEG is that image's generated image, and `score.py --floor K` measures it over K pairings without generating anything. It holds what the generator gives any image (style, framing, colours). It matters most for the metrics without a chance level (PixCorr, SSIM, EffNet-B, SwAV), and each method gets its own: a method that only makes images more realistic raises its floor as much as its score.

```bash
# DINOv2 2-way
python score.py --data data/things-eeg2_clip-vit-h.pt --floor 100 data/generated/things-eeg2_clip-vit-h-*-test
python brain_share.py --true data/generated/things-eeg2_clip-vit-h-true-test \
    data/generated/things-eeg2_clip-vit-h-cnn-clip-seed0-sub*-avg-test
# MindEye's 8 metrics, grouped into low-level (PixCorr, SSIM, AlexNet(2), AlexNet(5)) and high-level (Inception, CLIP, EffNet-B, SwAV)
python score.py --data data/things-eeg2_clip-vit-h.pt --benchmark --floor 10 data/generated/things-eeg2_clip-vit-h-*-test
python brain_share.py --benchmark --true data/generated/things-eeg2_clip-vit-h-true-test \
    data/generated/things-eeg2_clip-vit-h-cnn-clip-seed0-sub*-avg-test --csv results/brain-share-e2.csv
```

`generate.py --control shuffle` makes the shuffled-EEG images for real (to check the shortcut, or with another generator); `brain_share.py --floor <folders>` then uses them. `generate.py --control mean` makes the same image, from the mean training embedding, for every seen image: its 2-way is 0.5 by construction, so it shows what the decoder produces without any EEG, not a floor. The interval of a 2-way brain share comes from the EEG 2-way only.

## Occlusion maps

Which parts of the EEG drive the prediction and the generated image: one scalp region or one 100 ms window at a time is replaced, in every test trial of the run's subject, by the same part of a trial of another image (`--fill swap`) or by zeros (`--fill zero`). The map is the drop in 2-way identification, for the CLIP prediction (encoder map) and for the generated image scored with DINOv2 (generation map).

```bash
python occlusion.py --data data/things-eeg2_clip-vit-h.pt --run runs/things-eeg2_clip-vit-h/cnn-clip-seed0-sub0 --encoder-only  # ~1 min on CPU
python occlusion.py --data data/things-eeg2_clip-vit-h.pt --run runs/things-eeg2_clip-vit-h/cnn-clip-seed0-sub0                 # + images: 21 × 200
```

Results in `<run>/occlusion-<fill>.json` (means, drops, intervals) and `.pt` (per-image scores).

| File | Content |
|---|---|
| `models.py` | `ShallowCNN`, `EEGTransformer` |
| `losses.py` | `CosineMSE`, `ClipLoss` (learned temperature) |
| `metrics.py` | top-k retrieval among the test images, averaging of repeated trials |
| `data.py` | dataset file format, synthetic data, target standardisation |
| `train.py` | AdamW, gradient clipping, early stopping on val top-5 |
| `prepare_data.py` | NeuralBench loaders to one `.pt` file |
| `summarize.py` | collects `runs/` into the table of the proposal |
| `generate.py` | images from true or EEG-predicted CLIP ViT-H/14 embeddings, frozen SDXL-Turbo + IP-Adapter |
| `score.py` | DINOv2 2-way identification of generated vs seen images, bootstrap intervals; `--benchmark`: MindEye's 8 metrics (PixCorr, SSIM, AlexNet(2/5), Inception, CLIP, EffNet-B, SwAV) |
| `brain_share.py` | part of the image score due to the EEG, between a shuffled-EEG floor and the true-embedding ceiling |
| `occlusion.py` | occlusion maps (scalp regions, 100 ms windows) for the CLIP prediction and the generated image |
| `refine.py` | learned correction of EEG-predicted CLIP embeddings (ridge, MLP, diffusion prior), trained on THINGS-EEG2 validation predictions |
| `bridge.py` | decode into DINOv2, then map DINOv2 → CLIP with a mapper learned on images only |
| `adapt.py` | the correction adapted to Alljoined with cross-validated (out-of-sample) predictions |
| `invert.py` | corrects the generator's input so the generated image's CLIP embedding matches the target (test-time loop, or learned through an emulator of the generator) |
| `collect_results.py` | copies the result JSONs and experiment write-ups into `results/` (committed), with `runs.csv` and `images.csv` |

## Protocol

- Input: 64 electrodes × 120 samples, from 0 to 1 s after image onset at 120 Hz. Preprocessing is NeuralBench's (0.1–75 Hz band-pass, 50/60 Hz notch, robust scaling, clamp at 20).
- Target: DINOv2-large, 1024 dimensions, NeuralBench's current default. `prepare_data.py --dino giant` gives the 1536-dimension vectors named in the proposal.
- Split by image, 60/20/20, so test images are never seen in training.
- Targets are standardised per dimension with train statistics, as NeuralBench does (`--no-zscore` to turn it off).
- CLIP loss: an image that appears twice in a batch (repeat, other subject) is not counted as a negative.
- Each test trial is ranked among all test images by cosine similarity (`trial` scores). `avg_repeats` scores first average the trials of one image within one subject; NeuralBench's `top5_acc_subject-agg` is the matching number.

## Working on it

`main` should always run end to end. Try ideas on a branch. A new encoder is one class in `models.py` added to `MODELS`; a new loss is one class in `losses.py` added to `LOSSES`.

## Repository layout

[![Code map](assets/code_diagram.png)](assets/code_diagram.png)

Full resolution: [PNG](assets/code_diagram.png), [SVG](assets/code_diagram.svg) (vector, zoomable).

```
├── README.md                <- Setup, data, commands and protocol.
├── pyproject.toml           <- Dependencies (PyTorch 2.11 cu130, NeuralBench, diffusers), dev and notebook groups.
├── uv.lock                  <- Locked environment, installed by `uv sync` and by the Docker image.
├── Dockerfile               <- Image with the uv.lock environment, running as your host user.
├── compose.yaml             <- Services `jupyter` (localhost:8888) and `job` (scripts in the background); 50 GB RAM, 20 CPUs.
├── .env.example             <- UID, GID, REPO_DIR and optional HF_TOKEN, to copy to .env.
├── .gitattributes           <- nbstripout: notebook outputs are never committed.
│
├── prepare_data.py          <- NeuralBench loaders to one .pt file: EEG, image ids, subjects, DINOv2 or CLIP targets, channel names.
├── data.py                  <- .pt format, split check, subject / channel / time-window selection, target z-scoring, synthetic data.
├── models.py                <- EEG encoders ShallowCNN and EEGTransformer, registered in MODELS.
├── losses.py                <- CosineMSE and ClipLoss (learned temperature, repeated images masked), registered in LOSSES.
├── metrics.py               <- Top-k retrieval among the test images, averaging of repeated trials.
├── train.py                 <- Training grid (encoder × loss × seed × subject): AdamW, early stopping on val top-5.
├── summarize.py             <- runs/*/metrics.json to the results table, mean ± sd over seeds.
├── generate.py              <- True or EEG-predicted CLIP embeddings to images, frozen SDXL-Turbo + IP-Adapter.
├── score.py                 <- Generated vs seen images with DINOv2: 2-way identification, top-1/5, bootstrap intervals.
├── brain_share.py           <- Part of the image score due to the EEG: shuffled-EEG floor, true-embedding ceiling.
├── occlusion.py             <- Occlusion maps (scalp regions, electrodes, 100 ms windows) for the prediction and the image.
├── refine.py                <- Learned correction of EEG-predicted CLIP embeddings (ridge, MLP, diffusion prior).
├── bridge.py                <- EEG → DINOv2 → CLIP: mapper between image spaces, learned on images only.
├── adapt.py                 <- The correction adapted to Alljoined with cross-validated predictions.
├── invert.py                <- Generator-side correction: test-time loop, or learned through an emulator of the generator.
├── collect_results.py       <- Copies result JSONs and write-ups into results/: runs.csv, images.csv, experiments/.
├── results/                 <- Committed results (from collect_results.py); runs/, data/ and docs/ are git-ignored.
│
├── notebooks
│   └── explore.ipynb        <- Step-by-step walk-through with the repo's modules: data, models, training, results, averaging,
│                               integrated gradients.
├── tests
│   └── test_basics.py       <- 15 pytest tests: shapes, losses, metrics, splits, generation and scoring helpers,
│                               training beats chance on synthetic data.
├── assets
│   ├── code_diagram.png     <- The code map above.
│   └── code_diagram.svg
│
├── data                     <- Git-ignored: inputs and generated images.
│   ├── neuralbench          <- NeuralBench's cache, data and results folders (see Data).
│   ├── <name>.pt            <- Files from prepare_data.py, e.g. alljoined1_dinov2-large.pt, things-eeg2_clip-vit-h.pt.
│   └── generated
│       └── <name>-<source>-<split>   <- From generate.py: <image id>.png, grid.jpg, and scores.json from score.py.
│
└── runs                     <- Git-ignored: one folder per training run.
    └── <data file name>
        └── <encoder>-<loss>-seed<seed>[-sub<subject>]   <- model.pt, metrics.json, test_preds.pt (--save-preds),
                                                            occlusion-<fill>.json / .pt (occlusion.py).
```
