# SLURM jobs on the DCE cluster (CentraleSupélec)

The scripts that produced the results of this branch, as they were run. They assume the repository at
`~/EEG-to-IMG`, the prepared data in `~/EEG-to-IMG/data/`, and a Python environment at `~/venvs/eeg`
(`uv sync` environment: torch 2.11 + CUDA 13.0). Submit them from this folder.

## GPUs

| Partition | Time limit | Jobs per user | GPU |
|---|---|---|---|
| `gpu_tp`, `gpu_inter` | 2 h | 1 each | RTX 5080 (`dani` nodes) or RTX 2080 Ti (`tx` nodes) |
| `gpu_prod_long` | 2 days | 4 | GTX 1080 Ti (Pascal) |

Pascal GPUs have no kernels in the CUDA 13.0 build of torch: on them the scripts install a cu126 build in the
node's `$TMPDIR` first (a few minutes). GPU nodes cap a job at 30 GB of RAM.

## Scripts

| Script | What it runs | Results |
|---|---|---|
| `crossfit.sh ["<subjects>"]` | Worker: for each THINGS-EEG2 subject and each of the 5 folds of its training images, `crossfit.py fold` then `train.py` (one encoder that never saw that fold). Several workers can run at once: each claims a (subject, fold) with a lock folder | `runs/crossfit/sub<s>/fold<k>` (50 encoders) |
| `crossfit-fit.sh` | Once the 50 encoders exist: `crossfit.py fit`, the refiners trained on validation pairs only vs validation + cross-fitted pairs | `runs/crossfit-refine/report.json` |

For example:

```bash
mkdir -p ../../runs/logs   # runs/ is git-ignored
for i in 1 2 3 4; do sbatch -p gpu_prod_long -t 8:00:00 -J cf$i -o ../../runs/logs/%x-%j.out crossfit.sh; done
sbatch -p gpu_tp -t 2:00:00 -J cf-tp -o ../../runs/logs/%x-%j.out crossfit.sh
sbatch -p gpu_inter --constraint=dani -t 2:00:00 -J cf-fit -o ../../runs/logs/%x-%j.out --dependency=afterany:<worker jobs> crossfit-fit.sh
```

Results, summarised: [`results/crossfit/`](../../results/crossfit/README.md).
