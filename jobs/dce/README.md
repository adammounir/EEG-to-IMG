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
node's `$TMPDIR` first (a few minutes). GPU nodes cap a job at 30 GB of RAM: `train.py --stream` keeps the EEG in
CPU memory and sends it to the GPU one batch at a time.

## Scripts

| Script | What it runs | Results |
|---|---|---|
| `combo.sh "<A B C>" "<seeds>"` | A: Alljoined alone, channels common with THINGS-EEG2. B: Alljoined + THINGS-EEG2 in one training set (`combine_data.py`), tested on Alljoined. C: B with Euclidean alignment (`--align`) | `runs/combo/` |
| `transfer.sh` | Pre-train on THINGS-EEG2 (all subjects, the 59 channels common with Alljoined), then fine-tune on Alljoined (`--init`, seeds 0-2) | `runs/transfer/things-eeg2-59ch`, `runs/transfer/alljoined1-ft` |

For example:

```bash
mkdir -p ../../runs/logs   # runs/ is git-ignored
sbatch -p gpu_tp -t 2:00:00 -J combo -o ../../runs/logs/%x-%j.out combo.sh "A" "0 1 2"
sbatch -p gpu_inter --constraint=dani -t 2:00:00 -J combo-C0 -o ../../runs/logs/%x-%j.out combo.sh C 0
sbatch -p gpu_prod_long -t 8:00:00 -J transfer -o ../../runs/logs/%x-%j.out transfer.sh
```

Results, summarised: [`results/combine-datasets/`](../../results/combine-datasets/README.md).
