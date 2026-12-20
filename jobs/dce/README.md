# SLURM jobs on the DCE cluster (CentraleSupélec)

The SLURM scripts that produced the DCE cluster runs (`combine-datasets`, `transfer-eeg1`, and `crossfit`), as they were run. They assume the repository at
`~/EEG-to-IMG`, the prepared data in `~/EEG-to-IMG/data/`, and a Python environment at `~/venvs/eeg`
(`uv sync` environment: torch 2.11 + CUDA 13.0). Submit them from this folder.

## GPUs

| Partition | Time limit | Jobs per user | GPU |
|---|---|---|---|
| `gpu_tp`, `gpu_inter` | 2 h | 1 each | RTX 5080 (`dani` nodes) or RTX 2080 Ti (`tx` nodes) |
| `gpu_prod_long` | 2 days | 4 | GTX 1080 Ti (Pascal) |
| `cpu_prod` (data preparation) | | | none (32 CPUs, 58 GB) |

Pascal GPUs have no kernels in the CUDA 13.0 build of torch: on them the scripts install a cu126 build in the
node's `$TMPDIR` first (a few minutes). GPU nodes cap a job at 30 GB of RAM: `train.py --stream` keeps the EEG in
CPU memory and sends it to the GPU one batch at a time.

## Scripts

| Script | What it runs | Results |
|---|---|---|
| `combo.sh "<A B C>" "<seeds>"` | A: Alljoined alone, channels common with THINGS-EEG2. B: Alljoined + THINGS-EEG2 in one training set (`combine_data.py`), tested on Alljoined. C: B with Euclidean alignment (`--align`) | `runs/combo/` |
| `prep-things1.sh` (CPU node) | Downloads THINGS-EEG1 (OpenNeuro ds003825, subjects 1-48) and the THINGS images, and prepares `data/things-eeg1_clip-vit-h.pt` with NeuralBench's THINGS-EEG2 preprocessing (`prep_things1.py`). Then `drop_concepts.py` removes from train and val every image of a THINGS-EEG2 test concept. Submits `clip-t1.sh` (CLIP embeddings of the images, `clip_things.py`, on a GPU) meanwhile | `data/things-eeg1_clip-vit-h.pt` (16 GB) |
| `transfer-eeg1.sh <stage> [seeds]` | Stages `pre`: train on THINGS-EEG1; `eeg2`: fine-tune it on THINGS-EEG2; `aj`: fine-tune it on Alljoined; `aj2`: fine-tune the EEG1 -> EEG2 model on Alljoined. The 58 channels common to the three datasets | `runs/transfer/things-eeg1-58ch`, `things-eeg2-ft-eeg1`, `alljoined1-ft-eeg1`, `alljoined1-ft-eeg1-eeg2` |
| `transfer.sh` | Pre-train on THINGS-EEG2 (all subjects, the 59 channels common with Alljoined), then fine-tune on Alljoined (`--init`, seeds 0-2) | `runs/transfer/things-eeg2-59ch`, `runs/transfer/alljoined1-ft` |
| `crossfit.sh ["<subjects>"]` | Worker: for each THINGS-EEG2 subject and each of the 5 folds of its training images, `crossfit.py fold` then `train.py` (one encoder that never saw that fold). Several workers can run at once: each claims a (subject, fold) with a lock folder | `runs/crossfit/sub<s>/fold<k>` (50 encoders) |
| `crossfit-fit.sh` | Once the 50 encoders exist: `crossfit.py fit`, the refiners trained on validation pairs only vs validation + cross-fitted pairs | `runs/crossfit-refine/report.json` |

For example:

```bash
mkdir -p ../../runs/logs   # runs/ is git-ignored
sbatch -p gpu_tp -t 2:00:00 -J combo -o ../../runs/logs/%x-%j.out combo.sh "A" "0 1 2"
sbatch -p gpu_inter --constraint=dani -t 2:00:00 -J combo-C0 -o ../../runs/logs/%x-%j.out combo.sh C 0
sbatch -p gpu_prod_long -t 8:00:00 -J transfer -o ../../runs/logs/%x-%j.out transfer.sh

# THINGS-EEG1 (data preparation: about 2 h 15, 36 GB of RAM)
sbatch -p cpu_prod -c 32 --mem 58G -t 12:00:00 -J prep-t1 -o ../../runs/logs/%x-%j.out prep-things1.sh
pre=$(sbatch --parsable -p gpu_tp,gpu_inter,gpu_prod_long -t 2:00:00 -J t1-pre -o ../../runs/logs/%x-%j.out --dependency=afterok:<prep job> transfer-eeg1.sh pre)
eeg2=$(sbatch --parsable -p gpu_tp,gpu_inter,gpu_prod_long -t 2:00:00 -J t1-eeg2 -o ../../runs/logs/%x-%j.out --dependency=afterok:$pre transfer-eeg1.sh eeg2)
for s in 0 1 2; do
  sbatch -p gpu_tp,gpu_inter,gpu_prod_long -t 1:30:00 -J t1-aj$s -o ../../runs/logs/%x-%j.out --dependency=afterok:$pre transfer-eeg1.sh aj $s
  sbatch -p gpu_tp,gpu_inter,gpu_prod_long -t 1:30:00 -J t1-aj2-$s -o ../../runs/logs/%x-%j.out --dependency=afterok:$eeg2 transfer-eeg1.sh aj2 $s
done

# Cross-fitting (THINGS-EEG2)
for i in 1 2 3 4; do sbatch -p gpu_prod_long -t 8:00:00 -J cf$i -o ../../runs/logs/%x-%j.out crossfit.sh; done
sbatch -p gpu_tp -t 2:00:00 -J cf-tp -o ../../runs/logs/%x-%j.out crossfit.sh
sbatch -p gpu_inter --constraint=dani -t 2:00:00 -J cf-fit -o ../../runs/logs/%x-%j.out --dependency=afterany:<worker jobs> crossfit-fit.sh
```

The THINGS images come in a password-protected zip (see the THINGS database for the password):
`prep-things1.sh` waits for it in `~/.things_password` and `unzip_pw.py` reads it there. Never commit it, nor the
images (research use only, no redistribution). The EEG1 jobs peaked at 30 GB of RAM (pre-training, `--stream`),
the GPU nodes' cap. These scripts ran from `~/jobs/`; their paths were changed to this folder afterwards.

Results, summarised: [`results/combine-datasets/`](../../results/combine-datasets/README.md), [`results/transfer-eeg1/`](../../results/transfer-eeg1/README.md) and [`results/crossfit/`](../../results/crossfit/README.md).
