#!/bin/bash
# Pre-train on THINGS-EEG1 (48 subjects, THINGS-EEG2 test concepts removed), then fine-tune:
#   1. THINGS-EEG2           (vs runs/transfer/things-eeg2-59ch: THINGS-EEG2 from scratch)
#   2. Alljoined, seeds 0-2  (vs run A from scratch, and vs runs/transfer/alljoined1-ft: THINGS-EEG2 pre-train)
#   3. Alljoined from the EEG1 -> EEG2 model (both pre-trainings in a row)
# Channels: those common to all three datasets.
set -uo pipefail
cd ~/EEG-to-IMG
export PYTHONUNBUFFERED=1
PY=~/venvs/eeg/bin/python
echo "$(hostname) $(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader) $(date +%T)"
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
if [[ ${CAP%%.*} -lt 7 ]]; then  # Pascal: cu126 torch on the node's disk
  python3 -m venv $TMPDIR/venv && $TMPDIR/venv/bin/pip install -q --no-cache-dir "torch==2.14.1+cu126" numpy \
    --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple || exit 1
  PY=$TMPDIR/venv/bin/python
fi
$PY -c "import torch; print('torch', torch.__version__, 'cuda ok', (torch.ones(8, device='cuda') * 2).sum().item())" || exit 1
A=data/alljoined1_clip-vit-h.pt
T=data/things-eeg2_clip-vit-h.pt
E=data/things-eeg1_clip-vit-h.pt
CH=$($PY -c "
import torch
from experiments.combine_data import common_channels
l = lambda p: torch.load(p, mmap=True, weights_only=False)['channels']
print(' '.join(common_channels(common_channels(l('$A'), l('$T')), l('$E'))))")
N=$(echo $CH | wc -w)
echo "common channels: $N"
model() { ls $1/cnn-clip-seed0*/model.pt | head -1; }
run() { echo "== $* $(date +%T)"; /usr/bin/time -f "%e s, max RSS %M kB" $PY src/train.py "$@" || exit 1; }
P1=runs/transfer/things-eeg1-${N}ch
P2=runs/transfer/things-eeg2-ft-eeg1
S=${1:-all}; SEEDS=${2:-0 1 2}  # stages run as separate jobs: pre, then eeg2 and aj side by side, then aj2
has() { [[ $S == all || $S == $1 ]]; }
if has pre && [[ -z $(ls $P1/cnn-clip-seed0*/model.pt 2>/dev/null) ]]; then run --data $E --channels $CH --stream --seed 0 --out $P1; fi
if has eeg2 && [[ -z $(ls $P2/cnn-clip-seed0*/model.pt 2>/dev/null) ]]; then run --data $T --channels $CH --stream --init $(model $P1) --seed 0 --out $P2; fi
if has aj; then run --data $A --channels $CH --init $(model $P1) --seed $SEEDS --save-preds --out runs/transfer/alljoined1-ft-eeg1; fi
if has aj2; then run --data $A --channels $CH --init $(model $P2) --seed $SEEDS --save-preds --out runs/transfer/alljoined1-ft-eeg1-eeg2; fi
echo "done $(date +%T)"
