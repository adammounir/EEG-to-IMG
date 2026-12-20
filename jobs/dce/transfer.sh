#!/bin/bash
# Pre-train on THINGS-EEG2 (all subjects, channels common with Alljoined), then fine-tune on Alljoined (seeds 0 1 2).
# Reference: runs/combo/alljoined1_clip-vit-h (run A: Alljoined alone, same 59 channels, from scratch).
set -uo pipefail
cd ~/EEG-to-IMG
export PYTHONUNBUFFERED=1
PY=~/venvs/eeg/bin/python
echo "$(hostname) $(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader)"
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
if [[ ${CAP%%.*} -lt 7 ]]; then  # Pascal: cu126 torch on the node's disk
  python3 -m venv $TMPDIR/venv && $TMPDIR/venv/bin/pip install -q --no-cache-dir "torch==2.14.1+cu126" numpy \
    --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple || exit 1
  PY=$TMPDIR/venv/bin/python
fi
$PY -c "import torch; print('torch', torch.__version__, 'cuda ok', (torch.ones(8, device='cuda') * 2).sum().item())" || exit 1
A=data/alljoined1_clip-vit-h.pt
T=data/things-eeg2_clip-vit-h.pt
CH=$($PY -c "
import torch
from experiments.combine_data import common_channels
l = lambda p: torch.load(p, mmap=True, weights_only=False)['channels']
print(' '.join(common_channels(l('$A'), l('$T'))))")
echo "common channels: $(echo $CH | wc -w)"
PRE=runs/transfer/things-eeg2-59ch
if [[ ! -f $PRE/cnn-clip-seed0-59ch/model.pt ]]; then
  /usr/bin/time -f "pre-train: %e s, max RSS %M kB" $PY src/train.py --data $T --channels $CH --stream --seed 0 --out $PRE || exit 1
fi
$PY src/train.py --data $A --channels $CH --init $PRE/cnn-clip-seed0-59ch/model.pt --seed 0 1 2 --save-preds --out runs/transfer/alljoined1-ft
echo "done $(date +%T)"
