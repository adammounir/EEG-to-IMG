#!/bin/bash
# Usage: combo.sh "<runs: A B C>" "<seeds>"   e.g. combo.sh "B C" "0 1 2"
#   A = Alljoined alone, channels common with THINGS-EEG2 (fair reference)
#   B = Alljoined + THINGS-EEG2 (all THINGS trials train), test on Alljoined
#   C = B with Euclidean alignment per subject
set -euo pipefail
cd ~/EEG-to-IMG
PY=~/venvs/eeg/bin/python
A=data/alljoined1_clip-vit-h.pt
T=data/things-eeg2_clip-vit-h.pt
OUT=runs/combo
RUNS=$1; SEEDS=$2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CH=$($PY -c "
import torch
from experiments.combine_data import common_channels
l = lambda p: torch.load(p, mmap=True, weights_only=False)['channels']
print(' '.join(common_channels(l('$A'), l('$T'))))")
echo "common channels ($(echo $CH | wc -w)): $CH"
if [[ $RUNS == *A* ]]; then
  $PY src/train.py --data $A --channels $CH --seed $SEEDS --save-preds --out $OUT/alljoined1_clip-vit-h
fi
if [[ $RUNS == *B* || $RUNS == *C* ]]; then
  C=${TMPDIR:-/tmp}/alljoined1+things-eeg2_clip-vit-h.pt
  /usr/bin/time -f "combine: %e s, max RSS %M kB" $PY experiments/combine_data.py $A $T --out $C
  [[ $RUNS == *B* ]] && $PY src/train.py --data $C --stream --seed $SEEDS --save-preds --out $OUT/alljoined1+things-eeg2_clip-vit-h
  [[ $RUNS == *C* ]] && $PY src/train.py --data $C --stream --align --seed $SEEDS --save-preds --out $OUT/alljoined1+things-eeg2_clip-vit-h
fi
echo done
