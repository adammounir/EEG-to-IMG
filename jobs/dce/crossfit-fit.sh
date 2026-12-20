#!/bin/bash
# After the crossfit.sh workers: refiners on validation pairs only (as E6) vs validation + cross-fitted pairs.
set -uo pipefail
cd ~/EEG-to-IMG
export PYTHONUNBUFFERED=1
n=$(ls runs/crossfit/sub*/fold*/cnn-clip-seed0/metrics.json 2>/dev/null | wc -l)
echo "$n/50 encoders  $(nvidia-smi --query-gpu=name --format=csv,noheader)"
[[ $n -eq 50 ]] || { echo "missing encoders, not fitting"; exit 1; }
/usr/bin/time -f "fit: %e s, max RSS %M kB" ~/venvs/eeg/bin/python src/crossfit.py fit --runs runs/crossfit --out runs/crossfit-refine
