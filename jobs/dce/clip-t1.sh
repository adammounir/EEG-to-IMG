#!/bin/bash
# CLIP embeddings of the THINGS images on a GPU, so prep-things1.sh (CPU node) need not compute them.
# Images: the tar prep-things1.sh writes. prep_things1.py waits for $OUT, or for $OUT.failed (then computes them itself on the CPU).
set -uo pipefail
OUT=~/EEG-to-IMG/data/things-images_clip-vit-h.pt
rm -f $OUT.failed
trap '[[ -f $OUT ]] || touch $OUT.failed' EXIT
export PYTHONUNBUFFERED=1 HF_HOME=$TMPDIR/hf PIP_CACHE_DIR=$TMPDIR/pip
W=$TMPDIR/clip; mkdir -p $W
echo "$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) $(date +%T)"
ok() { $1 -c "import torch, transformers; print(torch.__version__, transformers.__version__, (torch.ones(8, device='cuda') * 2).sum().item())"; }
PY=~/venvs/masinterp/bin/python
if ! ok $PY; then  # the eeg venv, with transformers next to it
  ~/venvs/eeg/bin/pip install -q --target $W/lib transformers==5.27.1 || exit 1
  export PYTHONPATH=$W/lib; PY=~/venvs/eeg/bin/python; ok $PY || exit 1
fi
tar -xf ~/EEG-to-IMG/data/things-images.tar -C $W || exit 1  # written by prep-things1.sh
A=$(dirname "$(find $W -maxdepth 5 -type d -name aardvark | head -1)")
[[ -d $A/aardvark ]] || { echo "no image folder found"; exit 1; }
echo "images: $A, $(ls $A | wc -l) concepts $(date +%T)"
$PY ~/EEG-to-IMG/jobs/dce/clip_things.py $A $OUT || exit 1
