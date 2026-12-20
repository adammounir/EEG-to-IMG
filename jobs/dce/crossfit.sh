#!/bin/bash
# Worker: trains the cross-fitting encoders (crossfit.py) not done or claimed yet; several workers share the queue.
# Usage: sbatch -p <partition> crossfit.sh ["<subjects>"]
set -uo pipefail
cd ~/EEG-to-IMG
export PYTHONUNBUFFERED=1
SUBJECTS=${1:-"0 1 2 3 4 5 6 7 8 9"}
PY=~/venvs/eeg/bin/python
echo "$(hostname) $(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader)"
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
if [[ ${CAP%%.*} -lt 7 ]]; then  # the cu130 torch has no kernels for Pascal: a cu126 one on the node's disk
  t0=$SECONDS
  python3 -m venv $TMPDIR/venv && $TMPDIR/venv/bin/pip install -q --no-cache-dir "torch==2.14.1+cu126" numpy \
    --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple || exit 1
  PY=$TMPDIR/venv/bin/python
  echo "torch $($PY -c 'import torch; print(torch.__version__)') installed in $((SECONDS - t0)) s"
fi
$PY -c "import torch; print('cuda ok', (torch.ones(8, device='cuda') * 2).sum().item())" || exit 1
LOCKS=runs/crossfit/locks; mkdir -p $LOCKS
for s in $SUBJECTS; do for k in 0 1 2 3 4; do
  run=runs/crossfit/sub$s/fold$k
  [[ -f $run/cnn-clip-seed0/metrics.json ]] && continue
  mkdir $LOCKS/sub$s-fold$k 2>/dev/null || continue
  t0=$SECONDS; f=$TMPDIR/sub$s-fold$k.pt
  echo "== subject $s fold $k  $(date +%T)"
  if $PY src/crossfit.py fold --subject $s --fold $k --out $f && $PY src/train.py --data $f --seed 0 --out $run; then
    echo "== subject $s fold $k done in $((SECONDS - t0)) s"
  else
    echo "== subject $s fold $k FAILED"; rmdir $LOCKS/sub$s-fold$k
  fi
  rm -f $f
done; done
echo "no task left  $(date +%T)"
