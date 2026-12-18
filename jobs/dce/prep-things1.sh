#!/bin/bash
# THINGS-EEG1 -> data/things-eeg1_clip-vit-h.pt (same NeuralBench preprocessing as THINGS-EEG2), on a CPU node.
# Raw data, images and caches stay in $TMPDIR (node-local, wiped after the job).
set -uo pipefail
W=$TMPDIR/nb; D=$W/data; S=$D/Grootswagers2022Human/download
mkdir -p $S $W/cache $W/results
export PIP_CACHE_DIR=$W/pip HF_HOME=$W/hf PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32
T0=$(date +%s); t() { echo "[$(( ($(date +%s)-T0)/60 )) min] $*"; }

# Images and venv in the background, alongside the EEG download (they need nothing from it)
images() {
  if [[ -s ~/EEG-to-IMG/data/things-images.tar ]]; then  # copy left by an earlier run (OSF can be down)
    mkdir -p $W/img && tar -xf ~/EEG-to-IMG/data/things-images.tar -C $W/img && echo "images from the home copy" && return 0
  fi
  until [[ -s ~/.things_password ]]; do sleep 60; done
  curl -sfL --retry 5 -o $W/things.zip https://files.osf.io/v1/resources/jum2f/providers/osfstorage/670d6f7dbce84f4a7bb9371b || return 1
  ls -la $W/things.zip
  python3 ~/EEG-to-IMG/jobs/dce/unzip_pw.py $W/things.zip $W/img || return 1
  rm -f $W/things.zip
}
venv() {
  python3 -m venv $W/venv && . $W/venv/bin/activate || return 1
  pip install -q --upgrade pip
  pip install -q torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu || return 1
  pip install -q neuralbench==0.5.0 neuralset==0.5.0 neuraltrain==0.5.0 neuralfetch==0.5.0 mne==1.13.2 exca==0.6.2 \
    transformers==5.27.1 timm==1.0.32 numpy==2.5.5 pandas==3.1.2 pillow torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 || return 1
  python -c "import torch, torchaudio, neuralbench; print('torch', torch.__version__, 'threads', torch.get_num_threads())" &&
    python ~/EEG-to-IMG/jobs/dce/prep_things1.py --help > /dev/null && echo "prep_things1.py imports OK"
}
images > $W/images.log 2>&1 & PI=$!
venv > $W/venv.log 2>&1 & PV=$!
t "EEG download (OpenNeuro ds003825, subjects 1-48)"
B=https://s3.amazonaws.com/openneuro.org/ds003825
for f in dataset_description.json participants.tsv participants.json task-rsvp_eeg.json task-rsvp_events.json README; do
  curl -sf --retry 5 -o $S/$f $B/$f
done
seq -w 1 48 | xargs -P 12 -I{} bash -c "mkdir -p $S/sub-{}/eeg; for e in eeg.vhdr eeg.vmrk eeg.eeg events.tsv; do curl -sf --retry 5 -o $S/sub-{}/eeg/sub-{}_task-rsvp_\$e $B/sub-{}/eeg/sub-{}_task-rsvp_\$e || echo FAILED sub-{} \$e; done"
du -sh $S; t "EEG downloaded"
# Test split = the 200 validation images, shown repeatedly (from subject 2 on)
python3 - $S <<'PY'
import csv, collections, sys
S = sys.argv[1]
rows = list(csv.DictReader(open(f"{S}/sub-02/eeg/sub-02_task-rsvp_events.tsv"), delimiter="\t"))
n = collections.Counter(r["stim"] for r in rows)
test = sorted("/".join(s.replace("\\", "/").split("/")[-2:]) for s, k in n.items() if k > 1)
open(f"{S}/test_images.csv", "w").write("\n".join(test) + "\n")
print(len(test), "test images, e.g.", test[:2])
PY

wait $PV; RV=$?; cat $W/venv.log; [[ $RV == 0 ]] || exit 1
. $W/venv/bin/activate; t "venv"
wait $PI; RI=$?; cat $W/images.log; [[ $RI == 0 ]] || exit 1
A=$(dirname "$(find $W/img -maxdepth 5 -type d -name aardvark | head -1)")
[[ -d $A/aardvark ]] || { echo "no image folder found"; find $W/img -maxdepth 3 | head; exit 1; }
ln -s $A $D/THINGS-images && ln -s $A $D/Grootswagers2022Human/prepare
echo "images: $A, $(ls $A | wc -l) concepts"; t "images ready"
# CLIP embeddings on a GPU meanwhile (clip-t1.sh), from a copy of the images; prep_things1.py waits for them
if [[ -s ~/EEG-to-IMG/data/things-images.tar ]]; then echo "CLIP embeddings: from the GPU job already submitted"
else rm -f ~/EEG-to-IMG/data/things-images_clip-vit-h.pt.failed
tar -cf ~/EEG-to-IMG/data/things-images.tar -C "$(dirname $A)" "$(basename $A)" && t "images copied home" &&
  sbatch -p gpu_tp,gpu_inter --constraint="dani|tx" -t 01:30:00 -J clip-t1 -o ~/EEG-to-IMG/runs/logs/clip-t1-%j.out ~/EEG-to-IMG/jobs/dce/clip-t1.sh ||
  touch ~/EEG-to-IMG/data/things-images_clip-vit-h.pt.failed  # no GPU job: prep_things1.py computes them itself
fi

cat > $W/config.json <<JSON
{"USER": "$USER", "ENTITY_NAME": "$USER", "PROJECT_NAME": "neuralbench", "CLUSTER": null, "N_CPUS": 32,
 "CACHE_DIR": "$W/cache", "SAVE_DIR": "$W/results", "DATA_DIR": "$D", "WANDB_HOST": ""}
JSON
export NEURALBENCH_CONFIG=$W/config.json
cd ~/EEG-to-IMG
# On failure, keep the node and its data: fix the scripts, then `touch ~/EEG-to-IMG/runs/retry-t1` (within 2 h) to run again
for attempt in 1 2 3 4; do
  rm -f ~/EEG-to-IMG/runs/retry-t1
  /usr/bin/time -f "prepare: %e s, max RSS %M kB" python ~/EEG-to-IMG/jobs/dce/prep_things1.py --workers 6 --out $W/things-eeg1.pt && break
  [[ $attempt == 4 ]] && exit 1
  t "prepare FAILED (attempt $attempt): waiting for ~/EEG-to-IMG/runs/retry-t1"
  for i in $(seq 1 240); do [[ -e ~/EEG-to-IMG/runs/retry-t1 ]] && break; sleep 30; done
  [[ -e ~/EEG-to-IMG/runs/retry-t1 ]] || exit 1
  t "retrying"
done
t "prepared"
until python ~/EEG-to-IMG/jobs/dce/drop_concepts.py $W/things-eeg1.pt data/things-eeg2_clip-vit-h.pt data/things-eeg1_clip-vit-h.pt; do
  t "drop_concepts FAILED: waiting for ~/EEG-to-IMG/runs/retry-t1"; rm -f ~/EEG-to-IMG/runs/retry-t1
  for i in $(seq 1 240); do [[ -e ~/EEG-to-IMG/runs/retry-t1 ]] && break; sleep 30; done
  [[ -e ~/EEG-to-IMG/runs/retry-t1 ]] || exit 1
done
ls -la data/; t "done"
