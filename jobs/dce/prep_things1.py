"""Run prepare_data.py on THINGS-EEG1 (Grootswagers2022Human), subjects 1-48.

Subjects 49-50 were recorded with 127 channels: NeuralSet gives every distinct channel name a slot,
so they would double every trial's channel axis. DINOv2-small stands in for the NeuralBench target
(--clip replaces it by the CLIP ViT-H/14 embeddings), as it is much faster on CPU.
"""
import sys
import time
from pathlib import Path

import torch

from neuralfetch.studies.grootswagers2022human import Grootswagers2022Human

sys.path.insert(0, str(Path.home() / "EEG-to-IMG" / "src"))  # prepare_data and data live in src/
import prepare_data  # noqa: E402


def iter_timelines(self):
    for k in range(1, 49):
        folder = self.path / "download" / f"sub-{k:02}" / "eeg"
        if not folder.exists():
            raise RuntimeError(f"Folder does not exist: {folder}")
        yield dict(subject=str(k))


Grootswagers2022Human.iter_timelines = iter_timelines
# the study checks that it finds all 50 subjects
Grootswagers2022Human._info = Grootswagers2022Human._info.model_copy(update=dict(num_timelines=48, num_subjects=48))
CACHE = Path.home() / "EEG-to-IMG/data/things-images_clip-vit-h.pt"  # from clip-t1.sh, on a GPU
_cpu_clip = prepare_data.clip_embeddings


def clip_embeddings(paths, **kw):
    """The GPU job's embeddings, once there; on the CPU if that job failed or is still not done after 3 h."""
    t0 = time.time()
    while not CACHE.exists() and not Path(f"{CACHE}.failed").exists() and time.time() - t0 < 3 * 3600:
        time.sleep(30)
    if not CACHE.exists():
        print("no CLIP embeddings from the GPU job: computing them on the CPU", flush=True)
        return _cpu_clip(paths, **kw)
    c = torch.load(CACHE, weights_only=False)
    index = {k: i for i, k in enumerate(c["keys"])}
    key = lambda p: "/".join(str(p).replace("\\", "/").split("/")[-2:])
    missing = [p for p in paths if key(p) not in index]
    print(f"CLIP embeddings read from {CACHE} after {time.time() - t0:.0f} s of waiting; "
          f"{len(missing)} of {len(paths)} images missing", flush=True)
    emb = torch.zeros(len(paths), c["emb"].shape[1])
    have = [i for i, p in enumerate(paths) if key(p) in index]
    emb[have] = c["emb"][[index[key(paths[i])] for i in have]]
    if missing:
        emb[[i for i, p in enumerate(paths) if key(p) not in index]] = _cpu_clip(missing, **kw)
    return emb


prepare_data.clip_embeddings = clip_embeddings
prepare_data.DINO["large"] = "facebook/dinov2-small"
sys.argv = ["prepare_data.py", "--dataset", "grootswagers2022human", "--clip", *sys.argv[1:]]
prepare_data.main()
