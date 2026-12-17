"""CLIP ViT-H/14 image embeddings (1024-d) of every THINGS image, as prepare_data.clip_embeddings computes them
(fp16 on the GPU, CLIPImageProcessor), keyed by 'concept/file.jpg'. prep_things1.py reads them.
Usage: clip_things.py images_root out.pt"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

CLIP = ("h94/IP-Adapter", "models/image_encoder")
root, out = Path(sys.argv[1]), Path(sys.argv[2])
paths = sorted(p for p in root.glob("*/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
print(len(paths), "images", flush=True)
model = CLIPVisionModelWithProjection.from_pretrained(CLIP[0], subfolder=CLIP[1], dtype=torch.float16).to("cuda")
processor = CLIPImageProcessor()
load = lambda p: Image.open(p).convert("RGB")
emb, t0 = [], time.time()
with ThreadPoolExecutor(8) as pool, torch.no_grad():
    for i in range(0, len(paths), 64):
        images = list(pool.map(load, paths[i:i + 64]))
        pixels = processor(images=images, return_tensors="pt").pixel_values.to("cuda", torch.float16)
        emb.append(model(pixel_values=pixels).image_embeds.float().cpu())
        if i % 6400 == 0:
            print(f"{i + len(images)} images, {time.time() - t0:.0f} s", flush=True)
tmp = out.with_suffix(".tmp")
torch.save({"keys": [f"{p.parent.name}/{p.name}" for p in paths], "emb": torch.cat(emb),
            "target": "/".join(CLIP)}, tmp)
tmp.rename(out)
print("saved", out, f"{time.time() - t0:.0f} s")
