"""Generate images from CLIP ViT-H/14 image embeddings with frozen SDXL-Turbo + IP-Adapter.

    python generate.py --data data/things-eeg2_clip-vit-h.pt --n 20

For now from the true embeddings of the seen images (the best case). Needs a file made with
`prepare_data.py --clip`. Every image starts from the same noise (--seed), so differences between
images come from the embedding only. Writes <out>/<image id>.png and <out>/grid.jpg (seen | generated).
"""
import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import center_crop, resize, to_tensor
from torchvision.utils import make_grid, save_image

from data import load


def load_pipeline(scale, device):
    """SDXL-Turbo with the ViT-H IP-Adapter; no image encoder, we pass embeddings."""
    from diffusers import AutoPipelineForText2Image
    from diffusers.utils import logging

    logging.set_verbosity_error()  # silences the float32 VAE warning printed twice per image

    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16").to(device)
    pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models",
                         weight_name="ip-adapter_sdxl_vit-h.safetensors", image_encoder_folder=None)
    pipe.set_ip_adapter_scale(scale)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def generate(pipe, emb, seed, steps):
    """One image from one embedding (1024,), always from the same starting noise."""
    # One call per image: diffusers gives every prompt of a batch all the embeddings of the batch.
    embeds = emb[None, None].to(pipe.device, torch.float16)  # (1 prompt, 1 image, dim)
    return pipe(prompt="", ip_adapter_image_embeds=[embeds], num_inference_steps=steps, guidance_scale=0.0,
                generator=torch.Generator(pipe.device).manual_seed(seed)).images[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="file from prepare_data.py --clip")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--n", type=int, default=None, help="first n images of the split (default all)")
    p.add_argument("--scale", type=float, default=1.0, help="IP-Adapter scale")
    p.add_argument("--steps", type=int, default=1, help="SDXL-Turbo works in 1 to 4 steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None, help="default data/generated/<data file name>-true-<split>")
    args = p.parse_args()

    data = load(args.data)
    if "IP-Adapter" not in data.get("meta", {}).get("target", ""):
        raise SystemExit(f"{args.data} has no CLIP ViT-H/14 targets: make it with prepare_data.py --clip")
    out = args.out or Path("data/generated") / f"{Path(args.data).stem}-true-{args.split}"
    out.mkdir(parents=True, exist_ok=True)

    ids = data["stim"][args.split].unique()[:args.n]
    pipe = load_pipeline(args.scale, "cuda")
    pairs = []
    for i, stim in enumerate(ids.tolist(), 1):
        image = generate(pipe, data["image_emb"][stim], args.seed, args.steps)
        image.save(out / f"{stim}.png")
        seen = Image.open(data["image_paths"][stim]).convert("RGB")
        pairs += [to_tensor(center_crop(resize(im, 256), 256)) for im in (seen, image)]
        if i % 8 == 0 or i == len(ids):
            print(f"{i}/{len(ids)} images")

    save_image(make_grid(pairs[:64], nrow=8, padding=4), out / "grid.jpg")  # 32 pairs: seen, generated
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
