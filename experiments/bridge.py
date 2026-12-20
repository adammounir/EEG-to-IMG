"""E7: decode EEG into DINOv2, translate to CLIP ViT-H/14 with a mapper learned on images only, then generate.

    python bridge.py targets --data data/things-eeg2_clip-vit-h.pt --out data/things-eeg2_dinov2-l16.pt
    python bridge.py fit --data data/things-eeg2_clip-vit-h.pt --targets data/things-eeg2_dinov2-l16.pt --out runs/bridge
    python bridge.py apply --data ... --targets ... --mapper runs/bridge/mapper.pt --runs <runs trained with --targets>
    python bridge.py apply --data ... --targets ... --mapper runs/bridge/mapper.pt --true   # ceiling of the route

targets: DINOv2-large, layer 16 of 24, mean over tokens (NeuralBench's default target), for every image of --data.
fit: DINOv2 -> CLIP mapper on the training images; ridge or MLP, whichever has the lower error on the validation
images (no test image is used). apply: averaged EEG predictions -> DINOv2 (z-scoring undone) -> mapper -> CLIP,
saved as <run>/bridged.pt ({ids, emb}) for `generate.py --embeddings`; --true maps the true DINOv2 features of the
test images instead (runs/bridge/bridged-true.pt).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import only_subject  # noqa: E402
from generate import to_clip_space  # noqa: E402
from metrics import average_repeats  # noqa: E402
from score import two_way  # noqa: E402

DINO = "facebook/dinov2-large"


@torch.no_grad()
def dino_layer_features(paths, device, layer=16, batch_size=64):
    """Mean over tokens of one DINOv2-large layer, per image file."""
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(DINO)
    model = AutoModel.from_pretrained(DINO, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    out = []
    for i in range(0, len(paths), batch_size):
        images = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
        pixels = processor(images=images, return_tensors="pt").pixel_values.to(device, model.dtype)
        hidden = model(pixel_values=pixels, output_hidden_states=True).hidden_states[layer]
        out.append(hidden.mean(1).float().cpu())
    return torch.cat(out)


class Mapper(nn.Module):
    """Normalised input -> normalised output; linear (ridge) or MLP."""

    def __init__(self, in_stats, out_stats, kind="mlp", width=2048):
        super().__init__()
        for name, t in zip(("in_mean", "in_std", "out_mean", "out_std"), (*in_stats, *out_stats)):
            self.register_buffer(name, t)
        d_in, d_out = len(in_stats[0]), len(out_stats[0])
        self.kind = kind
        self.net = nn.Linear(d_in, d_out) if kind == "ridge" else nn.Sequential(
            nn.Linear(d_in, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, width), nn.GELU(), nn.Linear(width, d_out))

    def forward(self, x):
        return self.net((x - self.in_mean) / self.in_std) * self.out_std + self.out_mean


def fit_mappers(x, y, x_val, y_val, device):
    """Ridge (closed form) and MLP (MSE, early stopping); returns the one with the lower validation error."""
    stats = lambda t: (t.mean(0), t.std(0).clamp_min(1e-6))
    in_stats, out_stats = stats(x), stats(y)
    err = lambda m: F.mse_loss((m(x_val) - m.out_mean) / m.out_std, (y_val - m.out_mean) / m.out_std).item()
    ridge = Mapper(in_stats, out_stats, "ridge")
    A = F.pad((x - in_stats[0]) / in_stats[1], (0, 1), value=1.0)
    B = (y - out_stats[0]) / out_stats[1]
    best = None
    for lam in (0.1, 1, 10, 100, 1000):
        W = torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1]), A.T @ B)
        ridge.net.weight.data, ridge.net.bias.data = W[:-1].T.contiguous(), W[-1].clone()
        e = err(ridge)
        if best is None or e < best[0]:
            best = (e, lam, W.clone())
    ridge.net.weight.data, ridge.net.bias.data = best[2][:-1].T.contiguous(), best[2][-1].clone()
    results = {"ridge": (best[0], ridge.eval())}

    mlp = Mapper(in_stats, out_stats, "mlp").to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-4, weight_decay=0.05)
    xd, yd, xv, yv = (t.to(device) for t in (x, y, x_val, y_val))
    best_e, best_state, wait = float("inf"), None, 0
    for _ in range(300):
        mlp.train()
        for idx in torch.randperm(len(xd), device=device).split(256):
            loss = F.mse_loss((mlp(xd[idx]) - mlp.out_mean) / mlp.out_std, (yd[idx] - mlp.out_mean) / mlp.out_std)
            opt.zero_grad(); loss.backward(); opt.step()
        mlp.eval()
        with torch.no_grad():
            e = F.mse_loss((mlp(xv) - mlp.out_mean) / mlp.out_std, (yv - mlp.out_mean) / mlp.out_std).item()
        if e < best_e:
            best_e, best_state, wait = e, {k: v.clone() for k, v in mlp.state_dict().items()}, 0
        elif (wait := wait + 1) >= 20:
            break
    mlp.load_state_dict(best_state)
    results["mlp"] = (best_e, mlp.cpu().eval())
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["targets", "fit", "apply"])
    p.add_argument("--data", required=True, help="the CLIP file (prepare_data.py --clip)")
    p.add_argument("--targets", type=Path, help="the DINOv2 file written by the targets step")
    p.add_argument("--out", type=Path, default=Path("runs/bridge"))
    p.add_argument("--mapper", type=Path, default=Path("runs/bridge/mapper.pt"))
    p.add_argument("--runs", nargs="*", type=Path, default=[])
    p.add_argument("--true", action="store_true", help="apply: map the true DINOv2 features of the test images")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.load(args.data, mmap=True, weights_only=False)

    if args.step == "targets":
        emb = dino_layer_features(data["image_paths"], device)
        torch.save({"image_emb": emb, "meta": {"target": f"{DINO} layer 16 mean"}}, args.out)
        print(f"saved {args.out}: {tuple(emb.shape)}")
        return

    dino = torch.load(args.targets)["image_emb"]
    clip = data["image_emb"]
    if args.step == "fit":
        train, val = data["stim"]["train"].unique(), data["stim"]["val"].unique()
        results = fit_mappers(dino[train], clip[train], dino[val], clip[val], device)
        name, (e, mapper) = min(results.items(), key=lambda kv: kv[1][0])
        test = data["stim"]["test"].unique()
        tw = two_way(mapper(dino[test]).detach(), clip[test])[0].mean().item()
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": mapper.kind, "state": mapper.state_dict()}, args.out / "mapper.pt")
        report = {k: v[0] for k, v in results.items()} | {"chosen": name, "test_clip_two_way_of_true_dino": tw}
        (args.out / "mapper.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report))
        return

    saved = torch.load(args.mapper)
    d_in, d_out = dino.shape[1], clip.shape[1]
    mapper = Mapper((torch.zeros(d_in), torch.ones(d_in)), (torch.zeros(d_out), torch.ones(d_out)), saved["kind"])
    mapper.load_state_dict(saved["state"])
    mapper.eval()
    with torch.no_grad():
        if args.true:
            test = data["stim"]["test"].unique()
            out = to_clip_space(mapper(dino[test]), data, zscored=False)
            torch.save({"ids": test, "emb": out}, args.mapper.parent / "bridged-true.pt")
            print(f"true DINOv2 -> CLIP: 2-way {two_way(out, clip[test])[0].mean():.3f}")
        for run in args.runs:
            result = json.loads((run / "metrics.json").read_text())
            preds = torch.load(run / "test_preds.pt")
            avg, ids, _ = average_repeats(preds["pred"].float(), preds["stim"], torch.zeros_like(preds["stim"]))
            sub = {**data, "image_emb": dino}
            sub = sub if result["subject"] is None else only_subject(sub, result["subject"])
            raw_dino = to_clip_space(avg, sub, not result["args"]["no_zscore"])  # undo z-scoring, DINOv2 statistics
            out = to_clip_space(mapper(raw_dino), data, zscored=False)
            torch.save({"ids": ids, "emb": out}, run / "bridged.pt")
            print(f"{run}: 2-way in CLIP {two_way(out, clip[ids])[0].mean():.3f}")


if __name__ == "__main__":
    main()
