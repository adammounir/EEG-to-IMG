"""Figures of the report, from files tracked in git (results/).

    python docs/report/make_figures.py      # writes docs/report/fig/{pipeline,maps,examples}.pdf (needs data/generated/e16-*)
    python docs/report/make_figures.py generator_cosines snap_k generator_check   # E15, needs data/ (images)

generator_cosines embeds images with DINOv2 (GPU if any) and writes docs/experiments/E15-generator-cosines.json.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "results/experiments/figures"
OUT = Path(__file__).resolve().parent / "fig"
BLUE, ORANGE, GREY = "#2f6db5", "#e0663a", "#555555"
COL, FULL = 3.25, 6.875  # CVPR column and page widths, inches

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def tile(path, x0, y0, size=156):
    """One image of a grid made by the experiments (8 columns, rows of 160 px)."""
    return Image.open(path).convert("RGB").crop((x0, y0, x0 + size, y0 + size))


THINGS_GRID, THINGS_X = FIGS / "E6-E7-sub4.jpg", [152 + 160 * i for i in range(8)]
ALLJ_GRID, ALLJ_X = FIGS / "E8-alljoined.jpg", [112 + 160 * i for i in range(8)]
ROW_Y = [2 + 160 * i for i in range(5)]
# The correction network is E16's (trained on 5x more pairs): its images come from data/generated (git-ignored),
# for the test images of the grids' columns (found by matching the E6 and E8 rows pixel by pixel).
THINGS_IDS, ALLJ_IDS = [0, 25, 50, 75, 100, 125, 150, 175], [4, 138, 257, 358, 489, 571, 710, 831]
E16_THINGS, E16_ALLJ = "data/generated/e16-mlp-sub4", "data/generated/e16v-alljoined-mlp-seed0"


def pipeline(col=4):
    """THINGS-EEG2 subject 4, test image `col` of the E6/E7 grid: seen | generated, plain and after the MLP (E16)."""
    fig = plt.figure(figsize=(FULL, 1.25))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FULL)
    ax.set_ylim(0, 1.25)
    ax.axis("off")
    seen, plain = (tile(THINGS_GRID, THINGS_X[col], ROW_Y[r]) for r in (0, 1))
    mlp = square(ROOT / E16_THINGS / f"{THINGS_IDS[col]}.png", 156)
    y, h, gap = 0.62, 0.52, 0.04
    x_mlp = FULL - 0.05 - h
    x_plain = x_mlp - gap - h
    ax.imshow(seen, extent=(0.05, 0.05 + h, y - h / 2, y + h / 2))
    ax.text(0.05, y + h / 2 + 0.06, "seen image", ha="left", va="bottom")
    ax.imshow(plain, extent=(x_plain, x_plain + h, y - h / 2, y + h / 2))
    ax.imshow(mlp, extent=(x_mlp, x_mlp + h, y - h / 2, y + h / 2))
    ax.text(FULL - 0.05, y + h / 2 + 0.06, "generated images", ha="right", va="bottom")
    ax.text(x_plain + h / 2, 0.12, "plain", ha="center", va="center", fontsize=7, color=BLUE)
    ax.text(x_mlp + h / 2, 0.12, "after MLP", ha="center", va="center", fontsize=7, color=ORANGE)
    boxes = [  # (x centre, width, title, detail, link number, highlight)
        (1.16, 0.82, "EEG", "63 electrodes\n1 s", 1, False),
        (2.16, 0.82, "Encoder", "ShallowCNN", 2, False),
        (3.16, 0.82, "CLIP vector", "ViT-H/14, 1024-d", None, False),
        (4.16, 0.82, "Hand-off", "snap or MLP", 3, True),
        (5.16, 0.82, "Generator", "SDXL-Turbo +\nIP-Adapter", 4, False),
    ]
    names = {1: "signal", 2: "encoder", 3: "hand-off", 4: "generator"}
    edges = [0.05 + h]
    for x, w, title, detail, link, hl in boxes:
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.25), w, 0.5, boxstyle="round,pad=0.0,rounding_size=0.06",
                                    fc="#fdeee8" if hl else "#eef3fa", ec=ORANGE if hl else BLUE, lw=1.0))
        ax.text(x, y + 0.08, title, ha="center", va="center", fontweight="bold", fontsize=8)
        ax.text(x, y - 0.11, detail, ha="center", va="center", fontsize=6.5, color=GREY, linespacing=0.95)
        if link:
            ax.text(x, 0.12, f"link {link}: {names[link]}", ha="center", va="center", fontsize=7,
                    color=ORANGE if hl else BLUE)
        edges += [x - w / 2, x + w / 2]
    edges.append(x_plain)
    for a, b in zip(edges[0::2], edges[1::2]):
        ax.add_patch(FancyArrowPatch((a + 0.03, y), (b - 0.03, y), arrowstyle="-|>", mutation_scale=7,
                                     color=GREY, lw=0.8))
    fig.savefig(OUT / "pipeline.pdf")
    plt.close(fig)


def maps():
    """Normalised occlusion drops, 10 subjects (E3): encoder (CLIP 2-way) vs generated image (DINOv2 2-way)."""
    runs = sorted((ROOT / "results/runs/things-eeg2_clip-vit-h").glob("cnn-clip-seed0-sub*/occlusion-swap.json"))
    assert len(runs) == 10, runs
    enc, gen = [], []
    for r in runs:
        m = json.loads(r.read_text())["masks"]
        names = list(m)
        enc.append([m[k]["clip_drop"] / (m["none"]["clip_two_way"] - 0.5) for k in names])
        gen.append([m[k]["dino_drop"] / (m["none"]["dino_two_way"] - 0.5) for k in names])
    enc, gen = np.array(enc), np.array(gen)
    mean = lambda a: a.mean(0)
    sem = lambda a: a.std(0, ddof=1) / np.sqrt(len(a))
    regions = ["parieto-occipital", "occipital", "parietal", "temporal", "centro-parietal", "central",
               "fronto-central", "frontal", "prefrontal"]
    windows = [k for k in names if k.endswith("ms")]
    ri = [names.index(k) for k in regions]
    wi = [names.index(k) for k in windows]

    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 2.75), gridspec_kw={"height_ratios": [1.25, 1]})
    yy = np.arange(len(regions))[::-1]
    for off, arr, c, lab in [(0.2, enc, BLUE, "encoder (CLIP)"), (-0.2, gen, ORANGE, "image (DINOv2)")]:
        a.barh(yy + off, mean(arr)[ri], 0.38, xerr=sem(arr)[ri], color=c, label=lab,
               error_kw={"lw": 0.6, "capsize": 0, "ecolor": GREY})
    a.set_yticks(yy, regions)
    a.axvline(0, color=GREY, lw=0.6)
    a.set_xlabel("normalised drop when the region is masked")
    t = np.arange(len(windows)) * 100 + 50
    for arr, c in [(enc, BLUE), (gen, ORANGE)]:
        b.plot(t, mean(arr)[wi], "o-", color=c, ms=2.5, lw=1)
        b.fill_between(t, mean(arr)[wi] - sem(arr)[wi], mean(arr)[wi] + sem(arr)[wi], color=c, alpha=0.15, lw=0)
    b.axhline(0, color=GREY, lw=0.6)
    b.set_xlabel("masked 100 ms window (centre, ms)")
    b.legend(*a.get_legend_handles_labels(), loc="upper right", frameon=False)
    b.set_ylabel("normalised drop")
    b.set_xlim(0, 1000)
    fig.tight_layout(pad=0.3, h_pad=0.6)
    fig.savefig(OUT / "maps.pdf")
    plt.close(fig)


def examples(n_things=6, n_allj=4):
    """First columns of the grids made in E6/E7 (THINGS-EEG2, subject 4) and E8 (Alljoined, seed 0); MLP row: E16."""
    rows = ["seen", "plain", "snapping", "correction\nnetwork", "DINOv2\nencoder\n+ mapper"]
    label_w, gap, pad = 0.62, 0.12, 0.02
    s = (FULL - label_w - gap - pad * (n_things + n_allj)) / (n_things + n_allj)
    head = 0.16
    H = head + len(rows) * (s + pad)
    fig = plt.figure(figsize=(FULL, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FULL)
    ax.set_ylim(0, H)
    ax.axis("off")
    x_things = [label_w + i * (s + pad) for i in range(n_things)]
    x_allj = [label_w + n_things * (s + pad) + gap + i * (s + pad) for i in range(n_allj)]
    for r, name in enumerate(rows):
        top = H - head - r * (s + pad)
        ax.text(label_w - 0.05, top - s / 2, name, ha="right", va="center", fontsize=7, linespacing=0.95)
        for i, x in enumerate(x_things):
            im = square(ROOT / E16_THINGS / f"{THINGS_IDS[i]}.png", 156) if r == 3 else tile(THINGS_GRID, THINGS_X[i], ROW_Y[r])
            ax.imshow(im, extent=(x, x + s, top - s, top))
        for i, x in enumerate(x_allj):
            if r < 4:
                im = square(ROOT / E16_ALLJ / f"{ALLJ_IDS[i]}.png", 156) if r == 3 else tile(ALLJ_GRID, ALLJ_X[i], ROW_Y[r])
                ax.imshow(im, extent=(x, x + s, top - s, top))
            elif i == 0:
                ax.text(x_allj[0] + (x_allj[-1] + s - x_allj[0]) / 2, top - s / 2, "not run on Alljoined",
                        ha="center", va="center", fontsize=7, color=GREY)
    ax.text((x_things[0] + x_things[-1] + s) / 2, H - head / 2, "THINGS-EEG2, subject 4", ha="center",
            va="center", fontweight="bold", fontsize=7.5)
    ax.text((x_allj[0] + x_allj[-1] + s) / 2, H - head / 2, "Alljoined-1, seed 0", ha="center", va="center",
            fontweight="bold", fontsize=7.5)
    fig.savefig(OUT / "examples.pdf", dpi=300)
    plt.close(fig)


GEN = ROOT / "data/generated"  # git-ignored: the E15 figures need the images
THINGS = ROOT / "data/things-eeg2_clip-vit-h.pt"
COSINES = ROOT / "docs/experiments/E15-generator-cosines.json"
TRUE = GEN / "things-eeg2_clip-vit-h-true-test"


def seen_paths():
    """Seen image file of each image id (mmap: the EEG is not read)."""
    import torch

    return torch.load(THINGS, mmap=True, weights_only=False)["image_paths"]


def square(path, size=200):
    """Centre square of an image, resized."""
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    return im.crop((left, top, left + s, top + s)).resize((size, size), Image.LANCZOS)


def concept(path):
    """'00001_aircraft_carrier' -> 'aircraft carrier'."""
    return Path(path).parent.name.split("_", 1)[1].replace("_", " ")


def generator_cosines():
    """E15: DINOv2 cosine (as score.py) between each seen test image and the image generated from its true CLIP embedding."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModel

    sys.path.insert(0, str(ROOT))
    from score import DINO, dino_embeddings, score

    ids = sorted(int(p.stem) for p in TRUE.glob("*.png") if p.stem.isdigit())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model = AutoImageProcessor.from_pretrained(DINO), AutoModel.from_pretrained(DINO).to(device).eval()
    paths = seen_paths()
    seen = dino_embeddings([paths[i] for i in ids], model, processor)
    gen = dino_embeddings([TRUE / f"{i}.png" for i in ids], model, processor)
    sim = F.normalize(gen, dim=-1) @ F.normalize(seen, dim=-1).T  # row: generated image, column: seen image
    other = (sim.sum(0) - sim.diag()) / (len(ids) - 1)  # each seen image vs the other images' generations
    out = {"ids": ids, "concepts": [concept(paths[i]) for i in ids], "cos_own": sim.diag().tolist(),
           "cos_other": other.tolist(), "scores": score(gen, seen), "folder": TRUE.name}
    COSINES.write_text(json.dumps(out, indent=1))
    own = sim.diag()
    print(f"cos own {own.mean():.3f} ± {own.std():.3f}, other {other.mean():.3f} ± {other.std():.3f}, "
          f"2-way {out['scores']['two_way']:.4f}, top-1 {out['scores']['top1']:.3f}, top-5 {out['scores']['top5']:.3f}")


def grid(rows, labels, col_titles=None, label_w=0.5, under=None, width=COL, pad=0.025):
    """Images in rows (lists of PIL images), a label left of each row, optional titles above and text under."""
    n = len(rows[0])
    s = (width - label_w - pad * n) / n
    head = 0.2 if col_titles else 0.02
    foot = 0.14 if under else 0.0
    H = head + len(rows) * (s + pad) + foot
    fig = plt.figure(figsize=(width, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, H)
    ax.axis("off")
    xs = [label_w + i * (s + pad) for i in range(n)]
    for r, (row, name) in enumerate(zip(rows, labels)):
        top = H - head - r * (s + pad)
        ax.text(label_w - 0.04, top - s / 2, name, ha="right", va="center", fontsize=6.5, linespacing=0.95)
        for x, im in zip(xs, row):
            ax.imshow(im, extent=(x, x + s, top - s, top))
    for x, text in zip(xs, col_titles or []):
        ax.text(x + s / 2, H - head / 2, text, ha="center", va="center", fontsize=5.5, linespacing=0.9)
    for x, text in zip(xs, under or []):
        ax.text(x + s / 2, foot / 2, text, ha="center", va="center", fontsize=6)
    return fig


def snap_k(subject=4, n=6):
    """E15: subject 4, test images at evenly spaced positions; rows seen | plain | K = 5 | K = 10 | K = 20."""
    paths = seen_paths()
    ids = sorted(int(p.stem) for p in TRUE.glob("*.png") if p.stem.isdigit())
    picks = [ids[i] for i in np.linspace(0, len(ids) - 1, n).round().astype(int)]
    run = GEN / f"things-eeg2_clip-vit-h-cnn-clip-seed0-sub{subject}-avg"
    folders = [f"{run}-test", f"{run}-snap5-test", f"{run}-snap10-test", f"{run}-snap20-test"]
    rows = [[square(paths[i]) for i in picks]] + [[square(Path(f) / f"{i}.png") for i in picks] for f in folders]
    titles = [concept(paths[i]).replace(" ", "\n", 1) for i in picks]
    fig = grid(rows, ["seen", "plain", "K = 5", "K = 10", "K = 20"], titles, label_w=0.36)
    fig.savefig(OUT / "snap_k.pdf", dpi=300)
    plt.close(fig)
    print("snap_k: test images", picks, [concept(paths[i]) for i in picks])


def generator_check(percentiles=(10, 30, 50, 70, 90)):
    """E15: seen | generated from the true CLIP embedding, for the images at given percentiles of the DINOv2 cosine."""
    c = json.loads(COSINES.read_text())
    order = np.argsort(c["cos_own"], kind="stable")
    picks = [int(order[round(p * (len(order) - 1) / 100)]) for p in percentiles]
    paths = seen_paths()
    ids = [c["ids"][k] for k in picks]
    rows = [[square(paths[i]) for i in ids], [square(TRUE / f"{i}.png") for i in ids]]
    under = [f"{c['cos_own'][k]:.2f}" for k in picks]
    titles = [f"P{p}\n{c['concepts'][k]}" for p, k in zip(percentiles, picks)]
    fig = grid(rows, ["seen", "generated"], titles, label_w=0.55, under=under)
    fig.savefig(OUT / "generator_check.pdf", dpi=300)
    plt.close(fig)
    for p, k in zip(percentiles, picks):
        print(f"generator_check: P{p} test image {c['ids'][k]} ({c['concepts'][k]}) cos {c['cos_own'][k]:.4f}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or ["pipeline", "maps", "examples"]:
        globals()[name]()
    print("wrote", *sorted(p.name for p in OUT.glob("*.pdf")))
