"""Figures of the report, from files tracked in git (results/).

    python docs/report/make_figures.py      # the report's figures: fig/{pipeline,examples,pairs}.pdf (needs data/generated/e16-*)
    python docs/report/make_figures.py vectors   # E16: scores of the test vectors, read by pairs (CPU, needs runs/)
    python docs/report/make_figures.py maps generator_cosines snap_k generator_check   # E3, E15: experiment figures (not in main.tex)

vectors writes results/experiments/E16-vectors.json. generator_cosines embeds images with DINOv2 (GPU if any) and writes
results/experiments/E15-generator-cosines.json.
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


def pipeline(col=3):
    """THINGS-EEG2 subject 4, test image `col` of the E6/E7 grid: seen | generated, plain and after the MLP (E16)."""
    low, high = 0.05, 1.09  # no empty band above and below
    fig = plt.figure(figsize=(FULL, high - low))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FULL)
    ax.set_ylim(low, high)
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
    boxes = [  # (x centre, width, title, detail, label under the box, highlight)
        (1.16, 0.82, "EEG", "63 electrodes\n1 s", None, False),
        (2.16, 0.82, "Encoder", "ShallowCNN", "frozen", False),
        (3.16, 0.82, "Plain vector", "CLIP ViT-H/14,\n1024-d", None, False),
        (4.16, 0.82, "MLP", "trained on the\nencoder's errors", "our correction", True),
        (5.16, 0.82, "Generator", "SDXL-Turbo +\nIP-Adapter", "frozen", False),
    ]
    edges = [0.05 + h]
    for x, w, title, detail, label, hl in boxes:
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.25), w, 0.5, boxstyle="round,pad=0.0,rounding_size=0.06",
                                    fc="#fdeee8" if hl else "#eef3fa", ec=ORANGE if hl else BLUE, lw=1.0))
        ax.text(x, y + 0.08, title, ha="center", va="center", fontweight="bold", fontsize=8)
        ax.text(x, y - 0.11, detail, ha="center", va="center", fontsize=6.5, color=GREY, linespacing=0.95)
        if label:
            ax.text(x, 0.12, label, ha="center", va="center", fontsize=7, color=ORANGE if hl else BLUE)
        edges += [x - w / 2, x + w / 2]
    edges.append(x_plain)
    for a, b in zip(edges[0::2], edges[1::2]):
        ax.add_patch(FancyArrowPatch((a + 0.03, y), (b - 0.03, y), arrowstyle="-|>", mutation_scale=7,
                                     color=GREY, lw=0.8))
    fig.savefig(OUT / "pipeline.pdf", dpi=300)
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
    """First columns of the grids made in E6 (THINGS-EEG2, subject 4) and E8 (Alljoined, seed 0): test images at regular
    intervals; MLP row: E16."""
    rows = ["seen", "plain", "after MLP"]
    label_w, gap, pad = 0.6, 0.12, 0.02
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
    sets = [("THINGS-EEG2, subject 4", x_things, THINGS_GRID, THINGS_X, E16_THINGS, THINGS_IDS),
            ("Alljoined-1", x_allj, ALLJ_GRID, ALLJ_X, E16_ALLJ, ALLJ_IDS)]
    for r, name in enumerate(rows):
        top = H - head - r * (s + pad)
        ax.text(label_w - 0.05, top - s / 2, name, ha="right", va="center", fontsize=7)
        for _, xs, path, grid_x, e16, ids in sets:
            for i, x in enumerate(xs):
                im = square(ROOT / e16 / f"{ids[i]}.png", 156) if r == 2 else tile(path, grid_x[i], ROW_Y[r])
                ax.imshow(im, extent=(x, x + s, top - s, top))
    for title, xs, *_ in sets:
        ax.text((xs[0] + xs[-1] + s) / 2, H - head / 2, title, ha="center", va="center", fontweight="bold", fontsize=7.5)
    fig.savefig(OUT / "examples.pdf", dpi=300)
    plt.close(fig)


GEN = ROOT / "data/generated"  # git-ignored: the E15 figures need the images
THINGS = ROOT / "data/things-eeg2_clip-vit-h.pt"
COSINES = ROOT / "results/experiments/E15-generator-cosines.json"
TRUE = GEN / "things-eeg2_clip-vit-h-true-test"


VECTORS = ROOT / "results/experiments/E16-vectors.json"
CURVE = ["pairs0.0625", "pairs0.125", "pairs0.25", "pairs0.5", "main"]  # random shares of all the pairs, then all


def vectors():
    """E16: every score of the THINGS-EEG2 test vectors quoted in the report, per subject, in raw CLIP space."""
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    sys.path.insert(0, str(ROOT / "src"))
    from generate import snap, to_clip_space
    from refine import Refiner, describe

    things = torch.load(THINGS, mmap=True, weights_only=False)
    P = torch.load(ROOT / "runs/e16/pairs.pt", mmap=True, weights_only=False)
    emb, stim = things["image_emb"], things["stim"]["train"]
    bank = emb[stim.unique()]
    n_pairs = {r["config"]: r["n_pairs"] for r in json.loads((ROOT / "runs/e16/report.json").read_text()) if "n_pairs" in r}
    ids, plain = zip(*(P["test"][r] for r in P["runs"]))
    out = {"subjects": [s.split("/")[1] for s in things["subjects"]], "vectors": {}, "minus_mean": {}, "curve": {}}
    norm = lambda t: (t - P["mean"]) / P["std"]  # the space where the MLP is trained

    def add(part, name, vecs, **extra):
        """refine.describe per subject, the cosine with the target in normalised space, and that between two images."""
        rows = []
        for i, v in zip(ids, vecs):
            sim = F.normalize(v, dim=-1) @ F.normalize(v, dim=-1).T
            between = sim[~torch.eye(len(sim), dtype=torch.bool)].mean().item()
            own = F.cosine_similarity(norm(v), norm(emb[i])).mean().item()
            rows.append({**describe(name, v, emb[i], bank), "cos_own_norm": own, "cos_between": between})
        out[part][name] = {**extra, **{k: [r[k] for r in rows] for k in rows[0] if k != "method"}}
        print(part, name, *(f"{k} {np.mean(v):.4f}" for k, v in out[part][name].items() if isinstance(v, list)))

    def snapped(s, run):
        """As generate.py --average --snap 20, without reading the EEG."""
        d = {"image_emb": emb, "stim": {"train": stim[things["subject"]["train"] == s]}}
        p = torch.load(ROOT / run / "test_preds.pt")
        found, inverse = p["stim"].unique(return_inverse=True)
        assert torch.equal(found, ids[s])
        total = torch.zeros(len(found), emb.shape[1]).index_add_(0, inverse, p["pred"].float())
        return to_clip_space(snap(total / torch.bincount(inverse)[:, None], d, 20), d, zscored=False)

    with torch.no_grad():
        add("vectors", "plain", plain)
        add("vectors", "snap20", [snapped(s, r) for s, r in enumerate(P["runs"])])
        for beta in (0.25, 0.5, 0.75, 1.0):  # is the correction only the removal of what all embeddings share?
            add("minus_mean", str(beta), [v - beta * P["mean"] for v in plain])
        for name in [*CURVE, "val-only", "seed1", "seed2"]:
            net = Refiner(P["mean"], P["std"])
            net.load_state_dict(torch.load(ROOT / f"runs/e16/nets/{name}.pt", map_location="cpu"))
            mlp = [net.eval()(v) for v in plain]
            add("curve", name, mlp, n_pairs=n_pairs[name])
            if name == "main":
                add("vectors", "mlp", mlp)
                main = mlp[0]
        # the generator's input layer (linear + LayerNorm) on the MLP's vectors, as they are and with the norm of real ones
        path = next(Path.home().glob(".cache/huggingface/hub/models--h94--IP-Adapter/snapshots/*/sdxl_models/ip-adapter_sdxl_vit-h.safetensors"))
        with safe_open(path, "pt") as f:
            W, b, g, c = (f.get_tensor(f"image_proj.{k}").float() for k in ("proj.weight", "proj.bias", "norm.weight", "norm.bias"))
        tokens = lambda x: F.layer_norm((x @ W.T + b).view(len(x), -1, len(g)), (len(g),), g, c)
        real = bank.norm(dim=1).mean()
        out["norm"] = {"mlp": main.norm(dim=1).mean().item(), "real": real.item(), "cos_tokens_rescaled": F.cosine_similarity(
            tokens(main), tokens(main / main.norm(dim=1, keepdim=True) * real), dim=-1).mean().item()}
    own = [json.loads((ROOT / r / "metrics.json").read_text())["test"]["avg_repeats"] for r in P["runs"]]
    out["encoder_space"] = {k: [m[k] for m in own] for k in ("top1", "top5")}
    print("norm", out["norm"], "encoder space", {k: round(float(np.mean(v)), 4) for k, v in out["encoder_space"].items()})
    VECTORS.write_text(json.dumps(out, indent=1))


def pairs():
    """E16: top-1 of the corrected test vectors vs number of training pairs (left); DINOv2 2-way of the images (right)."""
    V = json.loads(VECTORS.read_text())
    top = lambda part, name: 100 * np.array(V[part][name]["top1"])
    images = lambda folder: np.array([json.loads((ROOT / "results/generated" / folder.format(s) / "scores.json").read_text())["two_way"]
                                      for s in range(10)])
    plain = "things-eeg2_clip-vit-h-cnn-clip-seed0-sub{}-avg"
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.75), gridspec_kw={"width_ratios": [1.25, 1]})
    thin = {"color": ORANGE, "lw": 0.5, "alpha": 0.35, "zorder": 1}  # one subject
    note = {"fontsize": 6, "color": GREY, "zorder": 2, "bbox": {"fc": "white", "ec": "none", "alpha": 0.85, "pad": 0.6}}
    thick = {"color": ORANGE, "lw": 1.4, "ms": 3.5, "zorder": 3}  # mean

    n = [V["curve"][k]["n_pairs"] for k in CURVE]
    y = np.array([top("curve", k) for k in CURVE])
    a.plot(n, y, **thin)
    a.plot(n, y.mean(1), "o-", **thick)
    a.plot([n[-1]] * 2, [top("curve", k).mean() for k in ("seed1", "seed2")], "o", mfc="white", mec=ORANGE, ms=3, mew=0.8, zorder=4)
    a.plot(V["curve"]["val-only"]["n_pairs"], top("curve", "val-only").mean(), "s", color=BLUE, ms=3.5, zorder=4)
    for value, style, text in ((top("vectors", "plain").mean(), "--", "plain vector"),
                               (100 * np.mean(V["encoder_space"]["top1"]), ":", "encoder's space")):
        a.axhline(value, color=GREY, lw=0.9, ls=style)
        a.text(n[-1] * 1.1, value - 0.6, text, ha="right", va="top", **note)
    a.set_xscale("log", base=2)
    a.set_xticks(n, [f"{v / 1000:.0f}k" for v in n])
    a.minorticks_off()
    a.set_ylim(0, None)
    a.set_xlabel("training pairs")
    a.set_ylabel("vectors: top-1 (%)")

    y = np.array([images(f) for f in (plain + "-test", "e6-mlp-sub{}", "e16-mlp-sub{}")])
    b.plot(range(3), y, **thin)
    b.plot(range(3), y.mean(1), "o-", **thick)
    snap = images(plain + "-snap20-test").mean()
    b.axhline(snap, color=GREY, lw=0.9, ls="--")
    b.text(-0.2, snap + 0.004, "snapping", ha="left", va="bottom", **note)
    b.set_xticks(range(3), ["plain", "30k", "162k"])
    b.set_xlim(-0.25, 2.25)
    b.set_xlabel("training pairs")
    b.set_ylabel("images: DINOv2 2-way")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(OUT / "pairs.pdf")
    plt.close(fig)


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

    sys.path.insert(0, str(ROOT / "src"))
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
    fig.savefig(FIGS / "snap_k.pdf", dpi=300)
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
    fig.savefig(FIGS / "generator_check.pdf", dpi=300)
    plt.close(fig)
    for p, k in zip(percentiles, picks):
        print(f"generator_check: P{p} test image {c['ids'][k]} ({c['concepts'][k]}) cos {c['cos_own'][k]:.4f}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or ["pipeline", "examples", "pairs"]:
        globals()[name]()
    print("wrote", *sorted(p.name for p in OUT.glob("*.pdf")))
