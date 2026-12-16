import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import SPLITS, check_splits, make_synthetic, only_subject, select_inputs, zscore_images  # noqa: E402
from generate import to_clip_space  # noqa: E402
from score import bootstrap_ci, score  # noqa: E402
from occlusion import other_image_trials, regions, windows  # noqa: E402
from losses import ClipLoss, CosineMSE  # noqa: E402
from metrics import average_repeats, retrieval  # noqa: E402
from models import build_model  # noqa: E402


@pytest.mark.parametrize("name", ["cnn", "transformer"])
def test_model_shapes(name):
    model = build_model(name, n_chans=64, n_times=120, out_dim=1024)
    assert model(torch.randn(8, 64, 120)).shape == (8, 1024)


def test_losses():
    y = torch.randn(16, 32)
    assert CosineMSE()(y, y).item() == pytest.approx(0.0, abs=1e-6)
    clip = ClipLoss()
    assert clip(y, y).item() < clip(torch.randn(16, 32), y).item()


def test_clip_ignores_duplicate_images():
    y = torch.randn(4, 32)
    y[1] = y[0]
    stim = torch.tensor([0, 0, 1, 2])
    # without the mask, trial 0 can't tell its image from its duplicate
    assert ClipLoss()(y, y, stim).item() < ClipLoss()(y, y).item()


def test_retrieval():
    bank = torch.randn(50, 32)
    bank_stim = torch.arange(50)
    stim = torch.tensor([3, 7, 7, 20])
    perfect = retrieval(bank[stim], stim, bank, bank_stim)
    assert perfect["top1"] == 1.0 and perfect["inv_norm_rank"] == 1.0
    worst = retrieval(-bank[stim], stim, bank, bank_stim)
    assert worst["top5"] == 0.0


def test_average_repeats():
    pred = torch.tensor([[1.0], [3.0], [5.0]])
    avg, stim, subject = average_repeats(pred, torch.tensor([2, 2, 2]), torch.tensor([0, 0, 1]))
    assert avg.squeeze().tolist() == [2.0, 5.0]
    assert stim.tolist() == [2, 2] and subject.tolist() == [0, 1]


def test_check_splits():
    data = make_synthetic(n_images=50)
    check_splits(data)
    data["stim"]["test"][0] = data["stim"]["train"][0]  # one image leaks from train to test
    with pytest.raises(ValueError):
        check_splits(data)


def test_only_subject():
    data = only_subject(make_synthetic(n_images=50), 1)
    for s in SPLITS:
        assert (data["subject"][s] == 1).all()
        assert len(data["X"][s]) == len(data["stim"][s]) > 0


def test_to_clip_space():
    data = make_synthetic(n_images=50)
    ids = data["stim"]["test"].unique()
    raw = data["image_emb"][ids]
    train_norm = data["image_emb"][data["stim"]["train"]].norm(dim=1).mean()
    # a perfect prediction, at any scale, in z-scored or raw space, comes back as the true embedding
    for pred, zscored in ((7 * zscore_images(data)[ids], True), (0.1 * raw, False)):
        out = to_clip_space(pred, data, zscored)
        assert torch.nn.functional.cosine_similarity(out, raw).min() > 0.99
        assert torch.allclose(out.norm(dim=1), train_norm.expand(len(ids)))


def test_score_two_way():
    gen, seen = torch.randn(20, 16), torch.randn(20, 16)
    sim = torch.nn.functional.normalize(gen, dim=-1) @ torch.nn.functional.normalize(seen, dim=-1).T
    pairs = [float(sim[i, i] > sim[i, j]) for i in range(20) for j in range(20) if i != j]
    assert score(gen, seen)["two_way"] == pytest.approx(sum(pairs) / len(pairs))
    assert score(seen, seen)["two_way"] == 1.0 and score(seen, seen)["top1"] == 1.0


def test_bootstrap_ci():
    assert bootstrap_ci(torch.full((50,), 0.7)) == pytest.approx([0.7, 0.7])
    lo, hi = bootstrap_ci(torch.rand(200))
    assert lo < 0.5 < hi and hi - lo < 0.15


def test_occlusion_masks():
    r = regions(["Fp1", "AFz", "Fz", "FC1", "FT9", "T7", "TP10", "Cz", "CP2", "Pz", "PO7", "Oz", "Iz", "M1"])
    assert r["prefrontal"] == [0, 1] and r["temporal"] == [4, 5, 6] and r["occipital"] == [11, 12]
    assert r["other"] == [13]
    w = windows(120, 120.0)
    assert len(w) == 10 and w["0-100 ms"] == slice(0, 12) and w["900-1000 ms"] == slice(108, 120)
    stim = torch.tensor([0, 0, 0, 1, 2, 2])
    donor = other_image_trials(stim, torch.Generator().manual_seed(0))
    assert (stim[donor] != stim).all()


def test_select_inputs():
    data = make_synthetic(n_images=50, n_chans=4, n_times=120)
    data["channels"] = ["O1", "Oz", "O2", "Fz"]
    out = select_inputs(data, ["oz", "Fz"], (0.1, 0.5))
    assert out["channels"] == ["Oz", "Fz"]
    assert out["X"]["train"].shape[1:] == (2, 48)
    assert torch.equal(out["X"]["test"], data["X"]["test"][:, [1, 3], 12:60])
    assert select_inputs(data) is data
    with pytest.raises(ValueError):
        select_inputs(data, ["Cz"])
    with pytest.raises(ValueError):  # 48 samples: shorter than the CNN's kernel + pooling
        build_model("cnn", 2, 48, 16)


@pytest.mark.parametrize("encoder,loss", [("cnn", "clip"), ("transformer", "mse")])
def test_training_beats_chance(tmp_path, encoder, loss):
    cmd = [sys.executable, str(ROOT / "train.py"), "--data", "synthetic", "--encoder", encoder,
           "--loss", loss, "--epochs", "4", "--out", str(tmp_path), "--device", "cpu"]
    subprocess.run(cmd, check=True, capture_output=True)
    result = json.loads((tmp_path / f"{encoder}-{loss}-seed0" / "metrics.json").read_text())
    test = result["test"]["trial"]
    assert test["top5"] > 3 * 5 / test["n_candidates"]
