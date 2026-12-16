import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import SPLITS, check_splits, make_synthetic, only_subject  # noqa: E402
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


@pytest.mark.parametrize("encoder,loss", [("cnn", "clip"), ("transformer", "mse")])
def test_training_beats_chance(tmp_path, encoder, loss):
    cmd = [sys.executable, str(ROOT / "train.py"), "--data", "synthetic", "--encoder", encoder,
           "--loss", loss, "--epochs", "4", "--out", str(tmp_path), "--device", "cpu"]
    subprocess.run(cmd, check=True, capture_output=True)
    result = json.loads((tmp_path / f"{encoder}-{loss}-seed0" / "metrics.json").read_text())
    test = result["test"]["trial"]
    assert test["top5"] > 3 * 5 / test["n_candidates"]
