import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import SPLITS, check_splits, euclidean_align, make_synthetic, only_subject, select_inputs, zscore_images  # noqa: E402
from generate import snap, snap_raw, to_clip_space  # noqa: E402
from score import benchmark, bootstrap_ci, score  # noqa: E402
from occlusion import other_image_trials, regions, windows  # noqa: E402
from refine import Prior, Refiner, fit_ridge, train_mlp  # noqa: E402
from bridge import fit_mappers  # noqa: E402
from adapt import make_fold  # noqa: E402
from invert import train_g  # noqa: E402
from combine_data import combine  # noqa: E402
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


def test_snap():
    data = make_synthetic(n_images=50)
    train_ids = data["stim"]["train"].unique()
    target = zscore_images(data)[train_ids[3]]
    out = snap(target[None] * 5, data, 1)  # a prediction pointing at training image 3 becomes its raw embedding
    assert torch.allclose(out[0], data["image_emb"][train_ids[3]])
    assert snap(target[None], data, 4).shape == (1, data["image_emb"].shape[1])
    other = torch.randn(len(data["image_emb"]), 3)  # neighbours found in the encoder's space, other embeddings averaged
    assert torch.allclose(snap(target[None] * 5, data, 1, out_emb=other)[0], other[train_ids[3]])
    raw = data["image_emb"][train_ids[7]]
    assert torch.allclose(snap_raw(raw[None] * 3 - 2 * data["image_emb"][train_ids].mean(0), data, 1)[0], raw)


def test_refiners():
    g = torch.Generator().manual_seed(0)
    y = torch.randn(300, 8, generator=g) + 3
    x = y @ torch.randn(8, 8, generator=g) * 0.1 + 1  # a noiseless linear distortion
    mean, std = y.mean(0), y.std(0)
    ridge = fit_ridge(x[:250], y[:250], x[250:], y[250:], mean, std)
    assert torch.nn.functional.mse_loss(ridge(x[250:]), y[250:]) < 0.05
    net = train_mlp(x[:250], y[:250], x[250:], y[250:], mean, std, "cpu", epochs=2)
    assert net(x[:5]).shape == (5, 8)
    prior = Prior(mean, std, steps=20)
    assert prior.loss(x[:16], y[:16]).ndim == 0 and prior.sample(x[:5], n_steps=4).shape == (5, 8)
    tuned = train_mlp(x[:250], y[:250], x[250:], y[250:], mean, std, "cpu", epochs=1, net=net, lr=1e-4)
    assert tuned is net  # fine-tunes the given refiner


def test_euclidean_align():
    data = make_synthetic(n_images=40, repeats=2, n_chans=6, n_times=50, dim=8)
    mix = torch.randn(6, 6, generator=torch.Generator().manual_seed(1))
    keep = data["subject"]["train"] == 1
    data["X"]["train"][keep] = torch.einsum("cd,ndt->nct", mix, data["X"]["train"][keep].float()).half()  # other headset
    out = euclidean_align(data)
    for subject in (0, 1):
        x = out["X"]["train"][data["subject"]["train"] == subject].float()
        R = torch.einsum("nct,ndt->cd", x, x) / (len(x) * x.shape[-1])
        assert torch.allclose(R, torch.eye(6), atol=0.02)
    assert all(out["X"][s].shape == data["X"][s].shape for s in SPLITS)
    assert not torch.equal(out["X"]["test"], data["X"]["test"])  # val and test use the train-trial transform


def test_invert_g():
    g_ = torch.Generator().manual_seed(0)
    y = torch.randn(400, 8, generator=g_) + 2
    m = y + 0.8 * torch.randn(400, 8, generator=g_)
    mean, std = y.mean(0), y.std(0)
    S = Refiner(mean, std)
    torch.nn.init.zeros_(S.mlp.out.weight); torch.nn.init.zeros_(S.mlp.out.bias)  # emulator = identity
    held = torch.arange(400) >= 360
    g = train_g(S, m, y, held, mean, std, trust=0.1, device="cpu", epochs=100)
    norm = lambda t: (t - mean) / std
    with torch.no_grad():
        after = torch.nn.functional.mse_loss(norm(g(m[held])), norm(y[held]))
    assert after < torch.nn.functional.mse_loss(norm(m[held]), norm(y[held]))


def test_adapt_folds():
    data = make_synthetic(n_images=40, repeats=2, n_chans=4, n_times=50, dim=8)
    held = []
    for k in range(5):
        fold = make_fold(data, k)
        check_splits(fold)  # the held-out fold shares no image with the fold's training images
        assert len(fold["X"]["test"]) == len(fold["stim"]["test"]) == len(fold["subject"]["test"])
        held.append(fold["stim"]["test"].unique())
    held = torch.cat(held)
    assert len(held) == len(held.unique()) and set(held.tolist()) == set(data["stim"]["train"].unique().tolist())


def test_bridge_mapper():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, 6, generator=g)
    y = x @ torch.randn(6, 4, generator=g) + 2  # another space, linearly related
    results = fit_mappers(x[:300], y[:300], x[300:], y[300:], "cpu")
    err, ridge = results["ridge"]
    assert err < 0.01 and ridge(x[300:]).shape == (100, 4)


def test_score_two_way():
    gen, seen = torch.randn(20, 16), torch.randn(20, 16)
    sim = torch.nn.functional.normalize(gen, dim=-1) @ torch.nn.functional.normalize(seen, dim=-1).T
    pairs = [float(sim[i, i] > sim[i, j]) for i in range(20) for j in range(20) if i != j]
    assert score(gen, seen)["two_way"] == pytest.approx(sum(pairs) / len(pairs))
    assert score(seen, seen)["two_way"] == 1.0 and score(seen, seen)["top1"] == 1.0


def test_benchmark_identical_images():
    g = torch.Generator().manual_seed(0)
    px = torch.rand(6, 3, 32, 32, generator=g)
    feat = {k: torch.randn(6, 10, generator=g) for k in ("alexnet2", "alexnet5", "inception", "clip", "effnet", "swav")}
    out = benchmark(px, px, feat, feat)
    assert all(abs(out[k] - 1) < 1e-5 for k in ("pixcorr", "ssim", "alexnet2", "alexnet5", "inception", "clip"))
    assert out["effnet"] < 1e-5 and out["swav"] < 1e-5
    assert abs(out["pixcorr_chance"]) < 0.1 and out["effnet_chance"] > 0.5  # unrelated random images


def test_combine_data():
    a, b = make_synthetic(n_images=50, n_chans=4), make_synthetic(n_images=40, n_subjects=3, n_chans=3, seed=1)
    for d, chans, name in ((a, ["Fp1", "Cz", "Oz", "T7"], "a"), (b, ["oz", "Fp1", "Pz"], "b")):
        d.update(channels=chans, subjects=[f"s{i}" for i in range(len(d["subject"]["train"].unique()))])
        d["meta"] = {**d["meta"], "dataset": name, "target": "same"}
    leaked = a["stim"]["test"][0].item()  # b also shows this test image of a, under the same file name
    b_image = b["stim"]["train"][0].item()
    b["image_paths"][b_image] = "other/folder/" + Path(a["image_paths"][leaked]).name
    out = combine(a, b, subjects2=[0, 2])
    assert out["channels"] == ["Fp1", "Oz"]
    assert out["X"]["train"].shape[1] == 2 and torch.equal(out["X"]["test"], a["X"]["test"][:, [0, 2]])
    assert torch.equal(out["stim"]["test"], a["stim"]["test"])  # val and test are the first file's only
    assert torch.equal(out["stim"]["val"], a["stim"]["val"]) and torch.equal(out["X"]["val"], a["X"]["val"][:, [0, 2]])
    added = out["stim"]["train"][len(a["stim"]["train"]):]
    assert added.min() >= 50 and (added != b_image + 50).all()
    a_test = {Path(a["image_paths"][k]).name for k in a["stim"]["test"].tolist()}  # synthetic names repeat: some leak
    kept = torch.isin(b["subject"]["val"], torch.tensor([0, 2])) & torch.tensor(
        [Path(b["image_paths"][k]).name not in a_test for k in b["stim"]["val"].tolist()])
    assert kept.any() and torch.isin(b["stim"]["val"][kept] + 50, added).all()  # the second file's val trials train
    j = kept.nonzero()[0, 0]  # its EEG came along, channels by name (b's Fp1, oz)
    i = (out["stim"]["train"] == b["stim"]["val"][j] + 50).nonzero()[0, 0]
    assert torch.equal(out["X"]["train"][i], b["X"]["val"][j][[1, 0]])
    assert set(out["subject"]["train"].unique().tolist()) == {0, 1, 2, 4}
    assert len(out["image_emb"]) == 90 and out["meta"]["combined"]["dropped_trials"] > 0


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
