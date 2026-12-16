"""CPU smoke tests with fake data. Run before every push:   python -m pytest -q

They catch shape mismatches, broken checkpoint/resume and broken crash logging in ~30 seconds,
without a GPU or a dataset download.
"""
import json
import os

import pytest
import torch

from jepa.config import get_config, grid_size
from jepa.data import MultiBlockMaskCollator
from jepa.model import build_models
from jepa.train import train, jepa_loss
from jepa.probe import run_probes


# Configs we will actually use later in the roadmap: CIFAR-size and STL-10-size images.
SHAPES = [
    dict(img_size=32, patch_size=4),
    dict(img_size=96, patch_size=8),
    dict(img_size=64, patch_size=16, num_targets=2),
]


@pytest.mark.parametrize("shape", SHAPES)
def test_masks_and_forward_shapes(shape):
    cfg = get_config("smoke", **shape)
    g = grid_size(cfg)
    collate = MultiBlockMaskCollator(g, cfg["num_targets"], cfg["target_scale"],
                                     cfg["target_aspect"], cfg["context_scale"])
    batch = [(torch.randn(3, cfg["img_size"], cfg["img_size"]), 0) for _ in range(5)]
    imgs, labels, ctx_idx, tgt_idx = collate(batch)
    M, B, Nt = tgt_idx.shape
    assert (M, B) == (cfg["num_targets"], 5)
    assert ctx_idx.shape[0] == 5 and ctx_idx.shape[1] >= 1
    assert ctx_idx.max() < g * g and tgt_idx.max() < g * g
    # context must never contain a target patch
    for b in range(B):
        assert not set(ctx_idx[b].tolist()) & set(tgt_idx[:, b].flatten().tolist())

    ctx_enc, tgt_enc, pred = build_models(cfg, "cpu")
    loss, std = jepa_loss(ctx_enc, tgt_enc, pred, imgs, ctx_idx, tgt_idx)
    assert torch.isfinite(loss) and std >= 0
    loss.backward()


def test_train_resume_and_probe(tmp_path):
    run_dir, data_dir = str(tmp_path / "run"), str(tmp_path / "data")
    cfg = get_config("smoke", epochs=2)
    out = train(cfg, run_dir, data_dir, device="cpu")
    assert len(out["history"]["loss"]) == 2 * (cfg["fake_train_size"] // cfg["batch_size"])
    assert json.load(open(os.path.join(run_dir, "status.json")))["state"] == "finished"
    for name in ["final.pt", "random_init.pt", "checkpoints/last.pt", "metrics.csv", "train.log"]:
        assert os.path.exists(os.path.join(run_dir, name)), name

    # Ask for 3 epochs with the same run_dir: it should resume and train only 1 more.
    cfg3 = get_config("smoke", epochs=3)
    out = train(cfg3, run_dir, data_dir, device="cpu")
    assert len(out["history"]["loss"]) == 3 * (cfg["fake_train_size"] // cfg["batch_size"])
    assert "RESUMED" in open(os.path.join(run_dir, "train.log")).read()
    assert len(open(os.path.join(run_dir, "metrics.csv")).read().strip().splitlines()) == 1 + 3

    acc_random, acc_jepa = run_probes(cfg3, run_dir, data_dir, out["target_encoder"], "cpu")
    assert 0.0 <= acc_random <= 1.0 and 0.0 <= acc_jepa <= 1.0


def test_crash_is_logged(tmp_path, monkeypatch):
    run_dir = str(tmp_path / "run")
    import importlib
    T = importlib.import_module("jepa.train")   # the module, not the train() function

    def boom(*a, **k):
        raise RuntimeError("size mismatch (fake crash for the test)")
    monkeypatch.setattr(T, "jepa_loss", boom)
    with pytest.raises(RuntimeError):
        train(get_config("smoke"), run_dir, str(tmp_path / "data"), device="cpu")
    assert "size mismatch" in open(os.path.join(run_dir, "errors.log")).read()
    assert json.load(open(os.path.join(run_dir, "status.json")))["state"] == "crashed"


def test_default_model_forward():
    """The real v0.1 model size (not the tiny smoke model) on one fake CIFAR batch."""
    cfg = get_config(dataset="fake")
    collate = MultiBlockMaskCollator(grid_size(cfg), cfg["num_targets"], cfg["target_scale"],
                                     cfg["target_aspect"], cfg["context_scale"])
    imgs, _, ctx_idx, tgt_idx = collate([(torch.randn(3, 32, 32), 0) for _ in range(4)])
    ctx_enc, tgt_enc, pred = build_models(cfg, "cpu")
    loss, _ = jepa_loss(ctx_enc, tgt_enc, pred, imgs, ctx_idx, tgt_idx)
    assert torch.isfinite(loss)


def test_export_and_load_pretrained(tmp_path):
    """Export a trained run the way push_to_hub does, load it back, check the outputs match."""
    pytest.importorskip("safetensors")
    from PIL import Image
    from jepa.hub import export, load_pretrained, preprocess

    run_dir = str(tmp_path / "run")
    cfg = get_config("smoke", epochs=1)
    out = train(cfg, run_dir, str(tmp_path / "data"), device="cpu")
    run_probes(cfg, run_dir, str(tmp_path / "data"), out["target_encoder"], "cpu")

    hub_dir = export(run_dir, str(tmp_path / "hub"), "someone/mini-ijepa")
    for name in ["model.safetensors", "config.json", "README.md"]:
        assert os.path.exists(os.path.join(hub_dir, name)), name
    assert "Linear probe" in open(os.path.join(hub_dir, "README.md")).read()

    encoder = load_pretrained(hub_dir)
    x = preprocess([Image.new("RGB", (40, 50), (i * 40, 100, 200)) for i in range(3)])
    assert x.shape == (3, 3, 32, 32)
    with torch.no_grad():
        expected = out["target_encoder"].eval()(x)
        assert torch.allclose(encoder(x), expected, atol=1e-6)


def test_push_to_hub_calls(tmp_path, monkeypatch):
    """push_to_hub without network: check it creates the repo and uploads the 3 files."""
    pytest.importorskip("huggingface_hub")
    import huggingface_hub
    from jepa.hub import push_to_hub

    run_dir = str(tmp_path / "run")
    train(get_config("smoke", epochs=1), run_dir, str(tmp_path / "data"), device="cpu")
    calls = {}

    class FakeApi:
        def __init__(self, token=None): calls["token"] = token
        def create_repo(self, repo_id, private, exist_ok): calls["repo"] = (repo_id, private)
        def upload_folder(self, folder_path, repo_id, commit_message):
            calls["files"] = sorted(os.listdir(folder_path))
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)

    url = push_to_hub(run_dir, "someone/mini-ijepa", token="hf_fake")
    assert url == "https://huggingface.co/someone/mini-ijepa"
    assert calls["repo"] == ("someone/mini-ijepa", False)
    assert calls["files"] == ["README.md", "config.json", "model.safetensors"]
