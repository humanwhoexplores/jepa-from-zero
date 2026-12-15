"""All the knobs in one place.

`get_config()` returns a plain dict. Pass overrides as keyword arguments:

    cfg = get_config(epochs=50, batch_size=128)
    cfg = get_config(preset="quick")   # 2 short epochs, to check the pipeline
    cfg = get_config(preset="smoke")   # tiny model + fake data, runs on CPU in seconds
"""

DEFAULT = dict(
    run_name="v0.1-cifar10-mini",
    seed=0,
    # data
    dataset="cifar10",          # "cifar10" or "fake" (random images, no download)
    img_size=32, patch_size=4,
    # encoder (context encoder and target encoder share this architecture)
    enc_dim=192, enc_depth=6, enc_heads=3,
    # predictor: narrower and a bit shallower than the encoder
    pred_dim=96, pred_depth=4, pred_heads=3,
    # masking (fractions of the patch grid)
    num_targets=4, target_scale=(0.15, 0.2), target_aspect=(0.75, 1.5),
    context_scale=(0.85, 1.0),
    # optimisation
    batch_size=256, epochs=100, lr=1e-3, min_lr=1e-6, warmup_epochs=10,
    weight_decay=0.05,
    ema_start=0.996, ema_end=1.0,   # target-encoder momentum, ramps up to 1.0
    num_workers=2,
    # checkpointing: last.pt is overwritten every epoch; a permanent copy is kept every N epochs
    keep_every_epochs=25,
    # linear probe
    probe_epochs=100,
)

PRESETS = {
    # Same model, 2 short epochs: checks the real pipeline end to end on Colab.
    "quick": dict(epochs=2, warmup_epochs=1, probe_epochs=5),
    # Tiny model and fake data: catches shape bugs on a laptop CPU in seconds.
    "smoke": dict(dataset="fake", fake_train_size=64, fake_test_size=32,
                  enc_dim=32, enc_depth=2, enc_heads=2, pred_dim=16, pred_depth=1, pred_heads=2,
                  batch_size=16, epochs=2, warmup_epochs=1, num_workers=0, probe_epochs=2),
}


def get_config(preset=None, **overrides):
    cfg = dict(DEFAULT, fake_train_size=2048, fake_test_size=512)
    if preset is not None:
        cfg.update(PRESETS[preset])
    unknown = set(overrides) - set(cfg)
    assert not unknown, f"unknown config keys: {unknown}"
    cfg.update(overrides)
    assert cfg["img_size"] % cfg["patch_size"] == 0, "img_size must be divisible by patch_size"
    assert cfg["enc_dim"] % cfg["enc_heads"] == 0 and cfg["pred_dim"] % cfg["pred_heads"] == 0
    assert cfg["enc_dim"] % 4 == 0 and cfg["pred_dim"] % 4 == 0, "2D sin-cos pos embed needs dim % 4 == 0"
    return cfg


def grid_size(cfg):
    """Number of patches along one side, e.g. 32 // 4 = 8 (so 8 x 8 = 64 patches)."""
    return cfg["img_size"] // cfg["patch_size"]
