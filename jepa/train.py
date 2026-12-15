"""I-JEPA pretraining loop with checkpointing, auto-resume and crash logging.

Everything a run produces goes into `run_dir`:

    run_dir/
      config.json          the config this run uses
      train.log            one line per epoch (plus start/resume/crash messages)
      metrics.csv          epoch, loss, feature std, lr, ema, minutes
      status.json          {"state": "running" | "finished" | "crashed" | "stopped", ...}
      errors.log           full Python traceback of every crash, with a timestamp
      random_init.pt       the encoder before training (baseline for the linear probe)
      checkpoints/last.pt  overwritten after every epoch; training resumes from here
      checkpoints/epoch_XXX.pt  permanent copies every `keep_every_epochs` epochs
      final.pt             weights after the last epoch

Run it again with the same `run_dir` and it continues where it stopped.

One training step:
  1. Targets: the target encoder sees the FULL image (no grad); layer-norm its output and pick
     out the embeddings at each target block.
  2. Context: the context encoder sees only the visible context patches.
  3. Predict: the predictor guesses the target embeddings from context + target positions.
  4. Loss: smooth-L1 between prediction and target. Backprop updates context encoder + predictor.
  5. EMA: nudge the target encoder toward the context encoder, t = m*t + (1-m)*c, with m
     ramping from ema_start to ema_end on a cosine schedule.

Collapse monitor: `feature std` is the per-dimension std, across the batch, of the target
encoder's mean-pooled features. If it heads to ~0 while the loss also goes to ~0, the model has
collapsed (it outputs the same thing for every image).
"""
import argparse
import copy
import datetime
import json
import math
import os
import random
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

from .config import get_config
from .data import get_datasets, make_train_loader, train_transform, eval_transform
from .model import build_models, gather_tokens, count_params


# ----------------------------------------------------------------------------- small helpers

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class RunFiles:
    """Paths and tiny writers for everything inside run_dir."""

    def __init__(self, run_dir):
        self.dir = run_dir
        self.ckpt_dir = os.path.join(run_dir, "checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.last_ckpt = os.path.join(self.ckpt_dir, "last.pt")

    def path(self, name):
        return os.path.join(self.dir, name)

    def log(self, msg):
        line = f"[{now()}] {msg}"
        print(line, flush=True)
        with open(self.path("train.log"), "a") as f:
            f.write(line + "\n")

    def status(self, state, **extra):
        with open(self.path("status.json"), "w") as f:
            json.dump(dict(state=state, updated=now(), **extra), f, indent=2)

    def metrics_row(self, row):
        path = self.path("metrics.csv")
        new = not os.path.exists(path)
        with open(path, "a") as f:
            if new:
                f.write(",".join(row.keys()) + "\n")
            f.write(",".join(str(v) for v in row.values()) + "\n")

    def error(self, tb):
        with open(self.path("errors.log"), "a") as f:
            f.write(f"\n===== crash at {now()} =====\n{tb}\n")


def atomic_save(obj, path):
    """Save to a temp file, then rename. A disconnect mid-save can't corrupt the old checkpoint."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def param_groups(*modules, wd):
    """Don't apply weight decay to biases, LayerNorm weights or the mask token."""
    decay, no_decay = [], []
    for mod in modules:
        for n, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim < 2 or "mask_token" in n else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step, cfg, total_steps, warmup_steps):
    """Linear warmup, then cosine decay to min_lr."""
    if step < warmup_steps:
        return cfg["lr"] * (step + 1) / warmup_steps
    t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * t))


def ema_at(step, cfg, total_steps):
    """Target-encoder momentum, ramps from ema_start to ema_end."""
    t = step / max(1, total_steps)
    return cfg["ema_end"] - (cfg["ema_end"] - cfg["ema_start"]) * (1 + math.cos(math.pi * t)) / 2


# ----------------------------------------------------------------------------- one step

def jepa_loss(context_encoder, target_encoder, predictor, imgs, ctx_idx, tgt_idx):
    """Forward pass only. Returns (loss, feature_std). Shapes are asserted so mistakes fail loudly."""
    M, B, Nt = tgt_idx.shape
    assert imgs.size(0) == B and ctx_idx.size(0) == B, (imgs.shape, ctx_idx.shape, tgt_idx.shape)
    # 1) targets from the full image, no gradients
    with torch.no_grad():
        h = target_encoder(imgs)                                       # (B, N, D)
        h = F.layer_norm(h, (h.size(-1),))
        feat_std = h.float().mean(1).std(0).mean().item()              # collapse monitor
        targets = torch.cat([gather_tokens(h, tgt_idx[m]) for m in range(M)])   # (M*B, Nt, D)
    # 2) encode only the visible context patches
    z = context_encoder(imgs, keep_idx=ctx_idx)                        # (B, Nc, D)
    # 3) predict every target block (context repeated once per block)
    pred = predictor(z.repeat(M, 1, 1), ctx_idx.repeat(M, 1), tgt_idx.reshape(M * B, Nt))
    assert pred.shape == targets.shape, (pred.shape, targets.shape)
    # 4) loss in representation space
    loss = F.smooth_l1_loss(pred.float(), targets.float())
    return loss, feat_std


# ----------------------------------------------------------------------------- the loop

def train(cfg, run_dir, data_dir, device=None):
    """Pretrain I-JEPA. Resumes automatically from run_dir/checkpoints/last.pt if it exists.

    Returns a dict with the models and the training history.
    """
    files = RunFiles(run_dir)
    try:
        return _train(cfg, files, data_dir, device)
    except KeyboardInterrupt:
        files.log("stopped by user (KeyboardInterrupt). Rerun to resume from the last checkpoint.")
        files.status("stopped")
        raise
    except Exception:
        tb = traceback.format_exc()
        files.error(tb)
        files.log(f"CRASHED, traceback saved to {files.path('errors.log')}")
        files.status("crashed", error=tb.strip().splitlines()[-1])
        raise


def _train(cfg, files, data_dir, device):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device == "cuda"
    seed_everything(cfg["seed"])

    with open(files.path("config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    train_set, _ = get_datasets(cfg, data_dir, train_transform(cfg), eval_transform(cfg))
    loader = make_train_loader(cfg, train_set, device)
    context_encoder, target_encoder, predictor = build_models(cfg, device)

    optimizer = torch.optim.AdamW(param_groups(context_encoder, predictor, wd=cfg["weight_decay"]),
                                  lr=cfg["lr"], betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    steps_per_epoch = len(loader)
    assert steps_per_epoch > 0, "dataset smaller than one batch; lower batch_size"
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = cfg["warmup_epochs"] * steps_per_epoch

    # ---- resume or start fresh
    history = {"loss": [], "std": []}
    start_epoch, step = 0, 0
    if os.path.exists(files.last_ckpt):
        ck = torch.load(files.last_ckpt, map_location=device, weights_only=False)
        context_encoder.load_state_dict(ck["context_encoder"])
        target_encoder.load_state_dict(ck["target_encoder"])
        predictor.load_state_dict(ck["predictor"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, step, history = ck["epoch"], ck["step"], ck["history"]
        files.log(f"RESUMED from {files.last_ckpt}: {start_epoch}/{cfg['epochs']} epochs already done")
    else:
        atomic_save(copy.deepcopy(target_encoder).cpu().state_dict(), files.path("random_init.pt"))
        files.log(f"START run on {device} | context encoder {count_params(context_encoder):.2f}M params "
                  f"| predictor {count_params(predictor):.2f}M params | {steps_per_epoch} steps/epoch")

    files.status("running", epoch=start_epoch, epochs=cfg["epochs"])
    t0 = time.time()
    trainable = list(context_encoder.parameters()) + list(predictor.parameters())

    for epoch in range(start_epoch, cfg["epochs"]):
        context_encoder.train(); predictor.train()
        ep_loss, ep_std, n = 0.0, 0.0, 0
        for imgs, _labels, ctx_idx, tgt_idx in loader:            # labels are ignored!
            imgs = imgs.to(device, non_blocking=True)
            ctx_idx, tgt_idx = ctx_idx.to(device), tgt_idx.to(device)
            for g in optimizer.param_groups:
                g["lr"] = lr_at(step, cfg, total_steps, warmup_steps)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss, feat_std = jepa_loss(context_encoder, target_encoder, predictor, imgs, ctx_idx, tgt_idx)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss became {loss.item()} at epoch {epoch + 1}, step {step}")

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()

            # 5) EMA update of the target encoder
            m = ema_at(step, cfg, total_steps)
            with torch.no_grad():
                for pt, pc in zip(target_encoder.parameters(), context_encoder.parameters()):
                    pt.mul_(m).add_(pc.detach(), alpha=1 - m)

            history["loss"].append(loss.item()); history["std"].append(feat_std)
            ep_loss += loss.item(); ep_std += feat_std; n += 1; step += 1

        # ---- end of epoch: log + checkpoint
        row = dict(epoch=epoch + 1, loss=round(ep_loss / n, 5), feature_std=round(ep_std / n, 5),
                   lr=f"{lr_at(step - 1, cfg, total_steps, warmup_steps):.2e}",
                   ema=round(ema_at(step - 1, cfg, total_steps), 5),
                   minutes=round((time.time() - t0) / 60, 2))
        files.metrics_row(row)
        files.log(f"epoch {row['epoch']:3d}/{cfg['epochs']} | loss {row['loss']:.4f} "
                  f"| feature std {row['feature_std']:.4f} | lr {row['lr']} | ema {row['ema']:.4f} "
                  f"| {row['minutes']:.1f} min this session")
        ck = dict(epoch=epoch + 1, step=step, history=history, cfg=cfg,
                  context_encoder=context_encoder.state_dict(), target_encoder=target_encoder.state_dict(),
                  predictor=predictor.state_dict(), optimizer=optimizer.state_dict(),
                  scaler=scaler.state_dict())
        atomic_save(ck, files.last_ckpt)
        if (epoch + 1) % cfg["keep_every_epochs"] == 0:
            atomic_save(ck, os.path.join(files.ckpt_dir, f"epoch_{epoch + 1:03d}.pt"))
        files.status("running", epoch=epoch + 1, epochs=cfg["epochs"])

    atomic_save({"target_encoder": target_encoder.state_dict(), "context_encoder": context_encoder.state_dict(),
                 "predictor": predictor.state_dict(), "cfg": cfg}, files.path("final.pt"))
    files.status("finished", epoch=cfg["epochs"], epochs=cfg["epochs"])
    files.log(f"FINISHED {cfg['epochs']} epochs, weights saved to {files.path('final.pt')}")
    return dict(context_encoder=context_encoder, target_encoder=target_encoder, predictor=predictor,
                history=history, device=device)


# ----------------------------------------------------------------------------- command line

def main():
    p = argparse.ArgumentParser(description="Pretrain mini I-JEPA (resumes automatically).")
    p.add_argument("--preset", choices=["quick", "smoke"], default=None)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--probe", action="store_true", help="run the linear probe after training")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config values, e.g. --set epochs=50 lr=5e-4")
    args = p.parse_args()
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        try:
            overrides[key] = json.loads(value)     # numbers, true/false, [lists]
        except json.JSONDecodeError:
            overrides[key] = value                 # plain strings, e.g. dataset=fake
    cfg = get_config(args.preset, **overrides)
    out = train(cfg, args.run_dir, args.data_dir)
    if args.probe:
        from .probe import run_probes
        run_probes(cfg, args.run_dir, args.data_dir, out["target_encoder"], out["device"])


if __name__ == "__main__":
    main()
