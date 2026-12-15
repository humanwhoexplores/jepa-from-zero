"""Linear probe: did pretraining learn anything useful?

Freeze an encoder, average its patch embeddings into one vector per image, and train ONLY a
linear classifier on top using the labels. We do the same with the random-init encoder as a
baseline; the gap between the two is what self-supervised pretraining bought you.
"""
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import get_datasets, eval_transform
from .model import ViTEncoder
from .train import now


@torch.no_grad()
def extract_features(encoder, dataset, device, num_workers=2, bs=512):
    encoder = encoder.to(device).eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=bs, shuffle=False, num_workers=num_workers)
    feats, labels = [], []
    for x, y in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            f = encoder(x.to(device)).mean(1)                    # mean-pool patch tokens -> (B, D)
        feats.append(f.float().cpu()); labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def linear_probe(encoder, cfg, data_dir, device, epochs=None, name=""):
    epochs = epochs or cfg["probe_epochs"]
    tf = eval_transform(cfg)
    probe_train, probe_test = get_datasets(cfg, data_dir, tf, tf)   # no augmentation for the probe
    Xtr, ytr = extract_features(encoder, probe_train, device, cfg["num_workers"])
    Xte, yte = extract_features(encoder, probe_test, device, cfg["num_workers"])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6                        # standardise features
    Xtr, Xte = ((Xtr - mu) / sd).to(device), ((Xte - mu) / sd).to(device)
    ytr, yte = ytr.to(device), yte.to(device)
    clf = nn.Linear(Xtr.size(1), 10).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(Xtr), 1024):
            idx = perm[i:i + 1024]
            loss = F.cross_entropy(clf(Xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (clf(Xte).argmax(1) == yte).float().mean().item()
    print(f"{name:>22s} linear-probe test accuracy: {acc * 100:.1f}%")
    return acc


def load_random_init(cfg, run_dir):
    enc = ViTEncoder(cfg["img_size"], cfg["patch_size"], cfg["enc_dim"], cfg["enc_depth"], cfg["enc_heads"])
    enc.load_state_dict(torch.load(os.path.join(run_dir, "random_init.pt"), map_location="cpu"))
    return enc


def run_probes(cfg, run_dir, data_dir, target_encoder, device):
    """Probe random-init vs trained encoder, append the result to run_dir/probe_results.jsonl."""
    acc_random = linear_probe(load_random_init(cfg, run_dir), cfg, data_dir, device, name="random init encoder")
    acc_jepa = linear_probe(target_encoder, cfg, data_dir, device, name="I-JEPA target encoder")
    with open(os.path.join(run_dir, "probe_results.jsonl"), "a") as f:
        f.write(json.dumps(dict(time=now(), random_init=acc_random, ijepa=acc_jepa,
                                probe_epochs=cfg["probe_epochs"])) + "\n")
    return acc_random, acc_jepa
