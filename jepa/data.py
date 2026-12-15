"""Data: CIFAR-10 (or fake images) and the I-JEPA multi-block mask collator.

JEPA does NOT need heavy augmentations (no colour jitter, no blur). We only use a random
resized crop and a horizontal flip. Labels are loaded but never used during pretraining;
only the linear probe uses them.
"""
import math
import random

import numpy as np
import torch
import torchvision
import torchvision.transforms as T

from .config import grid_size

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def train_transform(cfg):
    return T.Compose([
        T.RandomResizedCrop(cfg["img_size"], scale=(0.3, 1.0)),
        T.RandomHorizontalFlip(),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])


def eval_transform(cfg):
    return T.Compose([T.Resize(cfg["img_size"]), T.ToTensor(), T.Normalize(MEAN, STD)])


def get_datasets(cfg, data_dir, train_tf, test_tf):
    """Returns (train_set, test_set). Each item is (image_tensor, label)."""
    size = (3, cfg["img_size"], cfg["img_size"])
    if cfg["dataset"] == "fake":
        tr = torchvision.datasets.FakeData(cfg["fake_train_size"], size, 10, transform=train_tf, random_offset=0)
        te = torchvision.datasets.FakeData(cfg["fake_test_size"], size, 10, transform=test_tf, random_offset=10_000)
        return tr, te
    if cfg["dataset"] == "cifar10":
        tr = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
        te = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)
        return tr, te
    raise ValueError(f"unknown dataset {cfg['dataset']!r}")


class MultiBlockMaskCollator:
    """Turns a list of (image, label) into a batch plus I-JEPA masks.

    For every image we sample, on the patch grid:
      * `num_targets` target blocks (what the model must predict), each covering
        `target_scale` of the grid with a random aspect ratio;
      * 1 context block covering `context_scale` of the grid, with every target patch
        removed (what the context encoder is allowed to see).

    The block *size* is sampled once per batch (so every image has the same number of target
    patches); positions are sampled per image. Context sets can differ in length, so we trim
    them all to the shortest one in the batch so they stack into a tensor.

    Returns patch INDICES, not pixel masks:
        imgs    (B, 3, H, W)
        labels  (B,)
        ctx_idx (B, Nc)       indices of visible context patches
        tgt_idx (M, B, Nt)    indices of each of the M target blocks
    """

    def __init__(self, grid, num_targets, target_scale, target_aspect, context_scale, min_keep=4):
        self.grid, self.M = grid, num_targets
        self.t_scale, self.t_aspect, self.c_scale = target_scale, target_aspect, context_scale
        self.min_keep = min_keep

    def _block_size(self, scale, aspect):
        """Pick a block height/width covering `scale` of the grid with a random aspect ratio."""
        s = random.uniform(*scale)
        area = s * self.grid * self.grid
        a = math.exp(random.uniform(math.log(aspect[0]), math.log(aspect[1])))
        h = int(round(math.sqrt(area * a)))
        w = int(round(math.sqrt(area / a)))
        return max(1, min(h, self.grid)), max(1, min(w, self.grid))

    def _place(self, h, w):
        """Boolean mask (grid*grid,) with an h x w block at a random position."""
        top = random.randint(0, self.grid - h)
        left = random.randint(0, self.grid - w)
        m = np.zeros((self.grid, self.grid), dtype=bool)
        m[top:top + h, left:left + w] = True
        return m.reshape(-1)

    def __call__(self, batch):
        imgs, labels = torch.utils.data.default_collate(batch)
        th, tw = self._block_size(self.t_scale, self.t_aspect)   # same target size for the whole batch
        ch, cw = self._block_size(self.c_scale, (1.0, 1.0))      # square-ish context block
        ctx_list, tgt_list = [], []
        for _ in range(len(batch)):
            for _attempt in range(20):
                targets = [self._place(th, tw) for _ in range(self.M)]
                union = np.any(targets, axis=0)
                context = self._place(ch, cw) & ~union           # context never overlaps targets
                if context.sum() >= self.min_keep:
                    break
            else:                                                # very unlucky: use everything not masked
                context = ~union
            ctx_list.append(np.flatnonzero(context))
            tgt_list.append([np.flatnonzero(t) for t in targets])
        n_ctx = min(len(c) for c in ctx_list)
        ctx_idx = torch.tensor(np.stack([c[:n_ctx] for c in ctx_list]), dtype=torch.long)   # (B, Nc)
        tgt_idx = torch.tensor(np.stack([np.stack(t) for t in tgt_list]), dtype=torch.long)  # (B, M, Nt)
        tgt_idx = tgt_idx.transpose(0, 1).contiguous()                                       # (M, B, Nt)
        return imgs, labels, ctx_idx, tgt_idx


def make_train_loader(cfg, train_set, device):
    collator = MultiBlockMaskCollator(grid_size(cfg), cfg["num_targets"], cfg["target_scale"],
                                      cfg["target_aspect"], cfg["context_scale"])
    return torch.utils.data.DataLoader(
        train_set, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
        num_workers=cfg["num_workers"], collate_fn=collator, pin_memory=(device == "cuda"),
        persistent_workers=cfg["num_workers"] > 0)
