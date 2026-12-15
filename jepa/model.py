"""The model: a small Vision Transformer (ViT) encoder and the I-JEPA predictor.

Shapes, with the default config (32x32 images, 4x4 patches):
    B  = batch size
    N  = 64 patches (8 x 8 grid)
    Nc = number of visible context patches
    Nt = number of patches in one target block
    D  = encoder width (enc_dim)
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import grid_size


def sincos_pos_embed_2d(dim, grid):
    """Fixed 2D sin-cos position embeddings, shape (grid*grid, dim)."""
    assert dim % 4 == 0
    ys, xs = torch.meshgrid(torch.arange(grid, dtype=torch.float32),
                            torch.arange(grid, dtype=torch.float32), indexing="ij")
    omega = 1.0 / (10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4)))
    out = []
    for coord in (ys.reshape(-1), xs.reshape(-1)):
        angles = coord[:, None] * omega[None, :]
        out += [torch.sin(angles), torch.cos(angles)]
    return torch.cat(out, dim=1)


def gather_tokens(x, idx):
    """Pick tokens at given patch indices. x: (B, N, D), idx: (B, K) -> (B, K, D)."""
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)          # (B, heads, N, head_dim)
        return self.proj(x.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    """Standard pre-norm Transformer block."""

    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim), Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


class ViTEncoder(nn.Module):
    """Plain ViT with no [CLS] token (I-JEPA predicts patch embeddings).

    If `keep_idx` is given, all other patches are dropped BEFORE the transformer, so the
    context encoder truly never sees the hidden regions (and it is cheaper: fewer tokens).
    """

    def __init__(self, img_size, patch_size, dim, depth, heads):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        grid = img_size // patch_size
        self.register_buffer("pos", sincos_pos_embed_2d(dim, grid).unsqueeze(0), persistent=False)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.apply(init_weights)

    def forward(self, x, keep_idx=None):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)      # (B, N, D)
        x = x + self.pos
        if keep_idx is not None:
            x = gather_tokens(x, keep_idx)                       # (B, Nc, D): only visible patches
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class Predictor(nn.Module):
    """Predicts target-patch embeddings from context embeddings + target positions.

    Input: context embeddings (projected down to pred_dim) plus one learnable [MASK] token per
    target patch, each carrying the position embedding of the patch it should predict.
    """

    def __init__(self, grid, enc_dim, pred_dim, depth, heads):
        super().__init__()
        self.embed = nn.Linear(enc_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.register_buffer("pos", sincos_pos_embed_2d(pred_dim, grid).unsqueeze(0), persistent=False)
        self.blocks = nn.ModuleList([Block(pred_dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(pred_dim)
        self.out = nn.Linear(pred_dim, enc_dim)
        self.apply(init_weights)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, ctx, ctx_idx, tgt_idx):
        """ctx: (B, Nc, enc_dim), ctx_idx: (B, Nc), tgt_idx: (B, Nt) -> (B, Nt, enc_dim)"""
        B, Nc, _ = ctx.shape
        pos = self.pos.expand(B, -1, -1)
        x = self.embed(ctx) + gather_tokens(pos, ctx_idx)
        m = self.mask_token.expand(B, tgt_idx.size(1), -1) + gather_tokens(pos, tgt_idx)
        x = torch.cat([x, m], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.out(self.norm(x[:, Nc:]))                   # predictions at the target slots only


def build_models(cfg, device):
    """Returns (context_encoder, target_encoder, predictor)."""
    context_encoder = ViTEncoder(cfg["img_size"], cfg["patch_size"], cfg["enc_dim"],
                                 cfg["enc_depth"], cfg["enc_heads"]).to(device)
    predictor = Predictor(grid_size(cfg), cfg["enc_dim"], cfg["pred_dim"],
                          cfg["pred_depth"], cfg["pred_heads"]).to(device)
    # The target encoder starts as an exact copy and is NEVER updated by gradients, only by EMA.
    target_encoder = copy.deepcopy(context_encoder)
    for p in target_encoder.parameters():
        p.requires_grad = False
    return context_encoder, target_encoder, predictor


def count_params(module):
    return sum(p.numel() for p in module.parameters()) / 1e6
