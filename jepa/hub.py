"""Share a trained encoder on the Hugging Face Hub, and load it back anywhere.

Publish (from the notebook, where the run folder is):

    from jepa.hub import push_to_hub
    push_to_hub(RUN_DIR, "your-hf-username/mini-ijepa-cifar10")

Use it (on any machine):

    pip install "jepa[hub] @ git+https://github.com/humanwhoexplores/jepa-from-zero"

    from jepa.hub import load_pretrained
    encoder = load_pretrained("your-hf-username/mini-ijepa-cifar10")
    feats = encoder(images).mean(1)      # images: (B, 3, 32, 32), normalised -> (B, 192)

What gets uploaded (a normal Hugging Face model repo):
    model.safetensors   the target encoder's weights (safe format, no pickle)
    config.json         the encoder architecture, plus the training config and probe results
    README.md           a model card
"""
import json
import os
import tempfile

import torch

from .data import MEAN, STD
from .model import ViTEncoder

WEIGHTS, CONFIG, CARD = "model.safetensors", "config.json", "README.md"
ARCH_KEYS = ["img_size", "patch_size", "enc_dim", "enc_depth", "enc_heads"]


def _last_probe(run_dir):
    path = os.path.join(run_dir, "probe_results.jsonl")
    if not os.path.exists(path):
        return None
    lines = [l for l in open(path).read().splitlines() if l.strip()]
    return json.loads(lines[-1]) if lines else None


def _model_card(repo_id, cfg, probe):
    if probe:
        results = (f"| Linear probe, CIFAR-10 test | random init | I-JEPA |\n|---|---|---|\n"
                   f"| accuracy | {probe['random_init'] * 100:.1f}% | **{probe['ijepa'] * 100:.1f}%** |\n")
    else:
        results = "No probe results recorded yet.\n"
    return f"""---
library_name: pytorch
tags: [jepa, i-jepa, self-supervised, vision-transformer, cifar10]
datasets: [cifar10]
license: mit
---

# {repo_id.split('/')[-1]}

A small **I-JEPA** (Image Joint-Embedding Predictive Architecture) vision encoder, trained from
scratch on CIFAR-10 without labels. Code: https://github.com/humanwhoexplores/jepa-from-zero

* ViT encoder: {cfg['enc_dim']} dims, {cfg['enc_depth']} layers, {cfg['enc_heads']} heads, no [CLS] token
* Input: {cfg['img_size']}x{cfg['img_size']} RGB, {cfg['patch_size']}x{cfg['patch_size']} patches, normalised with CIFAR-10 mean/std
* Trained for {cfg['epochs']} epochs; these are the EMA **target encoder** weights

## Results

{results}
## Use it

```python
# pip install "jepa[hub] @ git+https://github.com/humanwhoexplores/jepa-from-zero"
import torch
from jepa.hub import load_pretrained, preprocess

encoder = load_pretrained("{repo_id}")
x = preprocess(pil_images)            # list of PIL images -> (B, 3, {cfg['img_size']}, {cfg['img_size']})
with torch.no_grad():
    patch_feats = encoder(x)          # (B, num_patches, {cfg['enc_dim']})
    image_feats = patch_feats.mean(1) # (B, {cfg['enc_dim']}), e.g. for a linear classifier
```
"""


def export(run_dir, out_dir, repo_id="mini-ijepa"):
    """Write model.safetensors, config.json and README.md for run_dir/final.pt into out_dir."""
    from safetensors.torch import save_file

    ck = torch.load(os.path.join(run_dir, "final.pt"), map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    os.makedirs(out_dir, exist_ok=True)
    state = {k: v.contiguous() for k, v in ck["target_encoder"].items()}
    save_file(state, os.path.join(out_dir, WEIGHTS))
    probe = _last_probe(run_dir)
    config = dict(architecture="ViTEncoder", **{k: cfg[k] for k in ARCH_KEYS},
                  mean=MEAN, std=STD, train_config=cfg, probe=probe)
    with open(os.path.join(out_dir, CONFIG), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(out_dir, CARD), "w") as f:
        f.write(_model_card(repo_id, cfg, probe))
    return out_dir


def push_to_hub(run_dir, repo_id, token=None, private=False):
    """Export the run and upload it to huggingface.co/<repo_id>. Returns the repo URL.

    Needs a Hugging Face token with write access: pass token=..., or run
    `from huggingface_hub import login; login()` first.
    """
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        export(run_dir, tmp, repo_id)
        api.upload_folder(folder_path=tmp, repo_id=repo_id, commit_message="Upload mini I-JEPA encoder")
    url = f"https://huggingface.co/{repo_id}"
    print("published:", url)
    return url


def load_pretrained(repo_id_or_dir, device="cpu"):
    """Load a published encoder from the Hub (or from a local folder made by `export`)."""
    from safetensors.torch import load_file

    if os.path.isdir(repo_id_or_dir):
        cfg_path = os.path.join(repo_id_or_dir, CONFIG)
        w_path = os.path.join(repo_id_or_dir, WEIGHTS)
    else:
        from huggingface_hub import hf_hub_download
        cfg_path = hf_hub_download(repo_id_or_dir, CONFIG)
        w_path = hf_hub_download(repo_id_or_dir, WEIGHTS)
    cfg = json.load(open(cfg_path))
    encoder = ViTEncoder(cfg["img_size"], cfg["patch_size"], cfg["enc_dim"], cfg["enc_depth"], cfg["enc_heads"])
    encoder.load_state_dict(load_file(w_path))
    return encoder.to(device).eval()


def preprocess(pil_images, img_size=32):
    """List of PIL images -> normalised tensor (B, 3, img_size, img_size)."""
    import torchvision.transforms as T
    tf = T.Compose([T.Resize(img_size), T.CenterCrop(img_size), T.ToTensor(), T.Normalize(MEAN, STD)])
    return torch.stack([tf(im.convert("RGB")) for im in pil_images])
