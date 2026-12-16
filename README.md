# jepa-from-zero

Lets train JEPA from zero. See the magic of engineering: converting information to AI.

A two-month, build-in-public project: implement JEPA from scratch in plain PyTorch, train it,
profile it, write custom kernels for it, and publish the results.

## What is JEPA?

A **Joint-Embedding Predictive Architecture** learns from unlabeled images by prediction, but
not pixel prediction. It hides parts of an image, encodes the visible part, and asks a small
predictor network to guess the **embeddings** of the hidden parts. The targets come from a
second encoder that is a slow moving average (EMA) of the first, which keeps the model from
collapsing to a trivial answer. Predicting in embedding space lets the model ignore unpredictable
pixel detail and focus on what things are. This repo starts with **I-JEPA**
([Assran et al., 2023](https://arxiv.org/abs/2301.08243)), the image version.

## Roadmap

| Version | Goal | Where it runs |
|---|---|---|
| **v0.1** | Mini I-JEPA on CIFAR-10 (ViT-Tiny-ish, 32x32), linear probe vs random-init baseline | Colab T4 |
| **v0.2** | Clean repo: package, configs, tests, CI, reproducible runs and logged results | Colab |
| **v0.3** | Profile the training step, then write a first custom Triton kernel for a hot spot | Colab / rented GPU |
| **v0.4** | ViT-Small on STL-10 (96x96) | Rented GPU (Modal / RunPod) |

Later: ImageNet-100, then V-JEPA (video).

## Repo layout

```
jepa/            the code (short, commented files, read them in this order)
  config.py      every hyperparameter, plus "quick" and "smoke" presets
  data.py        CIFAR-10 / fake data and the multi-block mask collator
  model.py       ViT encoder and predictor
  train.py       training loop: checkpoints every epoch, auto-resume, crash log
  probe.py       linear-probe evaluation
  hub.py         publish to / load from the Hugging Face Hub
notebooks/
  01_mini_ijepa_cifar10.ipynb   thin notebook that drives the package on Colab
tests/test_smoke.py             CPU tests with fake data (shapes, resume, crash logging)
scripts/smoke_test.sh           run the tests
```

## Workflow: VS Code + Colab, storage on Google Drive

Training runs on a Colab GPU. Data, checkpoints and logs live in the same account's Google Drive under
`Manhattan GPU project/training JEPA from zero/`, so nothing is lost when Colab disconnects.

**One-time setup**

1. In VS Code, install the **Jupyter** extension and Google's **Colab** extension.
2. That's it. Training and storage use the same Google account, and the notebook creates
   `My Drive/Manhattan GPU project/training JEPA from zero/` the first time it runs.

**Every session**

1. `git pull`, open `notebooks/01_mini_ijepa_cifar10.ipynb`, click **Select Kernel > Colab**,
   sign in with the training account and pick a GPU runtime.
2. Run the **Setup** cell. It mounts Drive and clones or pulls the latest code from GitHub.
3. Run the other cells. Training resumes from `<drive folder>/runs/<run_name>/checkpoints/last.pt`
   if it exists.
4. If it crashes, the traceback is in `<drive folder>/runs/<run_name>/errors.log` and
   `status.json` says `"crashed"`. Fix, push, rerun the Setup cell and the training cell.

If Drive will not mount inside VS Code (the extension has not always supported it), open the same
notebook in the browser at [colab.research.google.com](https://colab.research.google.com)
(File > Open notebook > GitHub) and run it there, or set `STORAGE = "local"` for a quick test.

What a run folder contains:

```
training JEPA from zero/runs/v0.1-cifar10-mini/
  train.log  metrics.csv  status.json  errors.log  config.json
  checkpoints/last.pt  checkpoints/epoch_025.pt ...
  random_init.pt  final.pt  curves.png  probe_results.jsonl
```

## Use the trained model

The trained encoder is published on the Hugging Face Hub. Anyone can install the package and load it:

```bash
pip install "jepa[hub] @ git+https://github.com/humanwhoexplores/jepa-from-zero"
```

```python
import torch
from PIL import Image
from jepa.hub import load_pretrained, preprocess

encoder = load_pretrained("<hf-username>/mini-ijepa-cifar10")
x = preprocess([Image.open("cat.jpg")])        # -> (1, 3, 32, 32)
with torch.no_grad():
    features = encoder(x).mean(1)              # -> (1, 192) image embedding
```

Use the features for a linear classifier, nearest-neighbour search, clustering, and so on.

**To publish a new run:** run section 5 of the notebook. It uploads `model.safetensors`, `config.json`
and a model card (with the probe results) to `huggingface.co/<your-username>/<repo-name>`.

## Run locally / from the command line

```bash
pip install -e ".[dev]"
./scripts/smoke_test.sh                                   # ~10 s on CPU, run before every push
python -m jepa.train --preset smoke --run-dir runs/smoke --probe
python -m jepa.train --run-dir runs/v0.1 --data-dir data --probe --set epochs=100
```

The smoke tests also run on GitHub Actions for every push and pull request.

## Results

CIFAR-10 test accuracy of a linear classifier on frozen, mean-pooled encoder features.

| Run | Epochs | Linear probe (random init) | Linear probe (I-JEPA) |
|---|---|---|---|
| v0.1-cifar10-mini | 100 | 37.6% | **64.5%** |

v0.1 setup: ViT encoder (2.7M params) and predictor (0.5M), 32x32 images with 4x4 patches, about 40 s per epoch on a Colab T4. Pretraining added 26.9 points over the random-init baseline.

## References

- Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA), CVPR 2023
- [facebookresearch/ijepa](https://github.com/facebookresearch/ijepa), the official code
