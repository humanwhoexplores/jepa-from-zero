"""jepa: I-JEPA built from scratch in plain PyTorch."""
from .config import get_config, grid_size
from .model import ViTEncoder, Predictor, build_models
from .data import MultiBlockMaskCollator, get_datasets
from .train import train
from .probe import linear_probe, run_probes

__version__ = "0.1.0"
