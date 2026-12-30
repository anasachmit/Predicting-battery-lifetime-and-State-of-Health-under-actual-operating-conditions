"""Paths and global constants. Both folders can be moved with environment variables."""
import os
from pathlib import Path

RANDOM_SEED = 20260101

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("BATTERY_DATA_DIR", ROOT / "data"))
RAW = DATA / "raw"
RESULTS = Path(os.environ.get("BATTERY_RESULTS_DIR", ROOT / "results"))
FIGURES = RESULTS / "figures"
WHEELER_MAT = RAW / "wheeler" / "extractedData.mat"


def set_seed(seed: int = RANDOM_SEED):
    """Seed Python, numpy and torch (if installed); return a numpy generator."""
    import random

    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)
