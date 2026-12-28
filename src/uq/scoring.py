"""Scores for predictive samples: coverage, sharpness, CRPS, NLL."""
from __future__ import annotations

import numpy as np

LEVELS = np.round(np.arange(0.05, 1.0, 0.05), 2)
HEADLINE = (0.5, 0.8, 0.9)
FLOOR = 60.0


def crps(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fair (unbiased) CRPS estimator; ``samples`` (B, G), ``y`` (G,)."""
    s = np.sort(samples, axis=0)
    B = len(s)
    i = np.arange(1, B + 1)[:, None]
    gini = 2.0 * ((2 * i - B - 1) * s).sum(0) / (B * (B - 1))
    return np.abs(samples - y).mean(0) - 0.5 * gini


def nll_kde(samples: np.ndarray, y: np.ndarray, floor: float = 0.25) -> np.ndarray:
    """Negative log density of a Gaussian KDE of the samples (Silverman bandwidth).

    A density is needed because the methods output samples. The same estimator and
    the same bandwidth floor (SOH points) are used for every method.
    """
    B = len(samples)
    q75, q25 = np.quantile(samples, [0.75, 0.25], axis=0)
    spread = np.minimum(samples.std(0, ddof=1), (q75 - q25) / 1.349 + 1e-9)
    h = np.maximum(0.9 * spread * B ** -0.2, floor)
    logk = -0.5 * ((samples - y) / h) ** 2 - np.log(h * np.sqrt(2 * np.pi))
    top = logk.max(0)
    return -(top + np.log(np.exp(logk - top).mean(0)))


def score_samples(samples: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per-point scores and interval hits/widths at every level of ``LEVELS``."""
    lo = np.quantile(samples, 0.5 - LEVELS / 2, axis=0)
    hi = np.quantile(samples, 0.5 + LEVELS / 2, axis=0)
    out = dict(crps=crps(samples, y), nll=nll_kde(samples, y),
               ae=np.abs(np.median(samples, 0) - y))
    # Records are cut at 60 % SOH, so every scored value is above it. Models trained on
    # such records learn this implicitly; flooring gives every method the same knowledge.
    top = np.maximum(samples, FLOOR)
    out.update(crps60=crps(top, y), ae60=np.abs(np.median(top, 0) - y))
    for k, lev in enumerate(LEVELS):
        out[f"hit_{lev:.2f}"] = ((y >= lo[k]) & (y <= hi[k])).astype(float)
        out[f"width_{lev:.2f}"] = hi[k] - lo[k]
    return out


def cluster_se(values: np.ndarray, cells: np.ndarray, rng: np.random.Generator,
               reps: int = 500) -> float:
    """Standard error of a mean of cell means, resampling *cells*, not points."""
    m = np.array([values[cells == c].mean() for c in np.unique(cells)])
    if len(m) < 2:
        return float("nan")
    return float(np.std(m[rng.integers(len(m), size=(reps, len(m)))].mean(1), ddof=1))
