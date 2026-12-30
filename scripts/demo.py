"""Forecast one battery from its early life. Runs on a CPU in seconds, with no download.

    python scripts/demo.py                 # a synthetic cell
    python scripts/demo.py --seed 3        # another one
    python scripts/demo.py --lab calce     # a real cell (first: python scripts/download_data.py)

Writes results/figures/demo.png: what the network saw, its forecast with an 80 % band,
a sqrt(cycle) degradation law fitted to the same data, and the hidden truth.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                            # noqa: E402
import numpy as np                                                         # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines.classical import sqrt_law                               # noqa: E402
from src.config import FIGURES, RESULTS                                    # noqa: E402
from src.data.schema import Cell                                           # noqa: E402
from src.pfn.conditional import load_weights                               # noqa: E402
from src.priors.hierarchical import HierarchicalPrior, decay               # noqa: E402
from src.uq.forecast import Forecaster, make_task                          # noqa: E402


def synthetic_cell(prior: HierarchicalPrior, seed: int) -> Cell:
    """A new cell drawn from the prior, long enough to be worth forecasting."""
    rng = np.random.default_rng(seed)
    n = np.arange(1.0, 6001.0, 10.0)
    for phi in prior.sample(200, rng):
        y = decay(phi[None], n[None])[0] + rng.normal(0, 0.2, n.size)
        alive = int(np.argmax(y < 60)) if (y < 60).any() else n.size
        if 80 <= alive < n.size:
            return Cell("synthetic", "demo", "LFP", 25.0, 1.0, n[:alive], y[:alive])
    raise RuntimeError("no suitable cell, try another seed")


def real_cell(lab: str, seed: int) -> Cell:
    from src.data.multi import load
    from src.data.schema import to_cells
    cells = to_cells(load([lab]))
    return cells[seed % len(cells)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lab", help="use a real cell of this dataset, e.g. calce")
    a = ap.parse_args()

    prior = HierarchicalPrior.load(RESULTS / "priors" / "prior_expanded.json")
    cell = real_cell(a.lab, a.seed) if a.lab else synthetic_cell(prior, a.seed)
    task = make_task(cell, [], origin=95.0)
    if task is None:
        sys.exit("this cell is too short to forecast, try another --seed")

    f = Forecaster(prior, load_weights(RESULTS / "checkpoints" / "pfn_conditional.pt"))
    rng = np.random.default_rng(0)
    curves = f.pfn_direct(task, 400, rng)
    # add measurement noise, so the band is comparable with measurements
    curves = curves + f.posterior(task)[2] * rng.standard_normal(curves.shape)
    keep = task.grid <= cell.n[-1] * 1.02
    x = task.grid[keep]
    lo, mid, hi = np.quantile(curves[:, keep], [0.1, 0.5, 0.9], axis=0)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    seen = cell.n <= task.n0
    ax.plot(cell.n[seen], cell.y[seen], color="#191919", lw=2, label="seen by the models")
    ax.plot(cell.n[~seen], cell.y[~seen], color="#666666", lw=1.2, ls="--", label="hidden truth")
    ax.fill_between(x, lo, hi, color="#008a17", alpha=0.18, lw=0, label="PFN 80 % band")
    ax.plot(x, mid, color="#008a17", lw=2, label="PFN median")
    ax.plot(x, sqrt_law(task.prefix, x), color="#f47230", lw=2, label="sqrt(n) law")
    ax.axvline(task.n0, color="#666666", lw=0.8)
    ax.set(xlabel="Cycle", ylabel="State of health (%)", ylim=(55, 103), title=f"{cell.cell_id} (real cell)" if a.lab else "Synthetic cell drawn from the prior")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "demo.png", dpi=160, bbox_inches="tight")
    print(FIGURES / "demo.png")


if __name__ == "__main__":
    main()
