"""Fit the hierarchical decay prior on the original and on the expanded sources.

    python scripts/calibrate_prior.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS                                          # noqa: E402
from src.data.multi import benchmark_cells, load, ood_sources           # noqa: E402
from src.data.registry import DATASETS                                  # noqa: E402
from src.data.schema import assign_splits, to_cells                     # noqa: E402
from src.priors.hierarchical import PARAMS, calibrate, natural          # noqa: E402

OUT = RESULTS / "priors"

if __name__ == "__main__":
    cells = to_cells(benchmark_cells(load()))
    split = assign_splits(cells, ood_sources())
    pool = [c for c in cells if split[c.cell_id] == "calibration"]
    first = [c for c in pool if DATASETS[c.source].original and c.chemistry == "LFP"]
    summary, theta = [], []
    for name, sub in (("original", first), ("expanded", pool)):
        prior, phi, cov, rmse = calibrate(sub, split)
        prior.save(OUT / f"prior_{name}.json")
        for i, c in enumerate(sub):
            theta.append(dict(prior=name, cell_id=c.cell_id, group=c.group, T=c.T, C=c.C, rmse=rmse[i],
                              **{k: float(v[i]) for k, v in natural(phi).items()},
                              **{f"sd_{p}": float(np.sqrt(cov[i, j, j])) for j, p in enumerate(PARAMS)}))
        draw = natural(prior.sample(20000, np.random.default_rng(0)))
        for k, v in draw.items():
            q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
            summary.append(dict(prior=name, n_cells=len(sub), n_groups=len(prior.group_mu), parameter=k,
                                **dict(zip(["q05", "q25", "q50", "q75", "q95"], q.round(3)))))
    pd.DataFrame(theta).to_csv(OUT / "theta_cells.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "prior_summary.csv", index=False)
    print(s.to_string(index=False))
