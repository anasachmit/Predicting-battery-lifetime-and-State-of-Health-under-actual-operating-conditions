"""Do physical parameters read from the early cycles match those of the whole life?

    python scripts/interpretability.py

For every held-out cell, the decay law is fitted to the complete record (reference). Two
early readings are compared with it: the posterior of the parametric rule given the prefix,
and the decay law fitted to the trajectories drawn from the network (its forecast expressed
in physical parameters). The population prior is the control: a reading that does no better
carries no information about the individual cell.

A parameter is only compared on cells whose complete record identifies it, i.e. where its
reference standard deviation is below half the prior one. This rule uses no early reading.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_baselines import tasks_like_benchmark                       # noqa: E402
from src.config import RESULTS                                               # noqa: E402
from src.data.multi import benchmark_cells, load, ood_sources                # noqa: E402
from src.data.schema import assign_splits, to_cells                          # noqa: E402
from src.pfn.conditional import load_weights                                 # noqa: E402
from src.priors.hierarchical import PARAMS, HierarchicalPrior, fit_map, natural, thin   # noqa: E402
from src.uq.forecast import Forecaster                                       # noqa: E402

B = 100


def main() -> None:
    cfg = json.loads((ROOT / "configs" / "uq_benchmark.json").read_text())
    cells = [c for c in to_cells(benchmark_cells(load())) if c.source != "target"]
    split = assign_splits(cells, ood_sources())
    by_id = {c.cell_id: c for c in cells}
    prior = HierarchicalPrior.load(RESULTS / cfg["prior"])
    f = Forecaster(prior, load_weights(RESULTS / cfg["checkpoint"]))
    cal = [c for c in cells if split[c.cell_id] == "calibration"]
    rng, rows = np.random.default_rng(cfg["seed"]), []
    names = list(natural(prior.mu[None]))
    for t, s in tasks_like_benchmark(cells, split, cal, cfg, ("test", "ood"), cfg["max_cells_per_group"]):
        c = by_id[t.prefix.cell_id]
        mu, cov = prior.for_group(t.group)
        # reference: complete record, wide population-free prior so that it cannot borrow the group mean
        n, y, w = (a[None] for a in thin(c.n, c.y, 40))
        sd = np.array([prior.inflation * prior.sigma])
        ref, Sr, _ = fit_map(n, y, w, prior.mu, prior.between + prior.within, sd)
        wide = np.sqrt(np.diag(prior.between + prior.within))
        known = np.sqrt(np.diag(Sr[0])) < 0.5 * wide
        phi, S, _ = f.posterior(t)
        draws = dict(prior=rng.multivariate_normal(mu, cov, 2000), parametric=rng.multivariate_normal(phi, S, 2000))
        curves = f.mp_copula(t, B, rng, cfg["M_copula"]).draws["curve"]
        k = np.linspace(0, len(t.prefix.n) - 1, 24).round().astype(int)
        nn = np.tile(np.concatenate([t.prefix.n[k], t.grid]), (B, 1))
        yy = np.concatenate([np.tile(t.prefix.y[k], (B, 1)), curves], 1)
        keep = np.concatenate([np.ones((B, k.size)), curves > 60.0], 1)
        draws["network"] = fit_map(nn, yy, keep, prior.mu, prior.between + prior.within, np.tile(sd, B),
                                   iters=20, starts=((0.0, 0.0),))[0]
        truth = natural(ref)
        for m, d in draws.items():
            v = natural(d)
            for j, p in enumerate(names):
                lo, mid, hi = np.quantile(v[p], [0.1, 0.5, 0.9])
                z = np.quantile(d[:, j], 0.5)
                rows.append(dict(cell_id=c.cell_id, group=c.group, split=s, reading=m, parameter=p, identified=bool(known[j]),
                                 reference=float(truth[p][0]), median=mid, lo=lo, hi=hi,
                                 error=abs(z - ref[0, j]) / wide[j]))
    d = pd.DataFrame(rows)
    d["hit"] = (d.reference >= d.lo) & (d.reference <= d.hi)
    out = RESULTS / "uq" / "interpretability"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "parameters.csv", index=False)
    k = d[d.identified].assign(where=np.where(d[d.identified].split == "ood", "unseen", "known"))
    g = k.groupby(["where", "parameter", "reading"])
    s = g.agg(cells=("cell_id", "nunique"), error=("error", "mean"), cov80=("hit", "mean")).reset_index()
    s["spearman"] = [x[["reference", "median"]].corr("spearman").iloc[0, 1] for _, x in g]
    s.to_csv(out / "summary.csv", index=False)
    print(s.pivot_table(index=["where", "parameter"], columns="reading", values=["error", "cov80", "spearman", "cells"]).round(2).to_string())


if __name__ == "__main__":
    assert len(PARAMS) == 6
    main()
