"""Whole pipeline on synthetic cells: no download, no checkpoint, under a minute.

    python scripts/smoke_test.py

It checks that every stage runs and has the right shape. The network is barely
trained, so the scores themselves mean nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import set_seed                                         # noqa: E402
from src.data.schema import assign_splits, to_cells, to_schema          # noqa: E402
from src.pfn.conditional import ConditionalPFN, finetune                # noqa: E402
from src.priors.hierarchical import HYPER_MU, calibrate, decay          # noqa: E402
from src.uq.forecast import Forecaster, make_task, on_eval              # noqa: E402
from src.uq.scoring import score_samples                                # noqa: E402


def run(steps: int = 5, B: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = set_seed(seed)
    n = np.arange(1.0, 3001, 10)
    frames = []
    for src in ("snl", "oxford"):
        for i in range(16):
            phi = HYPER_MU + rng.normal(0, [0.2, 0.3, 0.2, 0.3, 0.3, 0.2])
            q = np.clip(decay(phi[None], n[None])[0], 1, None) + rng.normal(0, 0.2, n.size)
            frames.append(to_schema(f"{src}_{i}", n, q, 25, 1, "LFP", src))
    cells = to_cells(pd.concat(frames, ignore_index=True))
    split = assign_splits(cells, {"oxford"})
    cal = [c for c in cells if split[c.cell_id] == "calibration"]
    prior, *_ = calibrate(cal, split, em_iters=4)
    net = ConditionalPFN(d_model=32, n_couches=1, n_tetes=2)
    finetune(net, prior, steps, seed, batch=8)
    f = Forecaster(prior, net)

    def tasks(which: str) -> list:
        return [t for t in (make_task(c, cal) for c in cells if split[c.cell_id] == which) if t]
    f.fit_conformal(tasks("conformal"))
    rows = []
    for t in tasks("test")[:1] + tasks("ood")[:1]:
        curves = dict(mp_parametric=f.mp_parametric(t, B, rng, 20).draws["curve"],
                      mp_copula=f.mp_copula(t, B, rng, 20).draws["curve"],
                      mp_pfn=f.mp_pfn(t, B, rng).draws["curve"],
                      pfn_direct=f.pfn_direct(t, B, rng), bootstrap=f.bootstrap(t, B, rng))
        for m, c in curves.items():
            assert c.shape == (B, t.grid.size), m
        samples = {m: on_eval(c, t) for m, c in curves.items()}
        samples["conformal"] = f.conformal(t, B, rng)
        rows += [dict(cell=t.prefix.cell_id, method=m, crps=score_samples(s, t.y_eval)["crps"].mean())
                 for m, s in samples.items()]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(run().round(3).to_string(index=False))
    print("smoke test passed")
