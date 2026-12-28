"""Few cells of a new laboratory: in-context learning against models trained on the same cells.

    python scripts/run_few_cells.py --draws 6 --workers 6

The laboratories are the unseen datasets: none of their cells calibrated the prior or
tuned a model. In each draw, k of their cells, cut at ``--cuts`` % SOH, are

* put in the context of the network, which is not retrained;
* the only training cells of ``xgboost_k``, ``random_forest_k`` and ``ridge_k``;
* added to the 151 calibration cells to train ``xgboost_transfer``.

Degradation laws use the target cell's own prefix. Test cells are the same for every k of a
draw and are never among its context cells. ``xgboost_k`` is scored at several settings
because k cells are too few to tune on; the summary keeps the one that is best on the test cells,
which favours XGBoost.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import classical as cl                                   # noqa: E402
from src.config import RESULTS                                              # noqa: E402
from src.data.multi import benchmark_cells, load, ood_sources               # noqa: E402
from src.data.schema import assign_splits, cut_at, to_cells                 # noqa: E402
from src.uq.forecast import Forecaster, make_task, on_eval                  # noqa: E402
from src.uq.scoring import score_samples                                    # noqa: E402

OUT = RESULTS / "uq" / "few_cells"
KS = (0, 1, 2, 4)
XGB_K = [(d, r) for d in (2, 4, 7) for r in (30, 100, 400)]
KEEP = ["crps", "crps60", "ae", "ae60", "hit_0.80", "hit_0.90", "width_0.80"]
_S: dict = {}


def _init() -> None:
    import torch

    from src.pfn.conditional import load_weights
    from src.priors.hierarchical import HierarchicalPrior
    torch.set_num_threads(1)
    cfg = json.loads((ROOT / "configs" / "uq_benchmark.json").read_text())
    cells = [c for c in to_cells(benchmark_cells(load())) if c.source != "target"]
    split = assign_splits(cells, ood_sources())
    cal = [c for c in cells if split[c.cell_id] == "calibration"]
    prior = HierarchicalPrior.load(RESULTS / cfg["prior"])
    prior.assert_disjoint([i for i, s in split.items() if s != "calibration"])
    new = [c for c in cells if split[c.cell_id] == "ood"]
    d = cl.training_set(cal, [])
    _S.update(cfg=cfg, cal=cal, new=new, f=Forecaster(prior, load_weights(RESULTS / cfg["checkpoint"]), cfg["seed"]),
              laws={k: cl.CurveFit(v).fit(d) for k, v in cl.LAWS.items()},
              params=json.loads((RESULTS / "uq" / "baselines" / "models.json").read_text())["xgboost"])


def _score(rows: list, t, samples: np.ndarray, **meta) -> None:
    s = score_samples(samples, t.y_eval)
    rows.append(dict(meta, lab=t.prefix.source, cell_id=t.prefix.cell_id, points=t.n_eval.size,
                     **{m: float(np.mean(s[m])) for m in KEEP}))


def _job(a: tuple) -> list[dict]:
    lab, draw, cuts = a
    f, B, rows = _S["f"], _S["cfg"]["B"], []
    pool = [c for c in _S["new"] if c.source == lab]
    order = np.random.default_rng([_S["cfg"]["seed"], zlib.crc32(lab.encode()), draw]).permutation(len(pool))
    context, tests = [pool[i] for i in order[:max(KS)]], [pool[i] for i in order[max(KS):]]
    tasks = [t for t in (make_task(c, [], _S["cfg"]["origin"]) for c in tests) if t is not None]

    def stream(t, m: str):
        return np.random.default_rng([_S["cfg"]["seed"], draw, zlib.crc32(t.prefix.cell_id.encode()), zlib.crc32(m.encode())])

    def models(name: str, model, names: list[str], **meta) -> None:
        for t in tasks:
            _score(rows, t, model.sample(t, B, stream(t, name), names), method=name, **meta)

    for name, law in _S["laws"].items():
        models(f"law_{name}", law, [], draw=draw, cut=0.0, k=0, trained=True)
    for cut in cuts:
        for k in KS:
            if k == 0 and cut != cuts[0]:
                continue
            meta = dict(draw=draw, cut=cut if k else 0.0, k=k)
            shown = [cut_at(c, cut) for c in context[:k]]
            for t in tasks:
                curves = f.pfn_direct(replace(t, refs=shown), B, stream(t, "pfn"))
                noise = f.posterior(t)[2] * stream(t, "noise").standard_normal((B, t.n_eval.size))
                _score(rows, t, on_eval(curves, t) + noise, method="pfn", trained=True, **meta)
            names = sorted({c.group for c in _S["cal"] + shown})
            x = cl.XGBoostQuantile(0, 1)
            x.rounds = (_S["params"]["rounds"],)         # later rounds would not be used
            x.fit(cl.training_set(_S["cal"] + shown, names), _S["params"])
            models("xgboost_transfer", x, names, trained=True, **meta)
            if not k:
                continue
            try:
                d = cl.training_set(shown, [])
            except ValueError:                      # no cell long enough to give one example
                d = None
            ok = d is not None
            for depth, rounds in XGB_K:
                m = cl.XGBoostQuantile(0, 1)
                m.rounds = (rounds,)
                p = dict(max_depth=depth, min_child_weight=1, rounds=rounds)
                models(f"xgboost_k:{depth}-{rounds}", m.fit(d, p) if ok else _S["laws"]["linear"], [], trained=ok, **meta)
            p = dict(min_samples_leaf=2, max_features=0.33, rounds=None)
            models("random_forest_k", cl.QuantileForest(0, 1).fit(d, p) if ok else _S["laws"]["linear"], [], trained=ok, **meta)
            if ok and np.unique(d.cell).size > 1:
                models("ridge_k", cl.RidgeModel([]).fit(d), [], trained=True, **meta)
    return rows


def summarise(d: pd.DataFrame, reps: int = 4000) -> pd.DataFrame:
    """Cell means over draws, then over cells; intervals resample cells within laboratories."""
    best = {}
    for (cut, k), g in d[d.method.str.startswith("xgboost_k:")].groupby(["cut", "k"]):
        best[cut, k] = g.groupby("method").crps.mean().idxmin()
    keep = [not m.startswith("xgboost_k:") or best[c, k] == m for m, c, k in zip(d.method, d.cut, d.k)]
    d = d[keep].assign(method=lambda x: x.method.str.split(":").str[0])
    c = d.groupby(["cut", "k", "method", "lab", "cell_id"])[KEEP].mean()
    rng, rows = np.random.default_rng(0), []
    for (cut, k, m), g in c.groupby(level=[0, 1, 2]):
        r = dict(cut=cut, k=k, method=m, cells=len(g), setting=best.get((cut, k), "") if m == "xgboost_k" else "", **g.mean())
        for s in ("crps", "crps60"):
            for where, lab in [("all", None), *((x, x) for x in sorted(d.lab.unique()))]:
                # laws ignore the context, so the network is compared with them at every k
                for cc, kk in ([(cut, k)] if not m.startswith("law_") else [i for i in c.index.droplevel([2, 3, 4]).unique()]):
                    e = (c[s].loc[cc, kk, "pfn"] - g[s].droplevel([0, 1, 2])).dropna()
                    e = e if lab is None else e[e.index.get_level_values("lab") == lab]
                    if e.empty:
                        continue
                    parts = [v.to_numpy() for _, v in e.groupby(level="lab")]
                    b = sum(v[rng.integers(len(v), size=(reps, len(v)))].sum(1) for v in parts) / len(e)
                    rows.append(dict(r, pfn_cut=cc, pfn_k=kk, where=where, score=s, pfn_minus=e.mean(),
                                     lo=np.quantile(b, .025), hi=np.quantile(b, .975)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=6)
    ap.add_argument("--cuts", type=float, nargs="+", default=[90.0, 80.0, 70.0])
    ap.add_argument("--labs", nargs="+", default=sorted(ood_sources() - {"target"}))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = OUT / a.tag
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(lab, r, a.cuts) for r in range(a.draws) for lab in a.labs]
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        d = pd.DataFrame([r for x in ex.map(_job, jobs) for r in x])
    d.to_parquet(out / "cells.parquet", index=False)
    s = summarise(d)
    s.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 500)
    u = s.drop_duplicates(["cut", "k", "method"]).set_index(["cut", "k", "method"])
    print(u[["cells", "crps", "crps60", "ae", "hit_0.80", "width_0.80", "setting"]].round(2).to_string())
    print("training impossible (straight line used):\n", (1 - d[d.k > 0].groupby(["lab", "cut", "k"]).trained.min().unstack()).to_string())
