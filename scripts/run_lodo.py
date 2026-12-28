"""Leave one dataset out: every method is refitted without the held-out laboratory.

    python scripts/run_lodo.py --hold hnei --threads 3      # one dataset, about 25 min
    python scripts/run_lodo.py --collect                    # merge, with the unseen datasets

For a held-out dataset the prior is recalibrated, the network is fine-tuned again on that
prior, and the classical baselines are refitted, all without any of its cells. Tuned
hyperparameters are reused from run_baselines.py. The forecast gets no reference cell.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_baselines import tasks_like_benchmark                     # noqa: E402
from scripts.run_uq import _run                                            # noqa: E402
import scripts.run_uq as bench                                             # noqa: E402
from src.baselines.classical import fit_all                                # noqa: E402
from src.config import RESULTS                                             # noqa: E402
from src.data.multi import benchmark_cells, load, ood_sources              # noqa: E402
from src.data.schema import assign_splits, to_cells                        # noqa: E402
from src.uq.scoring import score_samples                                   # noqa: E402

OUT = RESULTS / "uq" / "lodo"
METHODS = ("pfn_direct", "mp_copula", "mp_parametric", "bootstrap")


def refit_and_score(cal: list, held: list, split: dict, steps: int, threads: int, tag: str,
                    params: dict | None) -> pd.DataFrame:
    """Prior, network and baselines from ``cal`` only, scored on the test cells of ``held``."""
    import torch

    from src.pfn.conditional import finetune, load_weights
    from src.priors.hierarchical import calibrate
    from src.uq.forecast import Forecaster
    torch.set_num_threads(threads)
    cfg = json.loads((ROOT / "configs" / "uq_benchmark.json").read_text())
    prior, *_ = calibrate(cal, split)
    prior.assert_disjoint([c.cell_id for c in held if split[c.cell_id] != "calibration"])
    net = load_weights(RESULTS / "checkpoints" / "pfn_pretrained.pt")
    finetune(net, prior, steps, cfg["seed"])
    models, names = fit_all(cal, cfg["seed"] % 2**31, threads, params)
    bench._F = Forecaster(prior, net, cfg["seed"])
    rows = []
    for t, s in tasks_like_benchmark(held, split, cal, cfg, ("test", "ood"), cfg["max_cells_per_group"]):
        rows += _run((t, METHODS, cfg["B"], cfg["M_parametric"], cfg["M_copula"], tag or s))[0]
        for m, model in models.items():
            rng = np.random.default_rng([cfg["seed"], zlib.crc32(t.prefix.cell_id.encode()), zlib.crc32(m.encode())])
            sc = score_samples(model.sample(t, cfg["B"], rng, names), t.y_eval)
            rows += [dict(method=m, cell_id=t.prefix.cell_id, group=t.prefix.group, split=tag or s, cycle=t.n_eval[g],
                          rel_age=t.n_eval[g] / t.n0, y=t.y_eval[g], **{k: float(v[g]) for k, v in sc.items()})
                     for g in range(t.n_eval.size)]
    return pd.DataFrame(rows)


def hold_out(source: str, steps: int, threads: int) -> pd.DataFrame:
    cells = to_cells(benchmark_cells(load()))
    split = assign_splits(cells, ood_sources())
    cal = [c for c in cells if split[c.cell_id] == "calibration" and c.source != source]
    params = json.loads((RESULTS / "uq" / "baselines" / "models.json").read_text())
    return refit_and_score(cal, [c for c in cells if c.source == source], split, steps, threads, "lodo", params)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hold", choices=["hnei", "matr", "mich", "snl", "wheeler"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.hold:
        d = hold_out(a.hold, a.steps, a.threads)
        d.to_parquet(OUT / f"{a.hold}.parquet", index=False)
        print(d.groupby("method")[["ae", "crps", "crps60", "hit_0.80"]].mean().round(2))
    if a.collect:
        lodo = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("*.parquet"))])
        ood = pd.concat([pd.read_parquet(RESULTS / "uq" / t / "points.parquet") for t in ("benchmark", "baselines")])
        ood = ood[(ood.split == "ood") & ~ood.group.str.startswith("target/") & ood.method.isin(lodo.method.unique())]
        d = pd.concat([lodo, ood], ignore_index=True)
        d["dataset"] = d.group.str.split("/").str[0]
        cell = d.groupby(["dataset", "cell_id", "method"])[["ae", "crps", "ae60", "crps60", "hit_0.80", "hit_0.90"]].mean()
        by = cell.groupby(["dataset", "method"]).mean()
        by.round(4).to_csv(OUT / "by_dataset.csv")
        # the dataset is the unit: average over datasets, resample datasets
        rng, rows = np.random.default_rng(0), []
        for s in ("ae", "crps", "ae60", "crps60"):
            w = by[s].unstack()
            for ours in ("pfn_direct", "mp_copula", "mp_parametric"):
                for b in w.columns.difference([ours]):
                    x = (w[ours] - w[b]).to_numpy()
                    m = x[rng.integers(len(x), size=(5000, len(x)))].mean(1)
                    rows.append(dict(score=s, ours=ours, baseline=b, datasets=len(x), diff=x.mean(),
                                     lo=np.quantile(m, 0.025), hi=np.quantile(m, 0.975), wins=int((x < 0).sum())))
        pd.DataFrame(rows).to_csv(OUT / "paired_by_dataset.csv", index=False)
        for s in ("crps", "crps60", "ae", "hit_0.80"):
            print(s)
            w = by[s].unstack()
            w.loc["MEAN"] = w.mean()
            print(w.round(2).to_string())
