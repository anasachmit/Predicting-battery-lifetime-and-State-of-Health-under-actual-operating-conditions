"""Classical baselines on exactly the tasks of the UQ benchmark, then the comparison.

    python scripts/run_baselines.py --split conformal --tag dev_baselines   # development
    python scripts/run_baselines.py                                         # test + unseen datasets

Needs ``results/uq/benchmark/points.parquet`` (scripts/run_uq.py) for the comparison.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_uq import summarise                                       # noqa: E402
from src.baselines.classical import fit_all                                # noqa: E402
from src.config import RESULTS                                             # noqa: E402
from src.data.multi import benchmark_cells, load, ood_sources              # noqa: E402
from src.data.schema import assign_splits, to_cells                        # noqa: E402
from src.uq.forecast import OOD_AGE, make_task                             # noqa: E402
from src.uq.scoring import score_samples                                   # noqa: E402

OURS = ("pfn_direct", "mp_copula", "mp_parametric")


def tasks_like_benchmark(cells, split, cal, cfg, wanted, limit) -> list:
    """Same cells as run_uq.py: same seed, same permutation."""
    rng, out = np.random.default_rng(cfg["seed"]), []
    for grp in sorted({c.group for c in cells}):
        sub = [c for c in cells if c.group == grp and split[c.cell_id] in wanted]
        sub = [sub[i] for i in rng.permutation(len(sub))]
        out += [(t, split[t.prefix.cell_id]) for t in
                [t for t in (make_task(c, cal, cfg["origin"]) for c in sub) if t is not None][:limit]]
    return out


def paired(d: pd.DataFrame, rng: np.random.Generator, reps: int = 5000) -> pd.DataFrame:
    """Per-cell score differences (ours - baseline) with cell-bootstrap intervals."""
    d = d[~d.group.str.startswith("target/")]
    old = d.rel_age >= OOD_AGE
    views = {"known datasets": d.split != "ood", "known datasets, unseen ages": (d.split != "ood") & old,
             "unseen datasets": d.split == "ood", "unseen datasets, unseen ages": (d.split == "ood") & old}
    rows = []
    for v, k in views.items():
        for score in ("ae", "crps", "ae60", "crps60"):
            p = d[k].groupby(["cell_id", "method"])[score].mean().unstack()
            for a in OURS:
                for b in p.columns.difference(OURS + ("mp_pfn", "mp_pfn_refit")):
                    x = (p[a] - p[b]).to_numpy()
                    m = x[rng.integers(len(x), size=(reps, len(x)))].mean(1)
                    rows.append(dict(view=v, score=score, ours=a, baseline=b, cells=len(x), diff=x.mean(),
                                     lo=np.quantile(m, 0.025), hi=np.quantile(m, 0.975), wins=(x < 0).mean()))
    return pd.DataFrame(rows)


def main() -> None:
    cfg = json.loads((ROOT / "configs" / "uq_benchmark.json").read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["test", "conformal"], default="test")
    ap.add_argument("--against", default="benchmark", help="tag of the run_uq.py results to compare with")
    ap.add_argument("--limit", type=int, default=cfg["max_cells_per_group"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="baselines")
    a = ap.parse_args()
    cells = to_cells(benchmark_cells(load()))
    split = assign_splits(cells, ood_sources())
    cal = [c for c in cells if split[c.cell_id] == "calibration"]
    t0 = time.time()
    models, names = fit_all(cal, cfg["seed"] % 2**31, a.threads)
    print({k: m.params for k, m in models.items()}, f"fit {time.time() - t0:.0f} s", flush=True)
    wanted = ("conformal",) if a.split == "conformal" else ("test", "ood")
    pts = []
    for t, s in tasks_like_benchmark(cells, split, cal, cfg, wanted, a.limit):
        for m, model in models.items():
            rng = np.random.default_rng([cfg["seed"], zlib.crc32(t.prefix.cell_id.encode()), zlib.crc32(m.encode())])
            sc = score_samples(model.sample(t, cfg["B"], rng, names), t.y_eval)
            for g in range(t.n_eval.size):
                pts.append(dict(method=m, cell_id=t.prefix.cell_id, group=t.prefix.group, split=s, cycle=t.n_eval[g],
                                rel_age=t.n_eval[g] / t.n0, y=t.y_eval[g], **{k: float(v[g]) for k, v in sc.items()}))
    pts = pd.DataFrame(pts)
    ref = pd.read_parquet(RESULTS / "uq" / a.against / "points.parquet")
    same = lambda d: d.sort_values(["cell_id", "cycle"]).drop_duplicates(["cell_id", "cycle"])[["cell_id", "cycle", "y"]].to_numpy()  # noqa: E731
    if not np.array_equal(same(pts), same(ref)):
        raise RuntimeError("the baselines and the benchmark were not evaluated on the same points")
    d = pd.concat([ref, pts], ignore_index=True)
    out = RESULTS / "uq" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    s, p = summarise(d, rng), paired(d, rng)
    pts.to_parquet(out / "points.parquet", index=False)
    s.to_csv(out / "summary.csv", index=False)
    p.to_csv(out / "paired.csv", index=False)
    (out / "models.json").write_text(json.dumps({k: m.params for k, m in models.items()}, indent=1))
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    print(s[["view", "method", "cells", "cov80", "cov90", "width80", "ae", "crps", "crps_se", "ae60", "crps60", "crps60_se"]].round(2).to_string(index=False))
    print(f"{time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
