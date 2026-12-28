"""Early-stage scenario: no training cell has been aged below a given SOH.

    python scripts/run_early_stage.py --cut 80 --threads 4     # one level, about 30 min
    python scripts/run_early_stage.py --collect

Every calibration cell is cut when it first falls to ``--cut`` % SOH. The prior is
recalibrated on the cut records, the network fine-tuned on that prior, the reference cells
are cut too, and the classical baselines are tuned and fitted on the same cut records.
All methods then forecast complete held-out lives, down to 60 % SOH.

Two views are reported. ``all`` scores every future cycle. ``below`` keeps the cycles
whose measured SOH is under the cut; it selects on the outcome, so it favours pessimistic
methods and must be read next to ``all``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_lodo import refit_and_score                                # noqa: E402
from src.config import RESULTS                                              # noqa: E402
from src.data.multi import benchmark_cells, load, ood_sources               # noqa: E402
from src.data.schema import assign_splits, cut_at, to_cells                 # noqa: E402

OUT = RESULTS / "uq" / "early_stage"
SCORES = ["ae", "crps", "ae60", "crps60", "hit_0.80", "hit_0.90", "width_0.80"]


def run(cut: float, steps: int, threads: int) -> pd.DataFrame:
    cells = [c for c in to_cells(benchmark_cells(load())) if c.source != "target"]
    split = assign_splits(cells, ood_sources())
    cal = [cut_at(c, cut) for c in cells if split[c.cell_id] == "calibration"]
    cal = [c for c in cal if len(c.n) >= 6]
    held = [c for c in cells if split[c.cell_id] in ("test", "ood")]
    print(f"{len(cal)} training cells, lowest SOH seen: median {np.median([c.y.min() for c in cal]):.1f}", flush=True)
    return refit_and_score(cal, held, split, steps, threads, "", None).assign(cut=cut)


def collect() -> pd.DataFrame:
    full = pd.concat([pd.read_parquet(RESULTS / "uq" / t / "points.parquet") for t in ("benchmark", "baselines")])
    cuts = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("cut_*.parquet"))])
    full = full[~full.group.str.startswith("target/") & full.method.isin(cuts.method.unique())].assign(cut=60.0)
    d = pd.concat([cuts, full], ignore_index=True)
    rng, rows = np.random.default_rng(0), []
    for (cut, where), g in d.groupby(["cut", np.where(d.split == "ood", "unseen datasets", "known datasets")]):
        for view, v in (("all", g), ("below", g[g.y < cut])):
            if v.empty:
                continue
            c = v.groupby(["cell_id", "method"])[SCORES].mean()
            ref = c.xs("pfn_direct", level="method")
            for m, x in c.groupby(level="method"):
                x = x.droplevel("method")
                r = dict(cut=cut, where=where, view=view, method=m, cells=len(x), **x.mean())
                for s in ("crps", "crps60"):
                    e = (ref[s] - x[s]).to_numpy()              # negative: the network is better
                    b = e[rng.integers(len(e), size=(4000, len(e)))].mean(1)
                    r.update({f"pfn_minus_{s}": e.mean(), f"{s}_lo": np.quantile(b, .025), f"{s}_hi": np.quantile(b, .975)})
                rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cut", type=float)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cut:
        run(a.cut, a.steps, a.threads).to_parquet(OUT / f"cut_{a.cut:.0f}.parquet", index=False)
    if a.collect:
        t = collect()
        t.to_csv(OUT / "summary.csv", index=False)
        pd.set_option("display.width", 200)
        for s in ("crps", "crps60", "ae", "hit_0.80"):
            print(s, "\n", t.pivot_table(index="method", columns=["where", "view", "cut"], values=s).round(2).to_string())
