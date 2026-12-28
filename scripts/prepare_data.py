"""Parse every available dataset into the unified schema and write the splits.

    python scripts/prepare_data.py [--only snl hnei] [--refresh] [--workers 4]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS                                       # noqa: E402
from src.data.multi import available, benchmark_cells, load, ood_sources   # noqa: E402
from src.data.schema import assign_splits, to_cells                  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    keys = a.only or available()
    df = load(keys, a.workers, a.refresh)
    if a.only:
        print(df.groupby("dataset_source").cell_id.nunique().to_string())
        sys.exit()
    cells = to_cells(benchmark_cells(df))
    sp = assign_splits(cells, ood_sources())
    t = pd.DataFrame([dict(cell_id=c.cell_id, dataset_source=c.source, chemistry=c.chemistry,
                           temperature=c.T, C_rate=c.C, n_points=len(c.n), last_cycle=c.n[-1],
                           SOH_last=round(c.y[-1], 1), split=sp[c.cell_id]) for c in cells])
    out = RESULTS / "data"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "cells_and_splits.csv", index=False)
    print(t.pivot_table(index=["dataset_source", "chemistry"], columns="split",
                        values="cell_id", aggfunc="count", fill_value=0).to_string())
