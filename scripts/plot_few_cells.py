"""Main figure of the README: forecast error when 1 to 4 young cells of a new lab are known.

    python scripts/plot_few_cells.py      # reads results/uq/few_cells/summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.make_figures import BLUE, GREEN, MUTED, ORANGE, _save, plt    # noqa: E402
from src.config import RESULTS                                             # noqa: E402

s = pd.read_csv(RESULTS / "uq" / "few_cells" / "summary.csv")
s = s[(s["where"] == "all") & (s.score == "crps")].drop_duplicates(["cut", "k", "method"])
young = s[s.cut == 90].set_index(["method", "k"]).crps

fig, ax = plt.subplots(figsize=(8, 4.4))
for method, label, colour, marker in (("pfn", "PFN, the cells in context", GREEN, "o"),
                                      ("xgboost_k", "XGBoost, trained on the same cells", BLUE, "s"),
                                      ("xgboost_transfer", "XGBoost, same cells + 151 from other labs", MUTED, "^")):
    ax.plot([1, 2, 4], young[method].loc[[1, 2, 4]], color=colour, marker=marker, ms=8, label=label)
law = s[(s.method == "law_sqrt")].crps.iloc[0]
ax.axhline(law, color=ORANGE, ls="--", label="sqrt(n) law, no other cell")
ax.set(xticks=[1, 2, 4], xlabel="Cells known from the new lab (aged to 90 % SOH only)",
       ylabel="Forecast error, CRPS (lower is better)", ylim=(0, 6.5))
ax.legend(loc="lower left", fontsize=9)
_save(fig, "few_cells.png")
