"""Trade-off figure: accuracy with full lives, accuracy with early data only, calibration.

    python scripts/make_tradeoff.py      # needs run_early_stage.py --collect

The axes were fixed before the early-stage results were known:
x = CRPS on known datasets when training cells are complete,
y = CRPS on known datasets averaged over the three early cuts (90, 80, 70 % SOH),
calibration error = |coverage of the 80 % interval - 80| averaged over the same cuts.
The unseen-dataset panel was added afterwards, with the same definitions.
A method is on the Pareto front if no other is at least as good on both axes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_figures import AQUA, BLUE, GREEN, INK, MUTED, ORANGE, YELLOW, _save, plt   # noqa: E402
from src.config import RESULTS                                                         # noqa: E402

NAMES = {"pfn_direct": "PFN (ours)", "mp_copula": "PFN + copula MP (ours)", "mp_parametric": "Parametric MP (ours)",
         "xgboost": "XGBoost", "xgboost_trend": "XGBoost + trend", "random_forest": "Random forest",
         "ridge": "Ridge", "power_law": "Power law", "linear_trend": "Straight line", "bootstrap": "Decay-law bootstrap"}
LINES = {"pfn_direct": GREEN, "linear_trend": ORANGE, "xgboost": BLUE, "random_forest": AQUA, "ridge": YELLOW}
EARLY = (70.0, 80.0, 90.0)


def front(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Non-dominated points when both coordinates are minimised."""
    return np.array([not np.any((x <= a) & (y <= b) & ((x < a) | (y < b))) for a, b in zip(x, y)])


def table(score: str = "crps") -> pd.DataFrame:
    s = pd.read_csv(RESULTS / "uq" / "early_stage" / "summary.csv")
    s = s[s.view == "all"].assign(cal=lambda d: 100 * (d["hit_0.80"] - 0.8).abs())
    out = {}
    for w, g in s.groupby("where"):
        k = w.split()[0]
        out[f"{k}_full"] = g[g.cut == 60].set_index("method")[score]
        out[f"{k}_early"] = g[g.cut.isin(EARLY)].groupby("method")[score].mean()
        out[f"{k}_cal"] = g[g.cut.isin(EARLY)].groupby("method").cal.mean()
    t = pd.DataFrame(out)
    t["front_accuracy"] = front(t.known_full.to_numpy(), t.known_early.to_numpy())
    t["front_calibration"] = front(t.known_early.to_numpy(), t.known_cal.to_numpy())
    t["front_calibration_unseen"] = front(t.unseen_early.to_numpy(), t.unseen_cal.to_numpy())
    return t


def scatter(ax, x, y, on) -> None:
    ours = {"pfn_direct", "mp_copula", "mp_parametric"}
    below = {"pfn_direct"}                 # label positions, to avoid overlaps
    for m in x.index.drop("bootstrap"):
        ax.plot(x[m], y[m], "o" if m in ours else "s", ms=9, color=GREEN if m in ours else BLUE, mec="white", mew=1.2,
                zorder=3, alpha=1 if on[m] else 0.45)
        if m != "mp_copula":
            ax.annotate("PFN, direct and copula MP (ours)" if m == "pfn_direct" else NAMES[m], (x[m], y[m]),
                        xytext=(-4, 10) if m == "random_forest" else (7, -11 if m in below else 5),
                        textcoords="offset points", fontsize=8, color=INK)
    f = pd.DataFrame(dict(x=x[on], y=y[on])).sort_values("x")
    ax.step(f.x, f.y, where="post", color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)


if __name__ == "__main__":
    s = pd.read_csv(RESULTS / "uq" / "early_stage" / "summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), constrained_layout=True, sharex=True, sharey="row")
    for j, w in enumerate(("known datasets", "unseen datasets")):
        for m, c in LINES.items():
            g = s[(s["where"] == w) & (s.method == m)].sort_values("cut")
            v, u = g[g["view"] == "all"], g[g["view"] == "below"]
            axes[0, j].plot(v.cut, v.crps, color=c, marker="o", ms=6, mec="white", label=NAMES[m])
            u = u[u.cut.isin(EARLY)]
            axes[1, j].plot(u.cut, 100 * u["hit_0.80"], color=c, marker="o", ms=6, mec="white")
        axes[0, j].set(title=f"{w.capitalize()}: error, all future cycles", xticks=[60, 70, 80, 90], ylim=(0, 7.5))
        axes[1, j].axhline(80, color=MUTED, lw=1, ls=(0, (4, 3)))
        axes[1, j].set(xlabel="Training cells aged down to (% SOH)", ylim=(-3, 103),
                       title=f"{w.capitalize()}: coverage below the SOH seen in training")
    axes[0, 0].set_ylabel("CRPS (SOH points)")
    axes[1, 0].set_ylabel("Coverage of 80 % intervals (%)")
    axes[0, 0].legend(fontsize=8.5, loc="lower right")
    _save(fig, "early_stage.png")
    t = table()
    t.round(4).to_csv(RESULTS / "uq" / "early_stage" / "tradeoff.csv")
    table("crps60").round(4).to_csv(RESULTS / "uq" / "early_stage" / "tradeoff_floored.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True, sharey=True)
    for a, w, on in ((ax[0], "known", t.front_calibration), (ax[1], "unseen", t.front_calibration_unseen)):
        scatter(a, t[f"{w}_early"], t[f"{w}_cal"], on)
        a.set(xlabel="CRPS (SOH points)", title=f"{w.capitalize()} datasets, training cells aged to 70–90 % only", ylim=(0, 53))
        a.margins(x=0.12)
    ax[0].set_ylabel("Error of 80 % coverage (points)")
    _save(fig, "tradeoff.png")
    print(t.round(2).to_string())
