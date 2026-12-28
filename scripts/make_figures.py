"""Figures of the README, written to results/figures/.

    python scripts/make_figures.py prior         # prior shift (needs calibrate_prior.py)
    python scripts/make_figures.py reliability   # needs run_uq.py
    python scripts/make_figures.py fan           # example forecasts
    python scripts/make_figures.py convergence   # diagnostics in M and B
    python scripts/make_figures.py drift         # martingale check of the roll-out (CSV)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402
import pandas as pd                  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FIGURES, RESULTS                                                # noqa: E402
from src.priors.hierarchical import PARAMS, HierarchicalPrior, decay, natural          # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
STYLE = {                       # colour follows the method in every figure
    "mp_pfn": (BLUE, "MP, PFN roll-out"), "mp_parametric": (ORANGE, "MP, parametric"),
    "mp_copula": (AQUA, "MP, copula"), "conformal": (YELLOW, "Split conformal"),
    "bootstrap": (MAGENTA, "Residual bootstrap"), "pfn_direct": (GREEN, "PFN direct quantiles")}
CFG = json.loads((ROOT / "configs" / "uq_benchmark.json").read_text())

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 10.5, "axes.titlelocation": "left", "lines.linewidth": 2,
    "legend.frameon": False})


def _save(fig, name: str) -> None:
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(FIGURES / name)


def prior() -> None:
    """Marginals of the two priors, then their prior-predictive SOH bands."""
    pri = {k: HierarchicalPrior.load(RESULTS / "priors" / f"prior_{k}.json") for k in ("original", "expanded")}
    col = {"original": ORANGE, "expanded": BLUE}
    draws = {k: p.sample(40000, np.random.default_rng(0)) for k, p in pri.items()}
    label = {"s0": "Initial SOH $s_0$ (%)", "L": "Loss at cycle 1000, $L$ (points)", "p": "Fade exponent $p$",
             "SOH_k": "Knee onset SOH$_k$ (%)", "kappa": r"Relative knee slope $\kappa$",
             "r": r"Knee time constant $\tau / n_k$"}
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), constrained_layout=True)
    for ax, (k, lab) in zip(axes.ravel(), label.items()):
        log = k in ("L", "kappa", "r")
        v = {s: natural(d)[k] for s, d in draws.items()}
        a = np.concatenate(list(v.values()))
        lo, hi = np.quantile(a, [0.005, 0.985 if k == "r" else 0.995])
        bins = np.geomspace(lo, hi, 60) if log else np.linspace(lo, hi, 60)
        for s, x in v.items():
            h, _ = np.histogram(x, bins)
            h = h / h.sum()
            mid = np.sqrt(bins[1:] * bins[:-1]) if log else 0.5 * (bins[1:] + bins[:-1])
            ax.fill_between(mid, h, color=col[s], alpha=0.12, lw=0)
            n_groups = len(pri[s].group_mu)
            ax.plot(mid, h, color=col[s],
                    label=f"{s}: {len(pri[s].provenance)} cells, {n_groups} populations")
            ax.plot(np.median(x), 0, "^", color=col[s], ms=9, mec="white", mew=1.5, clip_on=False, zorder=5)
        if log:
            ax.set_xscale("log")
        ax.set(xlabel=lab, yticks=[])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", visible=False)
    axes[0, 0].legend(loc="upper left", fontsize=8.5, bbox_to_anchor=(0, 1.22))
    fig.suptitle("Population prior before and after expanding the calibration set (triangles: medians)",
                 x=0.01, ha="left", y=1.07)
    _save(fig, "prior_shift.png")

    n = np.geomspace(1, 6000, 140)
    from src.data.multi import benchmark_cells, load, ood_sources
    from src.data.schema import assign_splits, to_cells
    cells = to_cells(benchmark_cells(load()))
    split = assign_splits(cells, ood_sources())
    ood = [c for c in cells if split[c.cell_id] == "ood" and c.source != "target"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True, constrained_layout=True)
    for ax, s in zip(axes, pri):
        y = decay(draws[s][:4000], np.tile(n, (4000, 1)))
        q = np.quantile(y, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
        ax.fill_between(n, q[0], q[4], color=col[s], alpha=0.15, lw=0, label="90 % band")
        ax.fill_between(n, q[1], q[3], color=col[s], alpha=0.3, lw=0, label="50 % band")
        ax.plot(n, q[2], color=col[s], label="median")
        inside = []
        for i, c in enumerate(ood):
            ax.plot(c.n, c.y, color=INK, lw=0.6, alpha=0.55, label="cells of unseen datasets" if i == 0 else None)
            inside.append(np.mean((c.y >= np.interp(c.n, n, q[0])) & (c.y <= np.interp(c.n, n, q[4]))))
        ax.set(xlim=(0, 6000), ylim=(58, 104), xlabel="Cycle",
               title=f"{s.capitalize()} prior: 90 % band contains {100 * np.mean(inside):.0f} % of unseen-dataset points")
        ax.legend(loc="upper right", fontsize=8.5)
    axes[0].set_ylabel("SOH (% of initial capacity)")
    _save(fig, "prior_predictive.png")


def reliability(tag: str) -> None:
    from src.uq.forecast import OOD_AGE
    from src.uq.scoring import LEVELS
    d = pd.read_parquet(RESULTS / "uq" / tag / "points.parquet")
    views = [("In-distribution test cells, all future cycles", d.split != "ood"),
             ("Unseen datasets, unseen ages (cycle > 2x observed age)", (d.split == "ood") & ~d.group.str.startswith("target/") & (d.rel_age >= OOD_AGE))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True, constrained_layout=True)
    for ax, (title, k) in zip(axes, views):
        ax.plot([0, 100], [0, 100], color=MUTED, lw=1, ls=(0, (4, 3)))
        if ax is axes[1]:
            ax.text(30, 33, "ideal", color=MUTED, rotation=42, fontsize=8.5)
        for m, (c, lab) in STYLE.items():
            g = d[k & (d.method == m)]
            if len(g):
                cov = [100 * g.groupby("cell_id")[f"hit_{p:.2f}"].mean().mean() for p in LEVELS]
                ax.plot(100 * LEVELS, cov, color=c, label=lab, marker="o", ms=4, mec="white", mew=0.6)
        ax.set(title=f"{title} ({d[k].cell_id.nunique()} cells)", xlabel="Nominal coverage (%)", xlim=(0, 100),
               ylim=(0, 100))
        ax.set_aspect("equal")
    axes[0].set_ylabel("Empirical coverage (%)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    _save(fig, "uq_reliability.png")


def _setup():
    from src.data.multi import benchmark_cells, load, ood_sources
    from src.data.schema import assign_splits, to_cells
    from src.pfn.conditional import load_weights
    from src.uq.forecast import Forecaster, make_task
    cells = [c for c in to_cells(benchmark_cells(load())) if c.source != "target"]
    split = assign_splits(cells, ood_sources())
    cal = [c for c in cells if split[c.cell_id] == "calibration"]
    f = Forecaster(HierarchicalPrior.load(RESULTS / CFG["prior"]), load_weights(RESULTS / CFG["checkpoint"]))
    rng = np.random.default_rng(CFG["seed"])
    picked = {}
    for g in sorted({c.group for c in cells}):       # first eligible cell of a seeded permutation: no cherry-picking
        sub = [c for c in cells if c.group == g and split[c.cell_id] in ("test", "ood")]
        for i in rng.permutation(len(sub)):
            t = make_task(sub[i], cal, CFG["origin"])
            if t is not None:
                picked[g] = (sub[i], t, split[sub[i].cell_id])
                break
    return f, picked


def fan() -> None:
    """Fan plots of the copula martingale posterior (top) and of the parametric one."""
    from src.uq.martingale_posterior import eol_cycles
    f, picked = _setup()
    names = [g for g in ("wheeler/LFP", "matr/LFP", "snl/NMC", "oxford/LCO_NCO", "calce/LCO") if g in picked]
    fig, axes = plt.subplots(2, len(names), figsize=(3.1 * len(names), 6.2), sharey=True, constrained_layout=True)
    for j, g in enumerate(names):
        cell, t, sp = picked[g]
        runs = dict(mp_copula=f.mp_copula(t, CFG["B"], np.random.default_rng(1)).draws["curve"],
                    mp_parametric=f.mp_parametric(t, CFG["B"], np.random.default_rng(1)).draws["curve"])
        y0 = float(np.median(t.prefix.y[-5:]))
        for ax, (m, cur) in zip(axes[:, j], runs.items()):
            c = STYLE[m][0]
            for lev, al in ((90, 0.14), (50, 0.28)):
                lo, hi = np.percentile(cur, [50 - lev / 2, 50 + lev / 2], axis=0)
                ax.fill_between(t.grid, lo, hi, color=c, alpha=al, lw=0, label=f"{lev} % interval")
            ax.plot(t.grid, np.median(cur, 0), color=c, label="median")
            ax.plot(cell.n[cell.n > t.n0], cell.y[cell.n > t.n0], color=INK, lw=1.1, label="measured, hidden")
            ax.plot(t.prefix.n, t.prefix.y, color=MUTED, lw=2.4, label="measured, observed")
            ax.axvline(t.n0, color=MUTED, lw=0.8, ls=(0, (3, 3)))
            ax.axhline(80, color=MUTED, lw=0.8, ls=(0, (1, 2)))
            e = eol_cycles(cur, t.grid, t.n0, y0)
            lo, hi = np.quantile(np.minimum(e, 1e9), [0.1, 0.9])
            txt = f"{lo:.0f}–{hi:.0f}" if hi < 1e9 else f"> {lo:.0f}"
            ax.text(0.03, 0.04, f"80 % EOL interval: {txt}\nobserved: "
                    + (f"{t.eol:.0f}" if np.isfinite(t.eol) else "not reached"), transform=ax.transAxes, fontsize=8)
            ax.set(ylim=(56, 103), xlim=(0, min(t.grid[-1], 1.35 * cell.n[-1])))
        axes[0, j].set_title(f"{g}\n{'unseen dataset' if sp == 'ood' else 'held-out cell'}")
        axes[1, j].set_xlabel("Cycle")
    axes[0, 0].set_ylabel("MP, copula on PFN\nSOH (%)")
    axes[1, 0].set_ylabel("MP, parametric\nSOH (%)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper left", ncol=5, fontsize=8.5)
    _save(fig, "uq_fan_plots.png")


def convergence() -> None:
    """Stability of the martingale posterior in M and in B."""
    from src.uq.martingale_posterior import eol_cycles, mcse, stability_in_B
    f, picked = _setup()
    cell, t, _ = picked["wheeler/LFP"]
    y0 = float(np.median(t.prefix.y[-5:]))
    rng = np.random.default_rng(0)
    Ms = (1, 3, 10, 30, 100, 300, 1000)
    B = 400
    par = f.mp_parametric(t, B, rng, M=1000, checkpoints=Ms)
    cop = f.mp_copula(t, B, rng, M=1000, checkpoints=Ms)
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9), constrained_layout=True)
    rows = []
    for name, mp, col, key in (("parametric", par, ORANGE, "curve"), ("copula on PFN", cop, AQUA, "curve")):
        ms = [m for m in mp.path if m > 0]
        Q = []
        for m in ms:
            e = np.minimum(eol_cycles(mp.path[m][key], t.grid, t.n0, y0), t.grid[-1])
            Q.append(np.quantile(e, [0.1, 0.5, 0.9]))
            for q in (0.1, 0.5, 0.9):
                rows.append(dict(rule=name, axis="M", size=m, level=q, estimate=np.quantile(e, q),
                                 mcse=mcse(e, lambda a, q=q: np.quantile(a, q), rng)))
        Q = np.array(Q)
        ax[0].fill_between(ms, Q[:, 0], Q[:, 2], color=col, alpha=0.18, lw=0)
        ax[0].plot(ms, Q[:, 1], color=col, marker="o", ms=5, label=name)
    ax[0].axhline(t.eol, color=INK, lw=1, ls=(0, (4, 3)), label="observed")
    ax[0].set(xscale="log", xlabel="Resampling horizon $M$", ylabel="End-of-life cycle (80 % SOH)",
              title="Median and 80 % interval against $M$")
    ax[0].legend(fontsize=8.5)

    v0 = par.path[0]["remaining_var"][0]
    ax[1].plot(Ms, [par.path[m]["remaining_var"].mean() / v0 for m in Ms], color=ORANGE, marker="o", ms=5)
    ax[1].set(xscale="log", ylim=(0, 1.02), xlabel="Resampling horizon $M$", ylabel="Unresolved share of variance",
              title=r"Parametric rule: tr $S_{n+M}$ / tr $S_n$")

    for name, mp, col, key in (("parametric", par, ORANGE, "curve"), ("copula on PFN", cop, AQUA, "curve")):
        e = np.minimum(eol_cycles(mp.draws[key], t.grid, t.n0, y0), t.grid[-1])
        st = [r for r in stability_in_B(e, (25, 50, 100, 200, 400), rng) if r["level"] == 0.9]
        ax[2].plot([r["B"] for r in st], [r["mcse"] for r in st], color=col, marker="o", ms=5, label=name)
        rows += [dict(rule=name, axis="B", size=r["B"], level=r["level"], estimate=r["estimate"], mcse=r["mcse"])
                 for r in stability_in_B(e, (25, 50, 100, 200, 400), rng)]
    ax[2].set(xscale="log", yscale="log", xlabel="Trajectories $B$", ylabel="MCSE (cycles)",
              title="Monte Carlo error of the 90 % EOL quantile", xticks=[25, 50, 100, 200, 400])
    ax[2].set_xticklabels(["25", "50", "100", "200", "400"])
    ax[2].minorticks_off()
    ax[2].set_yticks([20, 50, 100, 150], ["20", "50", "100", "150"])
    ax[2].legend(fontsize=8.5)
    _save(fig, "uq_convergence.png")

    out = RESULTS / "uq"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "convergence.csv", index=False)


def drift_table() -> None:
    """Martingale check of the PFN roll-out, one cell per population (about 4 minutes)."""
    f, picked = _setup()
    # Parametric: E[phi_M] = phi_n. PFN: the mean of the roll-out at a
    # future cycle must equal the mean of the direct prediction at that cycle.
    from src.uq.martingale_posterior import drift
    z = np.random.default_rng(9)
    drift_rows = []
    par = f.mp_parametric(picked["wheeler/LFP"][1], 400, z, checkpoints=(300,))
    z_par = drift(par.path[0]["phi"][0], par.draws["phi"])
    for g, (_, t2, _) in picked.items():
        roll = f.mp_pfn(t2, 100, z, refit=False).draws["curve"]
        direct = f.pfn_direct(t2, 4000, z)
        drift_rows.append(dict(group=g, max_abs_shift=float(np.abs(roll.mean(0) - direct.mean(0)).max()),
                               mean_shift=float((roll.mean(0) - direct.mean(0)).mean()),
                               sd_ratio_at_horizon_half=float(roll[:, 11].std() / direct[:, 11].std())))
    out = RESULTS / "uq"
    out.mkdir(parents=True, exist_ok=True)
    dr = pd.DataFrame(drift_rows)
    dr.to_csv(out / "pfn_martingale_drift.csv", index=False)
    print("parametric drift z-scores:", dict(zip(PARAMS, z_par.round(2))))
    print(dr.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="*", default=["prior", "reliability", "fan", "convergence"])
    ap.add_argument("--tag", default="benchmark")
    a = ap.parse_args()
    for w in a.which:
        if w == "reliability":
            reliability(a.tag)
        else:
            {"prior": prior, "fan": fan, "convergence": convergence, "drift": drift_table}[w]()
