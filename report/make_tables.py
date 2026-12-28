"""Write the LaTeX tables of the report from the result files.

    python report/make_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", Path(__file__).resolve().parent / "tables"
NAMES = {"mp_copula": "MP, copula on PFN", "mp_parametric": "MP, parametric", "mp_pfn": "MP, PFN roll-out",
         "mp_pfn_refit": "MP, PFN roll-out + refit", "pfn_direct": "PFN direct quantiles",
         "conformal": "Split conformal", "bootstrap": "Residual bootstrap"}
SHORT = {"mp_copula": "Copula", "mp_parametric": "Parametric", "pfn_direct": "PFN direct", "conformal": "Conformal",
         "bootstrap": "Bootstrap"}
VIEWS = {"in_all": "in-distribution / all future", "in_old": "in-distribution / unseen ages",
         "ood_all": "unseen datasets / all future", "ood_old": "unseen datasets / unseen ages",
         "private": "private target cells / all future (not leak-free)"}
GROUPS = {"hnei/NMC_LCO": "HNEI, NMC+LCO", "matr/LFP": "MATR, LFP", "mich/NMC": "MICH, NMC", "snl/LFP": "SNL, LFP",
          "snl/NCA": "SNL, NCA", "snl/NMC": "SNL, NMC", "wheeler/LFP": "Wheeler, LFP", "calce/LCO": "CALCE, LCO",
          "mich_exp/NMC": "MICH\\_EXP, NMC", "oxford/LCO_NCO": "Oxford, LCO/NCO", "target/LFP": "Private, LFP"}


def write(name: str, align: str, head: str, rows: list[str]) -> None:
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    (OUT / f"{name}.tex").write_text(
        f"\\begin{{tabular}}{{{align}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n",
        encoding="utf-8")


def pm(m: float, s: float, scale: float = 1, d: int = 0) -> str:
    return f"${m * scale:.{d}f} \\pm {s * scale:.{d}f}$"


def nll(m: float, s: float) -> str:
    return pm(m, s, 1, 0 if m >= 10 else 1)


def scores(s: pd.DataFrame) -> None:
    for key, view in VIEWS.items():
        d = s[s["view"] == view].set_index("method")
        rows = [" & ".join([lab, *(pm(d.loc[m, f"cov{p}"], d.loc[m, f"cov{p}_se"], 100) for p in (50, 80, 90)),
                            f"{d.loc[m, 'width80']:.1f}", pm(d.loc[m, "crps"], d.loc[m, "crps_se"], 1, 2),
                            nll(d.loc[m, "nll"], d.loc[m, "nll_se"])]) for m, lab in NAMES.items()]
        write(f"scores_{key}", "lrrrrrr", r"Method & 50\,\% & 80\,\% & 90\,\% & Width & CRPS & NLL", rows)


def paired(p: pd.DataFrame, rng: np.random.Generator) -> None:
    pairs = [("mp_copula", "pfn_direct"), ("mp_copula", "mp_parametric"), ("mp_copula", "conformal"),
             ("mp_copula", "bootstrap"), ("mp_parametric", "conformal"), ("mp_parametric", "bootstrap")]
    w = p[p.group != "target/LFP"].groupby(["split", "cell_id", "method"]).crps.mean().unstack()
    rows = []
    for a, b in pairs:
        cell = []
        for s in ("test", "ood"):
            x = (w.loc[s][a] - w.loc[s][b]).to_numpy()
            lo, hi = np.quantile(x[rng.integers(len(x), size=(10000, len(x)))].mean(1), [0.025, 0.975])
            cell.append(f"${x.mean():+.2f}$ & $[{lo:.2f},\\ {hi:.2f}]$")
        rows.append(f"{SHORT[a]} $-$ {SHORT[b]} & " + " & ".join(cell))
    write("paired", "lrrrr", r"Difference in CRPS & \multicolumn{2}{c}{Held-out cells} & \multicolumn{2}{c}{Unseen datasets}", rows)


BASE = {"pfn_direct": "PFN (ours)", "mp_copula": "PFN + copula MP (ours)", "mp_parametric": "Parametric MP (ours)",
        "random_forest": "Random forest", "xgboost": "XGBoost", "xgboost_trend": "XGBoost + trend", "ridge": "Ridge",
        "linear_trend": "Straight line", "power_law": "Power law"}


def baselines() -> None:
    s = pd.read_csv(RES / "uq/baselines/summary.csv").set_index(["view", "method"])
    rows = []
    for m, lab in BASE.items():
        c = []
        for v in ("in_all", "ood_all"):
            r = s.loc[(VIEWS[v], m)]
            c += [f"{100 * r.cov80:.0f}", f"{r.width80:.1f}", pm(r.crps, r.crps_se, 1, 2)]
        rows.append(" & ".join([lab, *c]))
    write("baselines", "lrrrrrr", r" & \multicolumn{3}{c}{Known datasets (51 cells)} & \multicolumn{3}{c}{Unseen datasets (32 cells)} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7} Method & 80\,\% & Width & CRPS & 80\,\% & Width & CRPS", rows)

    e = pd.read_csv(RES / "uq/early_stage/summary.csv").set_index(["view", "where", "cut", "method"])
    wh = ("known datasets", "unseen datasets")
    head = r" & \multicolumn{%d}{c}{Known datasets} & \multicolumn{%d}{c}{Unseen datasets} \\ \cmidrule(lr){2-%d}\cmidrule(lr){%d-%d} Trained down to & "
    write("early", "l" + "r" * 8, head % (4, 4, 5, 6, 9) + " & ".join([r"60\,\% & 70\,\% & 80\,\% & 90\,\%"] * 2),
          [" & ".join([lab, *(f"{e.loc[('all', w, k, m)].crps:.2f}" for w in wh for k in (60, 70, 80, 90))])
           for m, lab in BASE.items()])
    rows = [" & ".join([lab, *(f"{100 * e.loc[('below', w, k, m)]['hit_0.80']:.0f}" for w in wh for k in (70, 80, 90)),
                        *(f"{e.loc[('below', w, 80, m)].crps:.1f}" for w in wh)]) for m, lab in BASE.items()]
    n = [int(e.loc[("below", w, k, "xgboost")].cells) for w in wh for k in (70, 80, 90)]
    rows += [r"\midrule", "Cells & " + " & ".join(map(str, n)) + " & & "]
    write("beyond", "l" + "r" * 8, r" & \multicolumn{3}{c}{80\,\% coverage, known} & \multicolumn{3}{c}{80\,\% coverage, unseen} & \multicolumn{2}{c}{CRPS, cut 80\,\%} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9} Trained down to & 70\,\% & 80\,\% & 90\,\% & 70\,\% & 80\,\% & 90\,\% & known & unseen", rows)

    rows = []
    for tag, lab in (("ablation_original_s1", "Original prior, seed 1"), ("ablation_original_s2", "Original prior, seed 2"),
                     ("benchmark", "Expanded prior, seed 1"), ("ablation_expanded_s2", "Expanded prior, seed 2")):
        a = pd.read_csv(RES / f"uq/{tag}/summary.csv").set_index(["view", "method"])
        c = []
        for v in ("in_all", "ood_all"):
            r = a.loc[(VIEWS[v], "pfn_direct")]
            c += [f"{100 * r.cov80:.0f}", f"{r.width80:.1f}", pm(r.crps, r.crps_se, 1, 2)]
        rows.append(" & ".join([lab, *c]))
    write("ablation", "lrrrrrr", r" & \multicolumn{3}{c}{Known datasets} & \multicolumn{3}{c}{Unseen datasets} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7} Fine-tuned on & 80\,\% & Width & CRPS & 80\,\% & Width & CRPS", rows)

    q = pd.read_csv(RES / "uq/interpretability/summary.csv").set_index(["where", "parameter", "reading"])
    rows = []
    for k, lab in (("L", "Loss at cycle 1000 $L$"), ("p", "Fade exponent $p$"), ("SOH_k", r"Knee onset $\mathrm{SOH}_k$"),
                   ("kappa", r"Knee slope $\kappa$"), ("r", "Knee time constant $r$")):
        c = []
        for w in ("known", "unseen"):
            c += [str(int(q.loc[(w, k, "prior")].cells))] + [f"{q.loc[(w, k, m)].error:.2f}" for m in ("prior", "parametric", "network")]
        rows.append(" & ".join([lab, *c]))
    write("interpret", "lrrrrrrrr", r" & \multicolumn{4}{c}{Known datasets} & \multicolumn{4}{c}{Unseen datasets} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9} Parameter & Cells & Prior & Param. & PFN & Cells & Prior & Param. & PFN", rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    baselines()
    p = pd.read_parquet(RES / "uq/benchmark/points.parquet")
    scores(pd.read_csv(RES / "uq/benchmark/summary.csv"))
    paired(p, np.random.default_rng(0))

    e = pd.read_csv(RES / "uq/benchmark/eol_summary.csv").set_index(["where", "method"])
    rows = []
    for m, lab in NAMES.items():
        if m == "conformal":
            continue
        c = []
        for w in ("in-distribution", "unseen datasets"):
            r = e.loc[(w, m)]
            c += [f"{100 * r.cov80:.0f}", f"{100 * r.cov90:.0f}", f"{r.median_ape:.0f}", f"{r.crps_rel:.2f}"]
        rows.append(" & ".join([lab, *c]))
    write("eol", "lrrrrrrrr", r" & \multicolumn{4}{c}{Known datasets (36 cells)} & \multicolumn{4}{c}{Unseen datasets (30 cells)} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9} Method & 80\,\% & 90\,\% & Err. & CRPS & 80\,\% & 90\,\% & Err. & CRPS", rows)

    c = pd.read_csv(RES / "data/cells_and_splits.csv")
    ev = p[p.method == "mp_copula"].groupby("group").cell_id.nunique()
    rows = []
    for g, lab in GROUPS.items():
        d = c[(c.dataset_source + "/" + c.chemistry) == g]
        n = d.split.value_counts()
        ts = sorted(set(d.temperature))
        cr = sorted(set(d.C_rate.dropna()))
        rows.append(" & ".join([lab, str(len(d)), (f"{ts[0]:g}" if len(ts) == 1 else f"$-${-ts[0]:g} to {ts[-1]:g}" if ts[0] < 0 else f"{ts[0]:g}--{ts[-1]:g}"),
                                (f"{cr[0]:g}" if len(cr) == 1 else f"{cr[0]:g}--{cr[-1]:g}") if cr else "n/a",
                                f"{d.last_cycle.min():.0f}--{d.last_cycle.max():.0f}",
                                *(str(n.get(k, 0)) if n.get(k, 0) else "--" for k in ("calibration", "conformal")),
                                str(n.get("test", 0) + n.get("ood", 0)), str(ev[g])]))
        if g in ("wheeler/LFP", "oxford/LCO_NCO"):
            rows.append(r"\midrule")
    write("data", "lrllrrrrr", r"Population & Cells & $T$ ($^\circ$C) & C-rate & Last cycle & Cal. & Conf. & Held out & Scored", rows)

    s = pd.read_csv(RES / "priors/prior_summary.csv").set_index(["prior", "parameter"])
    lab = {"s0": r"Initial SOH $s_0$ (\%)", "L": "Loss at cycle 1000 $L$ (points)", "p": "Fade exponent $p$",
           "SOH_k": r"Knee onset $\mathrm{SOH}_k$ (\%)", "kappa": r"Relative knee slope $\kappa$",
           "r": r"Knee time constant $r=\tau/n_k$"}
    write("prior", "lrr", "Parameter & Original (19 cells) & Expanded (151 cells)",
          [f"{v} & " + " & ".join(f"{r.q50:.{d}f}~~[{r.q05:.{d}f},\\ {r.q95:.{d}f}]" for r in
                                  (s.loc[(q, k)] for q in ("original", "expanded")))
           for k, v in lab.items() for d in [1 if k in ("s0", "L", "SOH_k") else 2]])

    d = pd.read_csv(RES / "uq/pfn_martingale_drift.csv").set_index("group")
    write("drift", "lrrr", "Population & Mean shift & Largest shift & SD ratio",
          [f"{lab} & ${d.loc[g, 'mean_shift']:.1f}$ & {d.loc[g, 'max_abs_shift']:.1f} & {d.loc[g, 'sd_ratio_at_horizon_half']:.2f}"
           for g, lab in GROUPS.items() if g in d.index])

    q = p[p.method.isin(["mp_copula", "mp_parametric"])].groupby(["group", "method", "cell_id"])[
        ["hit_0.80", "hit_0.90", "crps"]].mean().groupby(["group", "method"]).mean()
    write("groups", "lrrrrrrr", r" & & \multicolumn{3}{c}{Copula on PFN} & \multicolumn{3}{c}{Parametric} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8} Population & Cells & 80\,\% & 90\,\% & CRPS & 80\,\% & 90\,\% & CRPS",
          [f"{lab} & {ev[g]} & " + " & ".join(
              f"{100 * r['hit_0.80']:.0f} & {100 * r['hit_0.90']:.0f} & {r['crps']:.2f}"
              for r in (q.loc[(g, 'mp_copula')], q.loc[(g, 'mp_parametric')])) for g, lab in GROUPS.items() if g != "target/LFP"])
    print(json.loads((RES / "uq/benchmark/run.json").read_text())["cells"], "cells ->", OUT)


if __name__ == "__main__":
    main()
