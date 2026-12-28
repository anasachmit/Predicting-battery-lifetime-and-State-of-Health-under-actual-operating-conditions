"""UQ benchmark: martingale posteriors against conformal, bootstrap and direct PFN.

    python scripts/run_uq.py --B 100 --limit 2 --tag smoke    # about a minute
    python scripts/run_uq.py                                  # configs/uq_benchmark.json

Scores are computed against raw measurements, so every method that returns latent
curves gets the same additive measurement noise. ``--split conformal`` evaluates on
the development cells (conformal prediction is skipped there: it was fitted on them).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import RESULTS                                             # noqa: E402
from src.data.multi import benchmark_cells, load, ood_sources              # noqa: E402
from src.data.schema import assign_splits, to_cells                        # noqa: E402
from src.priors.hierarchical import HierarchicalPrior                      # noqa: E402
from src.uq.forecast import OOD_AGE, Forecaster, make_task, on_eval        # noqa: E402
from src.uq.martingale_posterior import eol_cycles                         # noqa: E402
from src.uq.scoring import HEADLINE, LEVELS, cluster_se, crps, score_samples   # noqa: E402

METHODS = ("mp_parametric", "mp_copula", "mp_pfn", "mp_pfn_refit", "pfn_direct", "bootstrap", "conformal")
_F: Forecaster | None = None


def _init(prior: str, ckpt: str | None, conformal_tasks: list, seed: int) -> None:
    global _F
    net = None
    if ckpt:
        import torch

        from src.pfn.conditional import load_weights
        torch.set_num_threads(2)
        net = load_weights(Path(ckpt))
    _F = Forecaster(HierarchicalPrior.load(Path(prior)), net, seed)
    _F.fit_conformal(conformal_tasks)


def _run(a: tuple) -> tuple[list[dict], list[dict]]:
    """All methods on one cell. The random stream depends on the cell only."""
    t, methods, B, Mp, Mc, split = a
    f, pts, rul = _F, [], []
    base = [f.seed, zlib.crc32(t.prefix.cell_id.encode())]
    sigma = f.posterior(t)[2]
    y0 = float(np.median(t.prefix.y[-5:]))
    cache: dict[str, np.ndarray] = {}
    for m in methods:
        rng = np.random.default_rng([*base, zlib.crc32(m.replace("_refit", "").encode())])
        t0 = time.time()
        if m == "conformal":
            samples, curves = f.conformal(t, B, rng), None
        else:
            if m == "mp_parametric":
                curves = f.mp_parametric(t, B, rng, Mp).draws["curve"]
            elif m == "mp_copula":
                curves = f.mp_copula(t, B, rng, Mc).draws["curve"]
            elif m in ("mp_pfn", "mp_pfn_refit"):
                if not cache:
                    d = f.mp_pfn(t, B, rng).draws
                    cache = {"mp_pfn": d["curve"], "mp_pfn_refit": d["refit_curve"]}
                curves = cache[m]
            else:
                curves = getattr(f, m)(t, B, rng)
            samples = on_eval(curves, t) + sigma * np.random.default_rng([*base, 1]).standard_normal((B, t.n_eval.size))
        sec = time.time() - t0
        s = score_samples(samples, t.y_eval)
        meta = dict(method=m, cell_id=t.prefix.cell_id, group=t.prefix.group, split=split)
        for g in range(t.n_eval.size):
            pts.append(dict(meta, cycle=t.n_eval[g], rel_age=t.n_eval[g] / t.n0, y=t.y_eval[g],
                            **{k: float(v[g]) for k, v in s.items()}))
        if curves is not None:
            e = eol_cycles(curves, t.grid, t.n0, y0)
            h = t.grid[-1]
            truth = t.eol if t.eol <= h else np.inf
            q = np.quantile(np.minimum(e, 1e9), [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
            rul.append(dict(meta, n0=t.n0, horizon=h, eol_true=truth, last_cycle=float(t.n_eval[-1]),
                            seconds=sec, p_beyond_horizon=float(np.isinf(e).mean()),
                            crps_rel=(float(crps(np.minimum(e, h)[:, None], np.array([truth]))[0] / t.n0)
                                      if np.isfinite(truth) else np.nan),
                            **{f"q{int(p * 100):02d}": v for p, v in
                               zip([.05, .1, .25, .5, .75, .9, .95], q)}))
    return pts, rul


def summarise(d: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Mean over cells of per-cell means, with cell-clustered standard errors."""
    old = d.rel_age >= OOD_AGE
    # The six private target cells set parameter ranges of the prior the network was
    # pretrained on, so they are reported apart and never in the headline views.
    leaky = d.group.str.startswith("target/")
    views = {"in-distribution / all future": d.split != "ood",
             "in-distribution / unseen ages": (d.split != "ood") & old,
             "unseen datasets / all future": (d.split == "ood") & ~leaky,
             "unseen datasets / unseen ages": (d.split == "ood") & ~leaky & old,
             "private target cells / all future (not leak-free)": leaky}
    rows = []
    for name, k in views.items():
        for m, g in d[k].groupby("method", sort=False):
            c = g.cell_id.to_numpy()
            r = dict(view=name, method=m, cells=len(np.unique(c)), points=len(g))
            for lev in HEADLINE:
                r[f"cov{int(lev * 100)}"] = g.groupby("cell_id")[f"hit_{lev:.2f}"].mean().mean()
                r[f"cov{int(lev * 100)}_se"] = cluster_se(g[f"hit_{lev:.2f}"].to_numpy(), c, rng)
            r["width80"] = g.groupby("cell_id")["width_0.80"].mean().mean()
            for s in ("crps", "nll", "ae", "crps60", "ae60"):
                r[s] = g.groupby("cell_id")[s].mean().mean()
                r[f"{s}_se"] = cluster_se(g[s].to_numpy(), c, rng)
            r["ece"] = float(np.mean([abs(g.groupby("cell_id")[f"hit_{p:.2f}"].mean().mean() - p)
                                      for p in LEVELS]))
            rows.append(r)
    return pd.DataFrame(rows)


def summarise_rul(r: pd.DataFrame) -> pd.DataFrame:
    """End-of-life (80 % SOH) scores on the cells whose crossing was observed."""
    o = r[np.isfinite(r.eol_true)].copy()
    o["hit80"] = (o.eol_true >= o.q10) & (o.eol_true <= o.q90)
    o["hit90"] = (o.eol_true >= o.q05) & (o.eol_true <= o.q95)
    o["ape"] = 100 * (np.minimum(o.q50, o.horizon) - o.eol_true).abs() / o.eol_true
    o = o[~o.group.str.startswith("target/")]
    o["where"] = np.where(o.split == "ood", "unseen datasets", "in-distribution")
    return o.groupby(["where", "method"], sort=False).agg(
        cells=("ape", "size"), cov80=("hit80", "mean"), cov90=("hit90", "mean"),
        median_ape=("ape", "median"), crps_rel=("crps_rel", "mean"), seconds=("seconds", "mean")).reset_index()


def main() -> None:
    cfg = json.loads((ROOT / "configs" / "uq_benchmark.json").read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--B", type=int, default=cfg["B"])
    ap.add_argument("--limit", type=int, default=cfg["max_cells_per_group"], help="cells per group")
    ap.add_argument("--split", choices=["test", "conformal"], default="test")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--origin", type=float, default=cfg["origin"])
    ap.add_argument("--checkpoint", type=Path, default=RESULTS / cfg["checkpoint"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="benchmark")
    a = ap.parse_args()

    cells = to_cells(benchmark_cells(load()))
    split = assign_splits(cells, ood_sources())
    prior = RESULTS / cfg["prior"]
    HierarchicalPrior.load(prior).assert_disjoint([i for i, s in split.items() if s != "calibration"])
    cal = [c for c in cells if split[c.cell_id] == "calibration"]
    rng = np.random.default_rng(cfg["seed"])
    wanted = ("conformal",) if a.split == "conformal" else ("test", "ood")
    tasks, skipped = [], 0
    for grp in sorted({c.group for c in cells}):
        sub = [c for c in cells if c.group == grp and split[c.cell_id] in wanted]
        sub = [sub[i] for i in rng.permutation(len(sub))]
        ts = [t for t in (make_task(c, cal, a.origin) for c in sub) if t is not None]
        skipped += len(sub) - len(ts)
        tasks += [(t, split[t.prefix.cell_id]) for t in ts[:a.limit]]
    conf = [t for c in cells if split[c.cell_id] == "conformal"
            for t in [make_task(c, cal, a.origin)] if t is not None]
    per: dict[str, int] = {}
    conf = [t for t in conf if per.setdefault(t.prefix.group, 0) < 6
            and not per.__setitem__(t.prefix.group, per[t.prefix.group] + 1)]
    methods = [m for m in a.methods if not (m == "conformal" and a.split == "conformal")]
    ckpt = str(a.checkpoint) if any("pfn" in m or m == "mp_copula" for m in methods) else None
    print(f"{len(tasks)} cells ({skipped} too short), {len(conf)} conformal cells, B={a.B}", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init,
                             initargs=(str(prior), ckpt, conf, cfg["seed"])) as ex:
        res = list(ex.map(_run, [(t, methods, a.B, cfg["M_parametric"], cfg["M_copula"], s)
                                 for t, s in tasks]))
    pts = pd.DataFrame([r for p, _ in res for r in p])
    rul = pd.DataFrame([r for _, q in res for r in q])
    out = RESULTS / "uq" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    s, sr = summarise(pts, rng), summarise_rul(rul)
    pts.to_parquet(out / "points.parquet", index=False)
    rul.to_csv(out / "eol.csv", index=False)
    s.to_csv(out / "summary.csv", index=False)
    sr.to_csv(out / "eol_summary.csv", index=False)
    (out / "run.json").write_text(json.dumps(dict(cfg, B=a.B, limit=a.limit, origin=a.origin, split=a.split,
                                                  cells=len(tasks), conformal_cells=len(conf),
                                                  seconds=round(time.time() - t0)), indent=1))
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(s.drop(columns=[c for c in s if c.endswith("_se")]).round(3).to_string(index=False))
    print(sr.round(3).to_string(index=False))
    print(f"{time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
