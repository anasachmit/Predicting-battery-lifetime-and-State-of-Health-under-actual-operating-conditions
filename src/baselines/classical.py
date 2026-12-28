"""Classical SOH forecasters: gradient boosting, forests, linear models, curve fits.

All of them are trained on the *whole lives* of the real calibration cells, i.e. on
at least as much real data as the synthetic-prior methods see. Each training example
is (what is known at a forecast origin, a future cycle) -> measured SOH. The origins
span several SOH levels, which multiplies the examples per cell.

Hyperparameters are chosen by cross-validation grouped by cell, on calibration cells
only. Every method returns predictive samples of *measured* SOH.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.special import ndtri

from ..data.schema import Cell
from ..priors.hierarchical import thin
from ..uq.forecast import Task, make_task
from ..uq.martingale_posterior import interp_z

ORIGINS = (98.0, 97.0, 96.0, 95.0, 94.0, 92.0, 90.0)
FRACTIONS = np.linspace(0, 1, 9)[1:]
QUANTILES = np.array([0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95])      # those of the network
AGE_BINS = np.array([1.0, 1.25, 1.5, 2.0, 3.0, 5.0, np.inf])


def prefix_features(prefix: Cell, group_names: list[str]) -> np.ndarray:
    """Everything known at the origin. The group is one-hot, all zero if unseen."""
    n0, y0 = prefix.n[-1], np.median(prefix.y[-5:])
    curve = np.interp(FRACTIONS * n0, prefix.n, prefix.y)
    late = prefix.n >= 0.5 * n0
    slope = (np.polyfit(prefix.n[late] / n0, prefix.y[late], 1)[0] if late.sum() > 2 else curve[-1] - curve[3])
    hot = [float(prefix.group == g) for g in group_names]
    return np.array([prefix.T, prefix.C, np.log(n0), y0, slope, slope / n0 * 1000, *curve, *hot])


def design(prefix: Cell, cycles: np.ndarray, group_names: list[str]) -> np.ndarray:
    """One row per future cycle."""
    f = prefix_features(prefix, group_names)
    n = np.asarray(cycles, float)
    r = n / prefix.n[-1]
    return np.column_stack([np.tile(f, (n.size, 1)), n, np.log(n), r, np.log(r)])


@dataclass
class TrainingSet:
    """Stacked examples; ``w`` gives every cell the same total weight."""

    X: np.ndarray
    y: np.ndarray
    y0: np.ndarray             # last observed level
    trend: np.ndarray          # power law fitted to the prefix, extrapolated
    rel: np.ndarray
    cell: np.ndarray
    w: np.ndarray
    tasks: list[Task] = field(default_factory=list)


def training_set(cells: list[Cell], group_names: list[str]) -> TrainingSet:
    X, y, y0, trend, rel, who, tasks = [], [], [], [], [], [], []
    for i, c in enumerate(cells):
        for o in ORIGINS:
            t = make_task(c, [], o)
            if t is None:
                continue
            X.append(design(t.prefix, t.n_eval, group_names))
            y.append(t.y_eval)
            y0.append(np.full(t.n_eval.size, np.median(t.prefix.y[-5:])))
            trend.append(trend_of(t))
            rel.append(t.n_eval / t.n0)
            who.append(np.full(t.n_eval.size, i))
            tasks.append(t)
    who = np.concatenate(who)
    w = 1.0 / np.bincount(who)[who]
    return TrainingSet(np.concatenate(X), np.concatenate(y), np.concatenate(y0), np.concatenate(trend),
                       np.concatenate(rel),
                       who, w / w.mean(), tasks)


def level_of(t: Task) -> np.ndarray:
    return np.full(t.n_eval.size, np.median(t.prefix.y[-5:]))


def trend_of(t: Task) -> np.ndarray:
    return np.clip(power_law(t.prefix, t.n_eval), 0, 110)


def folds(cell: np.ndarray, k: int = 5, seed: int = 0) -> list[np.ndarray]:
    """Boolean validation masks; a cell is never on both sides."""
    ids = np.random.default_rng(seed).permutation(np.unique(cell))
    return [np.isin(cell, part) for part in np.array_split(ids, min(k, ids.size))]


def pinball(q: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Weighted mean pinball loss over ``QUANTILES``."""
    d = y[:, None] - q
    return float(np.average(np.maximum(QUANTILES * d, (QUANTILES - 1) * d).mean(1), weights=w))


class QuantileModel:
    """Base: quantiles of ``offset - SOH``.

    ``offset`` is the last observed level or, with ``trend=True``, the power law
    fitted to the cell's own prefix. The second gives tree models, which are constant
    outside their training range, a way to extrapolate.
    """

    grid: dict[str, tuple] = {}
    rounds: tuple = (None,)            # stages of one fit that can be scored separately

    def __init__(self, seed: int = 0, threads: int = 4, trend: bool = False) -> None:
        self.seed, self.threads, self.trend, self.params = seed, threads, trend, {}

    def _fit(self, X, z, w, **p):
        raise NotImplementedError

    def _quantiles(self, m, X, rounds=None) -> np.ndarray:
        raise NotImplementedError

    def fit(self, d: TrainingSet, params: dict | None = None) -> "QuantileModel":
        """Tune by grouped cross-validation, unless ``params`` of an earlier fit are given."""
        z, masks = (d.trend if self.trend else d.y0) - d.y, folds(d.cell)
        if params:
            self.params, self.best_round = params, params["rounds"]
            self.model = self._fit(d.X, z, d.w, **{k: params[k] for k in self.grid})
            return self
        self.cv = []
        for combo in product(*self.grid.values()):
            p = dict(zip(self.grid, combo))
            q = {r: np.empty((len(z), QUANTILES.size)) for r in self.rounds}
            for v in masks:
                m = self._fit(d.X[~v], z[~v], d.w[~v], **p)
                for r in self.rounds:
                    q[r][v] = self._quantiles(m, d.X[v], r)
            self.cv += [(pinball(np.sort(q[r], 1), z, d.w), p, r) for r in self.rounds]
        loss, p, self.best_round = min(self.cv, key=lambda c: c[0])
        self.params = dict(p, rounds=self.best_round, cv_pinball=round(loss, 4))
        self.model = self._fit(d.X, z, d.w, **p)
        return self

    def sample(self, t: Task, B: int, rng: np.random.Generator, group_names: list[str]) -> np.ndarray:
        q = np.sort(self._quantiles(self.model, design(t.prefix, t.n_eval, group_names), self.best_round), 1)
        q = (trend_of(t) if self.trend else level_of(t))[:, None] - q[:, ::-1]      # quantiles of SOH
        return interp_z(rng.standard_normal(B)[:, None], ndtri(QUANTILES), np.broadcast_to(q, (B, *q.shape)))


class XGBoostQuantile(QuantileModel):
    """Gradient-boosted trees with the multi-quantile pinball objective."""

    grid = dict(max_depth=(3, 5, 7, 9), min_child_weight=(5,))
    rounds = (50, 100, 200, 400, 800)

    def _fit(self, X, z, w, **p):
        import xgboost as xgb
        return xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=QUANTILES, tree_method="hist",
                                n_estimators=max(self.rounds), learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, random_state=self.seed, n_jobs=self.threads,
                                **p).fit(X, z, sample_weight=w)

    def _quantiles(self, m, X, rounds=None):
        return m.predict(X, iteration_range=(0, rounds))


class QuantileForest(QuantileModel):
    """Quantile regression forest (Meinshausen, 2006).

    As in the R package, each leaf keeps one random training value; the quantiles
    are taken over the trees.
    """

    grid = dict(min_samples_leaf=(1, 2, 5, 20), max_features=(0.15, 0.33, 0.7))

    def _fit(self, X, z, w, **p):
        from sklearn.ensemble import RandomForestRegressor
        X = np.nan_to_num(X, nan=-99.0)
        m = RandomForestRegressor(400, random_state=self.seed, n_jobs=self.threads, **p).fit(X, z, sample_weight=w)
        leaves, rng = m.apply(X), np.random.default_rng(self.seed)
        keep = np.zeros((m.n_estimators, leaves.max() + 1))
        for t in range(m.n_estimators):
            o = rng.choice(len(z), len(z), p=w / w.sum())
            keep[t, leaves[:, t]] = z                      # fallback, then a weighted draw
            keep[t, leaves[o, t]] = z[o]
        return m, keep

    def _quantiles(self, fitted, X, rounds=None):
        m, keep = fitted
        v = keep[np.arange(m.n_estimators), m.apply(np.nan_to_num(X, nan=-99.0))]
        return np.quantile(v, QUANTILES, axis=1).T


class ResidualModel:
    """Point forecaster + out-of-fold residuals, pooled by relative age."""

    def point(self, t: Task) -> np.ndarray:
        raise NotImplementedError

    def _store(self, rel: np.ndarray, res: np.ndarray, w: np.ndarray) -> None:
        self.res = []
        for lo, hi in zip(AGE_BINS[:-1], AGE_BINS[1:]):
            k = (rel >= lo) & (rel < hi)
            if k.sum() < 10 and self.res:            # age never reached in training
                self.res.append(self.res[-1])
                continue
            o = np.argsort(res[k])
            self.res.append((res[k][o], np.cumsum(w[k][o]) / w[k].sum()))

    def sample(self, t: Task, B: int, rng: np.random.Generator, group_names=None) -> np.ndarray:
        u, out = rng.random(B), np.empty((B, t.n_eval.size))
        p = self.point(t)
        b = np.clip(np.searchsorted(AGE_BINS, t.n_eval / t.n0, side="right") - 1, 0, len(self.res) - 1)
        for g in range(t.n_eval.size):
            r, c = self.res[b[g]]
            out[:, g] = p[g] + np.interp(u, c, r)
        return out


class RidgeModel(ResidualModel):
    """Regularised linear regression on the same features (Severson-style)."""

    def __init__(self, group_names: list[str]) -> None:
        self.names = group_names

    def _make(self, X, z, w, alpha):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha)).fit(X, z, ridge__sample_weight=w)

    def fit(self, d: TrainingSet) -> "RidgeModel":
        z, best = d.y0 - d.y, None
        for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0):
            oof = np.empty(len(z))
            for v in folds(d.cell):
                oof[v] = self._make(d.X[~v], z[~v], d.w[~v], alpha).predict(d.X[v])
            loss = np.average(np.abs(z - oof), weights=d.w)
            if best is None or loss < best[0]:
                best = (loss, alpha, oof)
        self.params = dict(alpha=best[1])
        self.model = self._make(d.X, z, d.w, best[1])
        self._store(d.rel, best[2] - z, d.w)
        return self

    def point(self, t: Task) -> np.ndarray:
        return np.median(t.prefix.y[-5:]) - self.model.predict(design(t.prefix, t.n_eval, self.names))


def power_law(prefix: Cell, cycles: np.ndarray) -> np.ndarray:
    """Least-squares ``s0 - b n^p`` on the prefix, p on a grid in [0.3, 2]."""
    n, y, w = thin(prefix.n, prefix.y, 60)
    n, y = n[w > 0], y[w > 0]
    best = None
    for p in np.arange(0.3, 2.01, 0.05):
        X = np.column_stack([np.ones(n.size), -(n / n[-1]) ** p])
        c = np.linalg.lstsq(X, y, rcond=None)[0]
        e = ((X @ c - y) ** 2).sum()
        if best is None or e < best[0]:
            best = (e, p, c)
    _, p, c = best
    return c[0] - c[1] * (np.asarray(cycles) / n[-1]) ** p


def linear_trend(prefix: Cell, cycles: np.ndarray) -> np.ndarray:
    """Straight line through the second half of the prefix."""
    k = prefix.n >= 0.5 * prefix.n[-1]
    k = k if k.sum() > 2 else np.ones(prefix.n.size, bool)
    a, b = np.polyfit(prefix.n[k], prefix.y[k], 1)
    return a * np.asarray(cycles) + b


def _basis_fit(prefix: Cell, cycles: np.ndarray, bases) -> np.ndarray:
    """Best of several ``s0 - sum_j b_j f_j(n / n0)`` with ``b_j >= 0`` (so SOH only falls)."""
    from scipy.optimize import nnls
    n, y, w = thin(prefix.n, prefix.y, 60)
    u, y, v = n[w > 0] / prefix.n[-1], y[w > 0], np.asarray(cycles, float) / prefix.n[-1]
    best = None
    for f in bases:
        c, e = nnls(np.column_stack([np.ones(u.size), *(-g for g in f(u))]), y)
        if best is None or e < best[0] - 1e-9:
            best = (e, f, c)
    _, f, c = best
    return c[0] - np.column_stack(f(v)) @ c[1:]


def sqrt_law(prefix: Cell, cycles: np.ndarray) -> np.ndarray:
    """``s0 - b sqrt(n)``: diffusion-limited SEI growth."""
    return _basis_fit(prefix, cycles, [lambda u: (np.sqrt(u),)])


def sqrt_linear_law(prefix: Cell, cycles: np.ndarray) -> np.ndarray:
    """``s0 - b sqrt(n) - c n``: SEI growth plus a constant loss per cycle."""
    return _basis_fit(prefix, cycles, [lambda u: (np.sqrt(u), u)])


def exponential_law(prefix: Cell, cycles: np.ndarray) -> np.ndarray:
    """``s0 exp(-k n)``, fitted on ln SOH."""
    n, y, w = thin(prefix.n, prefix.y, 60)
    k, b = np.polyfit(n[w > 0], np.log(y[w > 0]), 1)
    return np.exp(np.minimum(k * np.asarray(cycles, float) + b, np.log(110.0)))


def double_exponential_law(prefix: Cell, cycles: np.ndarray) -> np.ndarray:
    """``s0 - a (1 - exp(-k1 n)) - c (exp(k2 n) - 1)``: early loss, then acceleration."""
    def basis(k1: float, k2: float):
        return lambda u: (-np.expm1(-k1 * u), np.expm1(np.minimum(k2 * u, 50.0)))
    return _basis_fit(prefix, cycles, [basis(a, b) for a in (0.3, 1.0, 3.0, 10.0) for b in (0.1, 0.3, 1.0, 2.0, 4.0)])


LAWS = dict(linear=linear_trend, power=power_law, sqrt=sqrt_law, sqrt_linear=sqrt_linear_law,
            exponential=exponential_law, double_exponential=double_exponential_law)


class CurveFit(ResidualModel):
    """Per-cell extrapolation; only the residual spread is learnt from other cells."""

    def __init__(self, curve) -> None:
        self.curve, self.params = curve, {}

    def fit(self, d: TrainingSet) -> "CurveFit":
        self._store(d.rel, d.y - np.concatenate([self.point(t) for t in d.tasks]), d.w)
        return self

    def point(self, t: Task) -> np.ndarray:
        return np.clip(self.curve(t.prefix, t.n_eval), 0, 110)


def fit_all(calibration: list[Cell], seed: int = 0, threads: int = 4,
            params: dict | None = None) -> tuple[dict, list[str]]:
    """Every baseline, tuned (or given ``params``) and fitted; also the group names."""
    names = sorted({c.group for c in calibration})
    d = training_set(calibration, names)
    models = dict(xgboost=XGBoostQuantile(seed, threads), xgboost_trend=XGBoostQuantile(seed, threads, trend=True),
                  random_forest=QuantileForest(seed, threads),
                  ridge=RidgeModel(names), power_law=CurveFit(power_law), linear_trend=CurveFit(linear_trend))
    return {k: m.fit(d, params[k]) if params and isinstance(m, QuantileModel) else m.fit(d)
            for k, m in models.items()}, names
