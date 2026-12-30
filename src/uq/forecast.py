"""Forecasting tasks and the methods compared in the UQ benchmark.

A task hides everything after the first time a cell falls to ``origin`` % SOH.
Every method returns ``(B, len(grid))`` latent curves on the same future grid.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.schema import Cell
from ..pfn.conditional import N_OWN, N_REF_PTS, future_grid
from ..priors.hierarchical import HierarchicalPrior, decay, first_crossing, fit_map, thin
from .martingale_posterior import (CopulaRule, ParametricRule, PFNRolloutRule, interp_z,
                                   predictive_resampling)

N_EVAL = 20
OOD_AGE = 2.0         # "unseen ages": cycles beyond twice the observed age


@dataclass
class Task:
    """What a method may see (``prefix``, ``refs``) and the hidden truth."""

    prefix: Cell
    refs: list[Cell]
    group: str | None              # None: no calibration cell of this population
    n0: float
    grid: np.ndarray
    n_eval: np.ndarray
    y_eval: np.ndarray
    eol: float                     # observed 80 % crossing, inf if censored


def make_task(cell: Cell, calibration: list[Cell], origin: float = 95.0,
              max_refs: int = 4) -> Task | None:
    """Build a task, or ``None`` if the cell is too short on either side."""
    # causal origin: median of the last 5 values, so a single outlier cannot trigger it
    med = np.array([np.median(cell.y[max(0, i - 4):i + 1]) for i in range(len(cell.y))])
    below = np.flatnonzero(med <= origin)
    if not below.size or below[0] < 4 or len(cell.y) - below[0] - 1 < 4:
        return None
    n0 = float(cell.n[below[0]])
    grid = future_grid(n0)
    fut = (cell.n > n0) & (cell.n <= grid[-1])
    nf, yf = cell.n[fut], cell.y[fut]
    k = np.unique(np.linspace(0, len(nf) - 1, min(N_EVAL, len(nf))).round().astype(int))
    peers = [c for c in calibration if c.group == cell.group]

    def dist(c: Cell) -> float:
        dt = 0.0 if np.isnan(c.T + cell.T) else abs(c.T - cell.T) / 10
        dc = 0.0 if np.isnan(c.C + cell.C) else abs(np.log(c.C / cell.C))
        return dt + dc
    peers = sorted(peers, key=lambda c: (dist(c), c.cell_id))[:max_refs]
    return Task(cell.until(n0), peers, cell.group if peers else None, n0, grid, nf[k], yf[k],
                float(first_crossing(cell.y[None], cell.n, 80.0)[0]))


def on_eval(curves: np.ndarray, t: Task) -> np.ndarray:
    """Interpolate curves (in ln cycle) from the grid to the evaluated cycles."""
    x = np.log(np.concatenate([[t.n0], t.grid]))
    y0 = float(np.median(t.prefix.y[-5:]))
    full = np.concatenate([np.full((len(curves), 1), y0), curves], 1)
    return np.stack([np.interp(np.log(t.n_eval), x, c) for c in full])


class Forecaster:
    """Holds the prior, the network and the conformal residuals."""

    def __init__(self, prior: HierarchicalPrior, net=None, seed: int = 0) -> None:
        self.prior, self.net, self.seed = prior, net, seed
        self.residuals: list[tuple[np.ndarray, np.ndarray]] = []

    # -- shared pieces -------------------------------------------------------
    def posterior(self, t: Task) -> tuple[np.ndarray, np.ndarray, float]:
        """MAP and Laplace covariance of the decay law given the prefix only.

        The likelihood is discounted for residual autocorrelation (see
        ``HierarchicalPrior.inflation``). The third value is the plain noise SD.
        """
        k = self.prior.inflation
        mu, cov = self.prior.for_group(t.group)
        n, y, w = (a[None] for a in thin(t.prefix.n, t.prefix.y, N_OWN))
        phi, _, rmse = fit_map(n, y, w, mu, cov, np.array([k * self.prior.sigma]))
        sigma = float(np.clip(rmse[0] * np.sqrt(w.sum() / max(w.sum() - 3, 1)),
                              0.5 * self.prior.sigma, 2.0))
        phi, S, _ = fit_map(n, y, w, mu, cov, np.array([k * sigma]))
        return phi[0], S[0], sigma

    def rollout_rule(self, t: Task, sigma: float, refit: bool = True) -> PFNRolloutRule:
        from ..pfn.features import normalise
        C = t.prefix.C if np.isfinite(t.prefix.C) else 1.0     # unknown rate: 1C
        ref = [np.zeros((0, 4), np.float32)]
        for c in t.refs:
            k = np.linspace(0, len(c.n) - 1, N_REF_PTS).round().astype(int)
            ref.append(normalise(np.full(k.size, c.T), np.full(k.size, c.C if np.isfinite(c.C) else 1.0),
                                 c.n[k], np.clip(c.y[k], 40, 115)))
        k = np.linspace(0, len(t.prefix.n) - 1, N_OWN).round().astype(int)
        mu, cov = self.prior.for_group(t.group)
        return PFNRolloutRule(self.net, np.concatenate(ref), t.prefix.T, C, t.prefix.n[k],
                              t.prefix.y[k], t.grid, mu, cov, self.prior.inflation * sigma, refit)

    # -- martingale posteriors -------------------------------------------------
    def mp_parametric(self, t: Task, B: int, rng, M: int = 300, checkpoints=()):
        phi, S, sigma = self.posterior(t)
        return predictive_resampling(ParametricRule(phi, S, self.prior.inflation * sigma, t.grid), B, M, rng, checkpoints)

    def mp_copula(self, t: Task, B: int, rng, M: int = 300, checkpoints=()):
        r = self.rollout_rule(t, self.prior.sigma, refit=False)
        q = r.quantiles(np.empty((1, 0)), t.grid)[0]
        rule = CopulaRule(t.grid, q, r.z_levels, n_obs=len(np.unique(r.n_obs)))
        return predictive_resampling(rule, B, M, rng, checkpoints)

    def mp_pfn(self, t: Task, B: int, rng, checkpoints=(), refit: bool = True):
        r = self.rollout_rule(t, self.prior.sigma, refit)
        return predictive_resampling(r, B, t.grid.size, rng, checkpoints)

    # -- baselines -------------------------------------------------------------
    def pfn_direct(self, t: Task, B: int, rng) -> np.ndarray:
        """Direct multi-horizon PFN quantiles: no resampling, comonotone curves."""
        r = self.rollout_rule(t, self.prior.sigma, refit=False)
        q = r.quantiles(np.empty((1, 0)), t.grid)[0]
        z = rng.standard_normal(B)
        return interp_z(z[:, None], r.z_levels, np.broadcast_to(q, (B, *q.shape)))

    def bootstrap(self, t: Task, B: int, rng) -> np.ndarray:
        """Residual bootstrap of the regularised least-squares fit of the prefix."""
        mu, cov = self.prior.for_group(t.group)
        phi, _, sigma = self.posterior(t)
        n, y, w = thin(t.prefix.n, t.prefix.y, N_OWN)
        fit = decay(phi, n)
        res = (y - fit)[w > 0]
        yb = fit + (res - res.mean())[rng.integers(res.size, size=(B, n.size))]
        ph, _, _ = fit_map(np.tile(n, (B, 1)), yb, np.tile(w, (B, 1)), mu, cov,
                           np.full(B, self.prior.inflation * sigma),
                           iters=20, starts=((0.0, 0.0),))
        return decay(ph, np.tile(t.grid, (B, 1)))

    def fit_conformal(self, tasks: list[Task]) -> None:
        """Signed residual paths of the MAP forecast on the conformal split."""
        self.residuals = []
        for t in tasks:
            self.residuals.append((t.n_eval / t.n0, t.y_eval - decay(self.posterior(t)[0], t.n_eval)))

    def conformal(self, t: Task, B: int, rng) -> np.ndarray:
        """Split conformal predictive distribution around the MAP forecast.

        One score per conformal cell and relative age ``n / n0`` (its last
        available one if the record is shorter), so that scores are exchangeable
        across cells. Returns *noisy* SOH at the evaluated cycles.
        """
        if not self.residuals:
            raise RuntimeError("call fit_conformal first")
        point = decay(self.posterior(t)[0], t.n_eval)
        R = np.stack([np.interp(t.n_eval / t.n0, a, r) for a, r in self.residuals])   # (cells, G)
        u = rng.random(B)
        srt = np.sort(R, axis=0)
        pos = u * (len(R) + 1) - 1                          # rank among n + 1
        lo = np.clip(np.floor(pos).astype(int), 0, len(R) - 1)
        hi = np.clip(lo + 1, 0, len(R) - 1)
        fr = np.clip(pos - lo, 0, 1)[:, None]
        return point + srt[lo] * (1 - fr) + srt[hi] * fr
