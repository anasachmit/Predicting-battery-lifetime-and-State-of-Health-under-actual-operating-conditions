r"""Hierarchical prior over the decay law, fitted on calibration cells only.

Decay law (the L3 law of the foundation model, with a scale-free knee):

.. math::

    base(n) = s_0 - L (n/1000)^p, \qquad n_k : base(n_k) = SOH_k

    SOH(n) = base(n) - g\,\tau\,(e^{(n-n_k)/\tau} - 1)_+, \quad
    \tau = r\,n_k, \quad g = \kappa\,(s_0 - SOH_k)/n_k

``kappa`` is the initial knee slope relative to the mean slope before the knee.
Unlike ``g`` it is dimensionless, so only ``L`` carries the time scale and cells
living 300 or 10 000 cycles share one population.

Unconstrained coordinates ``phi = (s0, ln L, logit p, logit SOH_k, ln kappa, ln r)``.

Hierarchy: ``phi_cell ~ N(mu_group, W)`` and ``mu_group ~ N(mu, B)`` with
``group = dataset x chemistry``. Fitted by Laplace-EM: per-cell MAP fits, then
moment updates that include the per-cell Laplace covariance. Parameters a cell
does not identify (the knee of a cell that never reached it) are therefore not
mistaken for population spread or for information.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..data.schema import Cell

PARAMS = ("s0", "ln_L", "logit_p", "logit_SOHk", "ln_kappa", "ln_r")
DIM = len(PARAMS)
N_REF = 1000.0
P_LO, P_HI = 0.3, 1.5
K_LO, K_HI = 65.0, 99.0
MAX_CELLS_PER_GROUP = 12.0      # a group never weighs more than this many cells

HYPER_MU = np.array([100.0, np.log(10.0), -0.7, 0.4, 0.5, 0.0])
HYPER_SD = np.array([1.0, 1.2, 1.0, 1.0, 1.0, 1.0])


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def natural(phi: np.ndarray) -> dict[str, np.ndarray]:
    """Unconstrained coordinates -> physical parameters."""
    phi = np.asarray(phi, float)
    return dict(s0=phi[..., 0], L=np.exp(np.clip(phi[..., 1], -5, 8)),
                p=P_LO + (P_HI - P_LO) * _sig(phi[..., 2]),
                SOH_k=K_LO + (K_HI - K_LO) * _sig(phi[..., 3]),
                kappa=np.exp(np.clip(phi[..., 4], -8, 5)),
                r=np.exp(np.clip(phi[..., 5], -4, 4)))


def decay(phi: np.ndarray, n: np.ndarray) -> np.ndarray:
    """SOH (%) for ``phi`` of shape (..., 6) at cycles ``n`` of shape (..., G)."""
    q = {k: v[..., None] for k, v in natural(phi).items()}
    n = np.maximum(np.asarray(n, float), 1.0)
    base = q["s0"] - q["L"] * (n / N_REF) ** q["p"]
    drop = np.maximum(q["s0"] - q["SOH_k"], 0.05)
    nk = N_REF * np.clip((drop / q["L"]), 1e-9, 1e9) ** (1.0 / q["p"])
    tau = q["r"] * nk
    z = np.clip((n - nk) / tau, 0.0, 12.0)
    return np.maximum(base - q["kappa"] * drop / nk * tau * np.expm1(z), -100.0)


def jacobian(phi: np.ndarray, n: np.ndarray, h: float = 1e-4) -> np.ndarray:
    """Central-difference Jacobian d decay / d phi, shape (..., G, 6)."""
    cols = []
    for j in range(DIM):
        e = np.zeros(DIM)
        e[j] = h
        cols.append((decay(phi + e, n) - decay(phi - e, n)) / (2 * h))
    return np.stack(cols, axis=-1)


def fit_map(n: np.ndarray, y: np.ndarray, w: np.ndarray, mu: np.ndarray, cov: np.ndarray,
            sigma: np.ndarray, iters: int = 40,
            starts: tuple[tuple[float, float], ...] = ((0.0, 0.0), (-1.0, 0.0), (0.0, 1.5)),
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched MAP fit under ``N(mu, cov)`` with Laplace covariance.

    Parameters
    ----------
    n, y, w : (K, G) cycles, SOH (%) and 0/1 mask.
    mu : (K, 6) or (6,) prior mean.  cov : (6, 6) prior covariance.  sigma : (K,).
    starts : offsets of (ln L, logit SOH_k) in prior SDs for the restarts.

    Returns
    -------
    phi (K, 6), Laplace covariance (K, 6, 6), masked residual RMSE (K,).
    """
    K = n.shape[0]
    mu = np.broadcast_to(mu, (K, DIM))
    prec = np.linalg.inv(cov)
    sd = np.sqrt(np.diag(cov))
    iv = w / np.asarray(sigma, float)[:, None] ** 2

    def cost(ph: np.ndarray) -> np.ndarray:
        d = ph - mu
        r = y - decay(ph, n)
        return (iv * r * r).sum(1) + np.einsum("ki,ij,kj->k", d, prec, d)

    best, best_c = mu.copy(), np.full(K, np.inf)
    for a, b in starts:
        ph = mu.copy()
        ph[:, 1] += a * sd[1]
        ph[:, 3] += b * sd[3]
        lam, c = np.full(K, 1e-2), cost(ph)
        for _ in range(iters):
            J = jacobian(ph, n)
            H = np.einsum("kgi,kg,kgj->kij", J, iv, J) + prec
            g = np.einsum("kgi,kg->ki", J, iv * (y - decay(ph, n))) - (ph - mu) @ prec
            D = np.einsum("kii->ki", H)
            step = np.linalg.solve(H + lam[:, None, None] * np.eye(DIM) * D[:, None, :],
                                   g[..., None])[..., 0]
            new = ph + np.clip(step, -2, 2)
            cn = cost(new)
            ok = cn < c
            ph = np.where(ok[:, None], new, ph)
            lam = np.clip(np.where(ok, lam * 0.3, lam * 5.0), 1e-9, 1e6)
            if np.all(np.abs(np.where(ok, c - cn, 0.0)) < 1e-6 * (1 + c)) and ok.any():
                c = np.where(ok, cn, c)
                break
            c = np.where(ok, cn, c)
        better = c < best_c
        best, best_c = np.where(better[:, None], ph, best), np.where(better, c, best_c)
    J = jacobian(best, n)
    S = np.linalg.inv(np.einsum("kgi,kg,kgj->kij", J, iv, J) + prec)
    rmse = np.sqrt((w * (y - decay(best, n)) ** 2).sum(1) / np.maximum(w.sum(1), 1))
    return best, 0.5 * (S + S.transpose(0, 2, 1)), rmse


def thin(n: np.ndarray, y: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """At most ``m`` points, evenly spread over the record; padded, with a mask."""
    k = np.unique(np.linspace(0, len(n) - 1, min(m, len(n))).round().astype(int))
    pad = m - len(k)
    return (np.pad(n[k], (0, pad), mode="edge"), np.pad(y[k], (0, pad), mode="edge"),
            np.pad(np.ones(len(k)), (0, pad)))


def stack(cells: list[Cell], m: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin and stack cells into (K, m) arrays."""
    t = [thin(c.n, c.y, m) for c in cells]
    return tuple(np.stack(a) for a in zip(*t))  # type: ignore[return-value]


@dataclass
class HierarchicalPrior:
    """Fitted population. ``provenance`` lists the cells it was calibrated on."""

    mu: np.ndarray
    between: np.ndarray
    within: np.ndarray
    group_mu: dict[str, np.ndarray]
    sigma: float
    rho: float = 0.0            # lag-1 autocorrelation of the decay-law residuals
    provenance: list[str] = field(default_factory=list)

    @property
    def inflation(self) -> float:
        """SD factor that discounts autocorrelated residuals.

        For an AR(1) residual, ``n`` points carry the information of
        ``n (1 - rho) / (1 + rho)`` independent ones.
        """
        return float(np.sqrt((1 + self.rho) / (1 - self.rho)))

    def for_group(self, group: str | None) -> tuple[np.ndarray, np.ndarray]:
        """(mean, covariance) for a new cell of a known group, else of a new one."""
        if group in self.group_mu:
            return self.group_mu[group], self.within
        return self.mu, self.between + self.within

    def sample(self, size: int, rng: np.random.Generator, group: str | None = None) -> np.ndarray:
        m, S = self.for_group(group)
        return rng.multivariate_normal(m, S, size=size, method="cholesky")

    def assert_disjoint(self, cell_ids: list[str]) -> None:
        """Leakage guard: none of these cells calibrated the prior."""
        bad = set(cell_ids) & set(self.provenance)
        if bad:
            raise ValueError(f"leakage: {sorted(bad)[:5]} calibrated this prior")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(
            params=PARAMS, mu=self.mu.tolist(), between=self.between.tolist(),
            within=self.within.tolist(), sigma=self.sigma, rho=self.rho,
            group_mu={k: v.tolist() for k, v in self.group_mu.items()},
            provenance=self.provenance), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "HierarchicalPrior":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(np.array(d["mu"]), np.array(d["between"]), np.array(d["within"]),
                   {k: np.array(v) for k, v in d["group_mu"].items()}, d["sigma"],
                   d["rho"], d["provenance"])


def calibrate(cells: list[Cell], splits: dict[str, str], em_iters: int = 12,
              ) -> tuple[HierarchicalPrior, np.ndarray, np.ndarray, np.ndarray]:
    """Fit the hierarchy by Laplace-EM.

    Every cell must be in the ``calibration`` split, otherwise ``ValueError``.
    Returns the prior and, per cell, the MAP ``phi``, its covariance and the RMSE.
    """
    bad = [c.cell_id for c in cells if splits.get(c.cell_id) != "calibration"]
    if bad:
        raise ValueError(f"leakage: non-calibration cells {bad[:5]}")
    groups = np.array([c.group for c in cells])
    names, gi, count = np.unique(groups, return_inverse=True, return_counts=True)
    weight = np.minimum(1.0, MAX_CELLS_PER_GROUP / count)[gi]
    n, y, w = stack(cells)

    hyper = np.diag(HYPER_SD ** 2)
    mu, B, W = HYPER_MU.copy(), 0.5 * hyper, 0.5 * hyper
    gm = np.tile(mu, (len(names), 1))
    sig = np.full(len(cells), 0.7)
    nu = 4.0                               # prior pseudo-counts on B and W
    for _ in range(em_iters):
        phi, S, rmse = fit_map(n, y, w, gm[gi], W, sig, iters=25)
        sig = np.clip(rmse * np.sqrt(w.sum(1) / np.maximum(w.sum(1) - 4, 1)), 0.15, 5.0)
        Wi, Bi = np.linalg.inv(W), np.linalg.inv(B)
        Vg = np.empty((len(names), DIM, DIM))
        for g in range(len(names)):        # posterior of each group mean
            k = gi == g
            tot = weight[k].sum()
            Vg[g] = np.linalg.inv(tot * Wi + Bi)
            gm[g] = Vg[g] @ (Wi @ (weight[k, None] * phi[k]).sum(0) + Bi @ mu)
        mu = gm.mean(0)
        d = phi - gm[gi]
        W = ((weight[:, None, None] * (np.einsum("ki,kj->kij", d, d) + S)).sum(0)
             + nu * 0.1 * hyper) / (weight.sum() + nu)
        e = gm - mu
        B = ((np.einsum("gi,gj->gij", e, e) + Vg).sum(0) + nu * 0.1 * hyper) / (len(names) + nu)
    phi, S, rmse = fit_map(n, y, w, gm[gi], W, sig)
    r = (y - decay(phi, n)) / sig[:, None]
    ww = w[:, 1:] * w[:, :-1] * weight[:, None]
    rho = float((ww * r[:, 1:] * r[:, :-1]).sum() / (ww * r[:, 1:] ** 2).sum())
    prior = HierarchicalPrior(mu, B, W, {str(k): gm[i].copy() for i, k in enumerate(names)},
                              float(np.median(sig)), float(np.clip(rho, 0.0, 0.95)),
                              sorted(c.cell_id for c in cells))
    return prior, phi, S, rmse


def first_crossing(y: np.ndarray, n: np.ndarray, level: float) -> np.ndarray:
    """First cycle at which each row of ``y`` (B, G) reaches ``level``; inf if never."""
    env = np.minimum.accumulate(np.atleast_2d(y), axis=1)
    hit = env <= level
    j = hit.argmax(1)
    b = np.arange(len(env))
    out = np.where(hit.any(1), n[j], np.inf).astype(float)
    k = hit.any(1) & (j > 0)
    y0, y1 = env[b[k], j[k] - 1], env[b[k], j[k]]
    out[k] = n[j[k] - 1] + (n[j[k]] - n[j[k] - 1]) * (y0 - level) / np.maximum(y0 - y1, 1e-9)
    return out
