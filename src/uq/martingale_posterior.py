r"""Martingale posterior distributions for battery degradation curves.

Framework (Fong, Holmes & Walker, 2023, JRSS-B 85(5)). Uncertainty about a
quantity :math:`\theta(F)` comes from the observations we have *not* seen. Given
:math:`x_{1:n}` and a one-step-ahead predictive :math:`P_n`, repeat ``B`` times

.. math:: x_{i+1} \sim P_i, \quad P_{i+1} = \text{update}(P_i, x_{i+1}),
          \quad i = n, \dots, n+M-1

and return :math:`\theta(P_{n+M})`. If the predictive means form a martingale,
:math:`P_{n+M}` converges and the ``B`` values are draws from the martingale
posterior. For a cell the missing observations are concrete: they are the SOH
values of its *future cycles*.

Three predictive rules are provided. They differ in what is approximated.

============================ ===================== ==============================
rule                         martingale?           approximation
============================ ===================== ==============================
:class:`ParametricRule`      exact in ``phi``      Gaussian predictive of the decay
                                                   law, linearised at each step
:class:`CopulaRule`          exact in ``P(y|x)``   PFN marginals as ``P_n``, Gaussian
                                                   copula update, Gaussian kernel in
                                                   ln(cycle), chosen effective ``n``
:class:`PFNRolloutRule`      **no** (measured by   the network amortises the update;
                             :func:`drift`)        ``M`` = points of the future grid;
                                                   ``phi`` by a MAP refit
============================ ===================== ==============================

All curves are latent SOH in percent. Measurement noise is added by the caller
when scoring against raw measurements.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from scipy.special import ndtr, ndtri

from ..priors.hierarchical import decay, fit_map, first_crossing, jacobian

Functionals = dict[str, np.ndarray]


class PredictiveRule(Protocol):
    """One-step-ahead predictive with an update, vectorised over trajectories."""

    max_steps: int | None      # None: can be iterated forever

    def init(self, B: int, rng: np.random.Generator) -> Any:
        """``B`` identical copies of the state after the observed data."""

    def step(self, state: Any, i: int, rng: np.random.Generator) -> Any:
        """Draw pseudo-observation ``i`` for every trajectory and update."""

    def functionals(self, state: Any) -> Functionals:
        """Quantities of interest, each of shape (B, ...)."""


@dataclass
class MartingalePosterior:
    """Draws at the final horizon plus the path at intermediate horizons."""

    draws: Functionals
    path: dict[int, Functionals] = field(default_factory=dict)


def predictive_resampling(rule: PredictiveRule, B: int, M: int, rng: np.random.Generator,
                          checkpoints: tuple[int, ...] = ()) -> MartingalePosterior:
    """Algorithm 3 of Fong et al.: ``B`` forward trajectories of length ``M``."""
    if B < 2 or M < 1:
        raise ValueError("need B >= 2 and M >= 1")
    if rule.max_steps is not None and M > rule.max_steps:
        raise ValueError(f"this rule supports at most {rule.max_steps} steps")
    state = rule.init(B, rng)
    path = {0: rule.functionals(state)} if checkpoints else {}
    for i in range(M):
        state = rule.step(state, i, rng)
        if i + 1 in checkpoints:
            path[i + 1] = rule.functionals(state)
    return MartingalePosterior(rule.functionals(state), path)


# ------------------------------------------------------------------ rule 1 ---
class ParametricRule:
    r"""Decay law with a Gaussian posterior predictive.

    State ``(phi_i, S_i)``. At a future cycle ``x`` with Jacobian ``J``

    .. math:: y \sim N(f(x;\phi_i),\; J S_i J^T + \sigma^2),\quad
              \phi_{i+1} = \phi_i + K_i (y - f(x;\phi_i)),\quad
              S_{i+1} = (I - K_i J) S_i

    ``E[phi_{i+1} | phi_i] = phi_i`` holds exactly, also for the non-linear law.
    When ``f`` is linear this is Bayesian updating, and the martingale posterior
    equals the conjugate posterior ``N(phi_n, S_n)`` (Doob); see the unit test.
    Design points are drawn uniformly from ``x_future``, with replacement.
    """

    max_steps = None

    def __init__(self, phi: np.ndarray, S: np.ndarray, sigma: float, x_future: np.ndarray,
                 mean_fn=decay, jac_fn=jacobian) -> None:
        self.phi, self.S, self.sigma = np.asarray(phi, float), np.asarray(S, float), float(sigma)
        self.x = np.asarray(x_future, float)
        self.f, self.jac = mean_fn, jac_fn

    def init(self, B: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        return np.tile(self.phi, (B, 1)), np.tile(self.S, (B, 1, 1))

    def step(self, state, i, rng):
        phi, S = state
        x = self.x[rng.integers(len(self.x), size=len(phi))][:, None]
        J = self.jac(phi, x)[:, 0]
        SJ = np.einsum("bij,bj->bi", S, J)
        var = np.einsum("bi,bi->b", J, SJ) + self.sigma ** 2
        innov = np.sqrt(var) * rng.standard_normal(len(phi))      # y - f(x; phi)
        phi = phi + SJ * (innov / var)[:, None]
        S = S - np.einsum("bi,bj->bij", SJ, SJ) / var[:, None, None]
        return phi, S

    def functionals(self, state) -> Functionals:
        phi, S = state
        return dict(phi=phi, curve=self.f(phi, np.broadcast_to(self.x, (len(phi), self.x.size))),
                    remaining_var=np.einsum("bii->b", S))


# ------------------------------------------------------------------ rule 2 ---
def copula_h(u: np.ndarray, v: np.ndarray, rho: float) -> np.ndarray:
    """Conditional Gaussian copula ``H_rho(u, v)`` (Fong et al., eq. 4.5)."""
    return ndtr((ndtri(u) - rho * ndtri(v)) / np.sqrt(1.0 - rho ** 2))


def copula_alpha(i: int) -> float:
    """Weight ``alpha_i = (2 - 1/i) / (i + 1)`` (eq. 4.6)."""
    return (2.0 - 1.0 / i) / (i + 1.0)


class CopulaRule:
    r"""Nonparametric copula update started from a fixed set of marginals.

    ``z_quantile[g]`` holds the SOH quantiles of ``P_n(. | x_g)`` at the normal
    scores ``z_levels``. The update (4.13)-(4.14) only sees
    ``u = P_n(y | x)``, so the state is ``G_i(u | x) = P_i(P_n^{-1}(u) | x)``,
    initialised at ``G_n(u) = u``. Since ``P_i(Y | X) ~ U(0,1)`` for ``Y ~ P_i``,
    only uniforms have to be drawn, as in the paper.

    A trajectory is read out as one curve at a common random level ``w`` for all
    cycles (comonotone coupling): a strong cell stays strong. This coupling is an
    assumption; the marginals at each cycle do not depend on it.
    """

    max_steps = None

    def __init__(self, x_future: np.ndarray, quantiles: np.ndarray, z_levels: np.ndarray,
                 n_obs: int, rho: float = 0.8, rho_x: float = 0.8, n_u: int = 129) -> None:
        self.x = np.asarray(x_future, float)
        self.q, self.zl, self.n, self.rho = np.asarray(quantiles, float), z_levels, int(n_obs), rho
        lx = np.log(self.x)
        s = (lx - lx.mean()) / max(lx.std(), 1e-9)
        a, b = np.meshgrid(s, s, indexing="ij")
        # Gaussian copula density of (Phi(a), Phi(b)): the kernel of eq. (4.14)
        self.kx = np.exp(-(rho_x ** 2 * (a ** 2 + b ** 2) - 2 * rho_x * a * b)
                         / (2 * (1 - rho_x ** 2))) / np.sqrt(1 - rho_x ** 2)
        self.zu = np.linspace(-4.5, 4.5, n_u)
        self.u = ndtr(self.zu)

    def init(self, B, rng):
        G = np.broadcast_to(self.u, (B, self.x.size, self.u.size)).copy()
        return G, rng.random(B)

    def step(self, state, i, rng):
        G, w = state
        B = len(G)
        j = rng.integers(self.x.size, size=B)
        v = np.clip(rng.random(B), 1e-9, 1 - 1e-9)[:, None, None]
        a = copula_alpha(self.n + i + 1)
        k = self.kx[j]
        a = (a * k / (1 - a + a * k))[:, :, None]
        return (1 - a) * G + a * copula_h(np.clip(G, 1e-12, 1 - 1e-12), v, self.rho), w

    def _invert(self, G: np.ndarray, w: np.ndarray) -> np.ndarray:
        """SOH at level ``w`` (B,) of every conditional distribution."""
        w = w[:, None]
        j = np.clip((G < w[..., None]).sum(-1) - 1, 0, self.zu.size - 2)
        g0 = np.take_along_axis(G, j[..., None], -1)[..., 0]
        g1 = np.take_along_axis(G, j[..., None] + 1, -1)[..., 0]
        frac = np.clip((w - g0) / np.maximum(g1 - g0, 1e-15), 0.0, 1.0)
        z = self.zu[j] + frac * (self.zu[1] - self.zu[0])
        return interp_z(z, self.zl, np.broadcast_to(self.q, (*z.shape, self.zl.size)))

    def functionals(self, state) -> Functionals:
        G, w = state
        return dict(curve=self._invert(G, w), median=self._invert(G, np.full(len(G), 0.5)))


def interp_z(z: np.ndarray, z_levels: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Quantile function in normal scores: linear inside, linear (Gaussian) tails.

    ``q`` is (..., L); ``z`` has the leading shape of ``q`` or is a scalar.
    """
    q = np.asarray(q, float)
    z = np.broadcast_to(np.asarray(z, float), q.shape[:-1])
    j = np.clip(np.searchsorted(z_levels, z) - 1, 0, len(z_levels) - 2)
    q0 = np.take_along_axis(q, j[..., None], -1)[..., 0]
    q1 = np.take_along_axis(q, j[..., None] + 1, -1)[..., 0]
    return q0 + (q1 - q0) * (z - z_levels[j]) / (z_levels[j + 1] - z_levels[j])


# ------------------------------------------------------------------ rule 3 ---
class PFNRolloutRule:
    """Autoregressive roll-out of the foundation model over the future cycles.

    Step ``i`` queries the network at the ``i``-th future cycle, draws a latent
    SOH and appends it to the trajectory's own context: the forward pass *is* the
    predictive update. After ``M`` steps the missing part of the life has been
    imputed; ``phi`` is the MAP refit of the decay law on observed + imputed data.
    """

    def __init__(self, net, x_ref: np.ndarray, T: float, C: float, n_obs: np.ndarray,
                 y_obs: np.ndarray, x_future: np.ndarray, prior_mu: np.ndarray,
                 prior_cov: np.ndarray, sigma: float, refit: bool = True) -> None:
        self.net, self.x_ref, self.T, self.C = net, np.asarray(x_ref, np.float32), T, C
        self.n_obs, self.y_obs, self.x = n_obs, y_obs, np.asarray(x_future, float)
        self.mu, self.cov, self.sigma, self.refit = prior_mu, prior_cov, sigma, refit
        self.max_steps = self.x.size

    def init(self, B, rng):
        return np.empty((B, 0))

    def quantiles(self, y_future: np.ndarray, cycles: np.ndarray) -> np.ndarray:
        """Predictive SOH quantiles (B, len(cycles), 7) given imputed values."""
        import torch

        from ..pfn.features import denormalise_soh, normalise
        B, m = y_future.shape
        n = np.concatenate([self.n_obs, self.x[:m]])
        y = np.concatenate([np.tile(self.y_obs, (B, 1)), y_future], 1)
        own = normalise(np.full((B, n.size), self.T), np.full((B, n.size), self.C),
                        np.tile(n, (B, 1)), np.clip(y, 40, 115))
        cyc = np.tile(cycles, (B, 1))
        xq = normalise(np.full(cyc.shape, self.T), np.full(cyc.shape, self.C), cyc)
        ref = np.broadcast_to(self.x_ref, (B, *self.x_ref.shape)).copy()
        with torch.inference_mode():
            q = self.net(torch.from_numpy(ref), torch.from_numpy(xq.astype(np.float32)),
                         torch.from_numpy(own.astype(np.float32)))
        return denormalise_soh(q.numpy().astype(float))

    @property
    def z_levels(self) -> np.ndarray:
        return ndtri(np.asarray(self.net.quantiles))

    def step(self, state, i, rng):
        q = self.quantiles(state if i else np.empty((1, 0)), self.x[i:i + 1])[:, 0]
        B = len(state)
        y = interp_z(rng.standard_normal(B), self.z_levels, np.broadcast_to(q, (B, q.shape[-1])))
        return np.concatenate([state, y[:, None]], 1)

    def functionals(self, state) -> Functionals:
        out: Functionals = {}
        B, m = state.shape
        if m == self.x.size:
            out["curve"] = state
        if self.refit:
            n = np.tile(np.concatenate([self.n_obs, self.x[:m]]), (B, 1))
            y = np.concatenate([np.tile(self.y_obs, (B, 1)), state], 1)
            keep = np.concatenate([np.ones((B, self.n_obs.size)), state > 45.0], 1)  # 40 % floor
            phi, _, _ = fit_map(n, y, keep, self.mu, self.cov, np.full(B, self.sigma), iters=20,
                                starts=((0.0, 0.0),))
            out["phi"] = phi
            out["refit_curve"] = decay(phi, np.broadcast_to(self.x, (B, self.x.size)))
        return out


# ------------------------------------------------------------- functionals ---
def eol_cycles(curve: np.ndarray, x_future: np.ndarray, n0: float, y0: float,
               level: float = 80.0) -> np.ndarray:
    """End-of-life cycle of each curve; ``inf`` when beyond the horizon."""
    n = np.concatenate([[n0], x_future])
    y = np.concatenate([np.full((len(curve), 1), y0), curve], 1)
    return first_crossing(y, n, level)


# ------------------------------------------------------------- diagnostics ---
def mcse(x: np.ndarray, stat, rng: np.random.Generator, reps: int = 200) -> float:
    """Bootstrap Monte Carlo standard error of ``stat`` over the ``B`` draws."""
    x = np.asarray(x)
    return float(np.std([stat(x[rng.integers(len(x), size=len(x))]) for _ in range(reps)], ddof=1))


def stability_in_B(x: np.ndarray, sizes: tuple[int, ...], rng: np.random.Generator,
                   levels: tuple[float, ...] = (0.1, 0.5, 0.9)) -> list[dict]:
    """Quantile estimates and their MCSE when only ``B`` draws are used."""
    x = np.asarray(x)
    return [dict(B=b, level=q, estimate=float(np.quantile(x[:b], q)),
                 mcse=mcse(x[:b], lambda a, q=q: np.quantile(a, q), rng))
            for b in sizes if b <= len(x) for q in levels]


def drift(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Martingale check: z-score of ``mean(end) - start`` over trajectories.

    ``start`` is the common initial value. |z| stays around 1 for a martingale.
    """
    end = np.asarray(end, float)
    return (end.mean(0) - np.asarray(start)) / (end.std(0, ddof=1) / np.sqrt(len(end)) + 1e-12)


__all__ = ["MartingalePosterior", "ParametricRule", "CopulaRule",
           "PFNRolloutRule", "predictive_resampling", "eol_cycles", "mcse", "stability_in_B",
           "drift", "copula_alpha", "copula_h", "interp_z"]
