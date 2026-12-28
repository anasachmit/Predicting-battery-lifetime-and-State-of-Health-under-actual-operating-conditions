"""The martingale posterior must be right where the answer is known."""
import numpy as np
import pytest
from scipy.special import ndtri

from src.uq.martingale_posterior import (CopulaRule, ParametricRule, copula_alpha, copula_h, drift,
                                         eol_cycles, interp_z, mcse, predictive_resampling,
                                         stability_in_B)

X = np.linspace(0.1, 1.0, 10)


def _linear_rule(sigma=0.5):
    """Conjugate Bayesian linear regression with 8 observations."""
    rng = np.random.default_rng(1)
    A = np.stack([np.ones(8), rng.uniform(0, 1, 8)], 1)
    y = A @ np.array([1.0, -2.0]) + sigma * rng.standard_normal(8)
    S = np.linalg.inv(A.T @ A / sigma**2 + np.eye(2))
    m = S @ (A.T @ y) / sigma**2
    f = lambda p, x: p[:, :1] + p[:, 1:] * x                                   # noqa: E731
    jac = lambda p, x: np.stack([np.ones_like(x), x], -1)                      # noqa: E731
    return ParametricRule(m, S, sigma, X, f, jac), m, S


def test_parametric_rule_recovers_the_conjugate_posterior():
    rule, m, S = _linear_rule()
    d = predictive_resampling(rule, 4000, 3000, np.random.default_rng(0)).draws
    assert d["phi"].shape == (4000, 2) and d["curve"].shape == (4000, 10)
    assert np.abs(drift(m, d["phi"])).max() < 4
    np.testing.assert_allclose(np.cov(d["phi"].T), S, rtol=0.12)
    assert d["remaining_var"].mean() < 0.02 * np.trace(S)


def test_parametric_rule_credible_intervals_cover():
    """Data simulated from the prior: 80 % intervals must cover about 80 %."""
    rng, hits, sigma = np.random.default_rng(3), [], 0.5
    f = lambda p, x: p[:, :1] + p[:, 1:] * x                                   # noqa: E731
    jac = lambda p, x: np.stack([np.ones_like(x), x], -1)                      # noqa: E731
    for _ in range(200):
        th = rng.standard_normal(2)
        A = np.stack([np.ones(6), rng.uniform(0, 1, 6)], 1)
        y = A @ th + sigma * rng.standard_normal(6)
        S = np.linalg.inv(A.T @ A / sigma**2 + np.eye(2))
        rule = ParametricRule(S @ (A.T @ y) / sigma**2, S, sigma, X, f, jac)
        d = predictive_resampling(rule, 200, 300, rng).draws["phi"]
        lo, hi = np.quantile(d, [0.1, 0.9], axis=0)
        hits.append((th >= lo) & (th <= hi))
    assert abs(np.mean(hits) - 0.8) < 0.07


def test_copula_pieces():
    assert copula_alpha(1) == pytest.approx(0.5)
    u = np.linspace(0.01, 0.99, 25)
    v = (np.arange(4000) + 0.5) / 4000
    # martingale property: E_v[H(u, v)] = u
    np.testing.assert_allclose(copula_h(u[:, None], v, 0.8).mean(1), u, atol=1e-3)


def test_copula_rule_is_a_martingale_and_contracts_with_n():
    zl = ndtri([0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95])
    q = 90 - 10 * X[:, None] + 2.0 * zl
    spread = {}
    for n in (10, 100):
        rule = CopulaRule(X, q, zl, n_obs=n)
        mp = predictive_resampling(rule, 600, 100, np.random.default_rng(0))
        assert mp.draws["curve"].shape == (600, 10)
        # marginal predictive is preserved: N(90 - 10x, 2)
        np.testing.assert_allclose(mp.draws["curve"].mean(0), 90 - 10 * X, atol=0.35)
        np.testing.assert_allclose(mp.draws["curve"].std(0), 2.0, rtol=0.15)
        spread[n] = mp.draws["median"].std(0).mean()
    assert spread[100] < 0.5 * spread[10]      # epistemic part shrinks with data


def test_reproducible_and_validates_input():
    rule, _, _ = _linear_rule()
    a, b = (predictive_resampling(rule, 20, 10, np.random.default_rng(7), (5,)) for _ in range(2))
    np.testing.assert_array_equal(a.draws["phi"], b.draws["phi"])
    assert set(a.path) == {0, 5}
    with pytest.raises(ValueError):
        predictive_resampling(rule, 1, 10, np.random.default_rng(0))


def test_diagnostics_and_eol():
    x = np.random.default_rng(0).standard_normal(1600)
    assert mcse(x, np.mean, np.random.default_rng(1)) == pytest.approx(1 / 40, rel=0.2)
    t = stability_in_B(x, (100, 1600), np.random.default_rng(2))
    assert t[-1]["mcse"] < t[0]["mcse"]
    e = eol_cycles(np.array([[90.0, 70.0], [95.0, 94.0]]), np.array([200.0, 300.0]), 100.0, 95.0)
    assert e[0] == pytest.approx(250.0) and np.isinf(e[1])
    zl = ndtri([0.1, 0.5, 0.9])
    assert interp_z(np.array(2.5), zl, 3 * zl) == pytest.approx(7.5)            # Gaussian tail
