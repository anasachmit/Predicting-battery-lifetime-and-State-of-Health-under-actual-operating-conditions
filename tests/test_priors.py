"""Hierarchical decay prior and the original synthetic-laboratory prior."""
import numpy as np
import pytest

from src.data.schema import Cell
from src.pfn.generate import generate
from src.priors.hierarchical import (HYPER_MU, HierarchicalPrior, calibrate, decay, first_crossing,
                                     fit_map, natural)

N = np.linspace(1, 2500, 60)


def _population(k=16, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(k):
        phi = HYPER_MU + rng.normal(0, [0.2, 0.3, 0.2, 0.3, 0.3, 0.2])
        y = decay(phi[None], N[None])[0] + rng.normal(0, 0.2, N.size)
        out.append(Cell(f"c{i}", "snl", "LFP", 25.0, 1.0, N, y))
    return out


@pytest.fixture(scope="module")
def fitted():
    cells = _population()
    return cells, *calibrate(cells, {c.cell_id: "calibration" for c in cells}, em_iters=6)


def test_decay_is_monotone_and_finite():
    phi = HYPER_MU + np.random.default_rng(0).normal(0, 1, (500, 6))
    y = decay(phi, np.tile(np.geomspace(1, 12000, 200), (500, 1)))
    assert np.isfinite(y).all() and (np.diff(y, axis=1) <= 1e-9).all()


def test_map_fit_recovers_the_curve():
    truth = HYPER_MU + 0.3
    y = decay(truth[None], N[None])
    phi, S, rmse = fit_map(N[None], y, np.ones_like(y), HYPER_MU, np.eye(6), np.array([0.1]))
    assert rmse[0] < 0.1 and np.linalg.eigvalsh(S[0]).min() > 0


def test_calibration_and_sampling(fitted, tmp_path):
    cells, prior, phi, _, rmse = fitted
    assert np.median(rmse) < 0.3
    assert natural(prior.group_mu["snl/LFP"])["L"] == pytest.approx(10.0, rel=0.35)
    draws = prior.sample(500, np.random.default_rng(0))
    assert draws.shape == (500, 6)
    np.testing.assert_array_equal(draws, prior.sample(500, np.random.default_rng(0)))
    prior.save(tmp_path / "p.json")
    np.testing.assert_allclose(HierarchicalPrior.load(tmp_path / "p.json").within, prior.within)


def test_leakage_guards(fitted):
    cells, prior, *_ = fitted
    with pytest.raises(ValueError, match="leakage"):
        calibrate(cells, {c.cell_id: "test" for c in cells})
    with pytest.raises(ValueError, match="leakage"):
        prior.assert_disjoint(["c3"])
    prior.assert_disjoint(["other"])


def test_first_crossing():
    y = np.array([[100, 90, 70.0], [100, 99, 98]])
    np.testing.assert_allclose(first_crossing(y, np.array([1.0, 2, 3]), 80.0), [2.5, np.inf])


def test_original_laboratory_prior_is_reproducible():
    a, b = generate(2, seed=5), generate(2, seed=5)
    assert len(a[0]["trajectoires"]) == 6
    np.testing.assert_array_equal(a[1]["trajectoires"][0]["y"], b[1]["trajectoires"][0]["y"])
