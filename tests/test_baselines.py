"""Classical baselines: no leakage of the future, sensible quantiles."""
import numpy as np
import pytest

from src.baselines import classical as cl
from src.data.schema import Cell
from src.priors.hierarchical import HYPER_MU, decay
from src.uq.forecast import make_task


def _cells(k, seed=0):
    rng, n = np.random.default_rng(seed), np.arange(1.0, 2501, 10)
    out = []
    for i in range(k):
        phi = HYPER_MU + rng.normal(0, [0.1, 0.3, 0.1, 0.2, 0.2, 0.2])
        y = decay(phi[None], n[None])[0] + rng.normal(0, 0.1, n.size)
        m = np.cumsum(y < 60) == 0                       # records stop at 60 % SOH, as in to_cells
        out.append(Cell(f"c{i}", "snl", "LFP", 25.0, 1.0, n[m], y[m]))
    return out


def test_features_only_use_the_prefix():
    c = _cells(1)[0]
    a = make_task(c, [])
    b = make_task(Cell("x", "snl", "LFP", 25.0, 1.0, c.n, np.where(c.n > a.n0, c.y - 7, c.y)), [])
    assert np.array_equal(cl.prefix_features(a.prefix, ["snl/LFP"]), cl.prefix_features(b.prefix, ["snl/LFP"]))


def test_folds_never_split_a_cell():
    cell = np.repeat(np.arange(13), 4)
    masks = cl.folds(cell)
    assert np.sum(masks, 0).tolist() == [1] * cell.size
    assert all(not set(cell[m]) & set(cell[~m]) for m in masks)


def test_power_law_recovers_an_exact_curve():
    n = np.arange(1.0, 401)
    c = Cell("p", "snl", "LFP", 25.0, 1.0, n, 100 - 0.05 * n ** 0.8)
    assert cl.power_law(c, [1000.0])[0] == pytest.approx(100 - 0.05 * 1000 ** 0.8, abs=0.05)


@pytest.mark.parametrize("make", [
    lambda: cl.XGBoostQuantile(threads=1), lambda: cl.XGBoostQuantile(threads=1, trend=True),
    lambda: cl.QuantileForest(threads=1), lambda: cl.RidgeModel(["snl/LFP"]), lambda: cl.CurveFit(cl.power_law)])
def test_models_fit_and_cover(make, monkeypatch):
    pytest.importorskip("xgboost")
    pytest.importorskip("sklearn")
    monkeypatch.setattr(cl.XGBoostQuantile, "grid", dict(max_depth=(3,)))
    monkeypatch.setattr(cl.XGBoostQuantile, "rounds", (50,))
    monkeypatch.setattr(cl.QuantileForest, "grid", dict(min_samples_leaf=(5,)))
    cells = _cells(40)
    m = make().fit(cl.training_set(cells[:25], ["snl/LFP"]))
    hits, err = [], []
    for c in cells[25:]:
        t = make_task(c, [])
        if t is None:
            continue
        s = m.sample(t, 300, np.random.default_rng(0), ["snl/LFP"])
        lo, hi = np.quantile(s, [0.05, 0.95], axis=0)
        hits.append(np.mean((t.y_eval >= lo) & (t.y_eval <= hi)))
        err.append(np.abs(np.median(s, 0) - t.y_eval).mean())
    assert np.mean(hits) > 0.6
    assert np.mean(err) < 12


def test_cut_removes_everything_after_the_level():
    from src.data.schema import cut_at
    c = _cells(1)[0]
    k = cut_at(c, 90.0)
    assert k.n[-1] < c.n[-1] and np.median(k.y[-5:]) <= 90.0 < np.median(k.y[-6:-1])
    assert np.array_equal(k.y, c.y[:len(k.y)])
    assert cut_at(c, 10.0) is c


def test_laws_recover_their_own_curves():
    from src.baselines.classical import LAWS
    from src.data.schema import Cell
    n, far = np.linspace(1, 300, 80), np.array([400.0, 600.0])
    truth = dict(linear=lambda n: 100 - 0.02 * n, power=lambda n: 100 - 0.01 * n ** 1.1,
                 sqrt=lambda n: 100 - 0.4 * np.sqrt(n), sqrt_linear=lambda n: 100 - 0.2 * np.sqrt(n) - 0.01 * n,
                 exponential=lambda n: 100 * np.exp(-3e-4 * n),
                 double_exponential=lambda n: 100 + 3 * np.expm1(-n / 100) - 0.5 * np.expm1(n / 300))
    assert set(truth) == set(LAWS)
    for name, f in truth.items():
        got = LAWS[name](Cell("x", "s", "c", 25.0, 1.0, n, f(n)), far)
        assert np.allclose(got, f(far), atol=0.3), name
