"""Scores, tasks and the network interface, end to end on synthetic cells."""
import numpy as np
import pytest

from src.priors.hierarchical import decay, HYPER_MU
from src.uq.scoring import crps, nll_kde, score_samples


def test_crps_and_nll_match_the_gaussian_closed_form():
    s = np.random.default_rng(0).standard_normal((20000, 1))
    y = np.array([0.7])
    # CRPS of N(0,1): y(2F(y)-1) + 2f(y) - 1/sqrt(pi)
    assert crps(s, y)[0] == pytest.approx(0.7 * (2 * 0.758036 - 1) + 2 * 0.312254 - 0.564190, abs=0.01)
    assert nll_kde(s, y, floor=0.01)[0] == pytest.approx(0.5 * 0.49 + 0.918939, abs=0.03)


def test_calibrated_samples_cover():
    rng = np.random.default_rng(0)
    sc = score_samples(rng.standard_normal((400, 3000)), rng.standard_normal(3000))
    for lev in (0.5, 0.8, 0.9):
        assert sc[f"hit_{lev:.2f}"].mean() == pytest.approx(lev, abs=0.03)


def test_end_to_end_smoke():
    """data -> prior -> network -> every UQ method -> scores, without any download."""
    pytest.importorskip("torch")
    from scripts.smoke_test import run
    table = run(steps=2, B=12)
    assert set(table.method) == {"mp_parametric", "mp_copula", "mp_pfn", "pfn_direct", "bootstrap",
                                 "conformal"}
    assert np.isfinite(table.crps).all()


def test_task_hides_the_future():
    from src.data.schema import Cell
    from src.uq.forecast import make_task
    n = np.arange(1.0, 2001, 5)
    c = Cell("t", "snl", "LFP", 25.0, 1.0, n, decay(HYPER_MU[None], n[None])[0])
    peer = Cell("p", "snl", "LFP", 25.0, 1.0, n, c.y)
    t = make_task(c, [peer])
    assert t.prefix.n.max() == t.n0 < t.n_eval.min()
    assert [r.cell_id for r in t.refs] == ["p"]
    assert make_task(Cell("u", "oxford", "LCO", 40.0, 1.0, n, c.y), [peer]).group is None
