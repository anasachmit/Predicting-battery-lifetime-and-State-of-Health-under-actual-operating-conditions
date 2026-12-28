"""Schema, causal cleaning, leakage-safe splits, restricted unpickling."""
import io
import pickle

import numpy as np
import pytest

from src.data.registry import DATASETS
from src.data.safe_pickle import safe_load
from src.data.schema import (SCHEMA, Cell, assign_splits, causal_outlier_mask, to_cells, to_schema,
                             validate)


def _cells(k=20, source="snl"):
    n = np.arange(1.0, 50)
    return [Cell(f"{source}{i}", source, "LFP", 25.0, 1.0, n, 100 - 0.1 * n) for i in range(k)]


def test_schema_roundtrip_and_reference():
    df = to_schema("a", np.arange(1, 101), np.linspace(2.0, 1.0, 100), 25, 1, "LFP", "snl")
    validate(df)
    assert list(df.columns) == SCHEMA
    assert df.SOH.iloc[:10].median() == pytest.approx(1.0, abs=0.01)
    c = to_cells(df)[0]
    assert c.y.min() >= 60.0 and c.until(10).n.max() == 10


@pytest.mark.parametrize("col, value", [("SOH", 5.0), ("capacity", np.nan)])
def test_validate_rejects_bad_frames(col, value):
    df = to_schema("a", np.arange(1, 31), np.linspace(2.0, 1.9, 30), 25, 1, "LFP", "snl")
    df.loc[3, col] = value
    with pytest.raises(ValueError):
        validate(df)


def test_cleaning_is_causal():
    """Changing the future must not change which past cycles are kept."""
    q = 2 - 0.001 * np.arange(200)
    q[50] = 0.7
    a = causal_outlier_mask(q)
    q2 = q.copy()
    q2[100:] *= 0.3
    np.testing.assert_array_equal(a[:100], causal_outlier_mask(q2)[:100])
    assert not a[50] and a[:50].all()


def test_sparse_checks_are_not_filtered():
    """One check per 100 cycles: real fade must not be mistaken for outliers."""
    df = to_schema("a", np.arange(0, 3000, 100), np.linspace(2, 1.0, 30), 25, 1, "LFP", "wheeler")
    assert len(df) == 30


def test_splits_are_by_cell_stable_and_ood_is_whole_dataset():
    pool, ood = _cells(20), _cells(8, "oxford")
    s = assign_splits(pool + ood, {"oxford"})
    assert {s[c.cell_id] for c in ood} == {"ood"}
    assert [sum(v == k for v in s.values()) for k in ("calibration", "conformal", "test")] == [10, 4, 6]
    # loading more datasets must not move a cell from test to calibration
    assert {k: v for k, v in s.items() if k.startswith("snl")} == assign_splits(pool, set())


def test_safe_pickle_refuses_code():
    ok = {"q": np.arange(3.0), "x": [1, None, "a"]}
    np.testing.assert_array_equal(safe_load(io.BytesIO(pickle.dumps(ok)))["q"], ok["q"])
    with pytest.raises(pickle.UnpicklingError):
        safe_load(io.BytesIO(pickle.dumps(print)))


def test_registry_is_documented():
    for d in DATASETS.values():
        assert d.license and d.role in {"pool", "ood", "excluded"}


@pytest.mark.parametrize("name, temp, rate", [
    ("MICH_02C_pouch_NMC_-5C_0-100_0.2-0.2C", -5.0, 0.2),      # "02C" is a cell label
    ("SNL_18650_LFP_25C_0-100_0.5-3C_a", 25.0, 3.0),
    ("HNEI_18650_NMC_LCO_25C_0-100_0.5-1.5C_a", 25.0, 1.5)])
def test_conditions_are_parsed_from_file_names(name, temp, rate):
    from src.data.multi import _RATES, _TEMP
    assert float(_TEMP.search(name).group(1)) == temp
    assert float(_RATES.search(name).group(2)) == rate
