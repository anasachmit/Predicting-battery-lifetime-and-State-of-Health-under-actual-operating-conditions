"""Parsers for every supported dataset, all returning the unified schema.

``load(keys)`` parses once and caches one parquet per dataset under
``data/processed/``.
"""
from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA, RAW, WHEELER_MAT
from .registry import DATASETS
from .safe_pickle import safe_load
from .schema import SCHEMA, to_schema, validate

PROCESSED = DATA / "processed"

# "..._-5C_0-100_...": temperature followed by the SOC window. The look-ahead matters:
# in "MICH_02C_pouch_NMC_-5C_0-100_..." the token "02C" is a cell label.
_TEMP = re.compile(r"_(-?\d+)C_(?=\d+-\d+_)")
_RATES = re.compile(r"_([\d.]+)-([\d.]+)C(?:_|\.|$)")
_TONGJI = re.compile(r"CY(\d+)")
_CONST_T = {"matr": 30.0, "calce": 25.0, "rwth": 25.0, "hust": 30.0, "xjtu": 20.0}
_CHEM = {"matr": "LFP", "hust": "LFP", "hnei": "NMC_LCO", "calce": "LCO", "mich": "NMC",
         "mich_exp": "NMC", "ul_pur": "NCA", "calb": "NMC", "rwth": "NMC", "xjtu": "NMC"}


def _capacity_per_cycle(cycles: list[dict], q_nom: float) -> tuple[np.ndarray, np.ndarray]:
    """Discharge capacity of the *ageing* cycles.

    Several protocols interleave slow-rate capacity checks; mixing both rates
    yields a staircase. Only the dominant discharge C-rate is kept.
    """
    n, q, rate = [], [], []
    for c in cycles:
        cap = c.get("discharge_capacity_in_Ah")
        if cap is None or len(cap) == 0:
            continue
        v = np.nanmax(np.asarray(cap, float))
        if not np.isfinite(v) or v <= 0.1 * q_nom:      # failed or empty cycle
            continue
        i = np.asarray(c.get("current_in_A") if c.get("current_in_A") is not None else [], float)
        i = i[i < -1e-3]
        n.append(float(c["cycle_number"]))
        q.append(float(v))
        rate.append(round(float(-np.median(i)) / q_nom, 1) if i.size else -1.0)
    if not n:
        return np.array([]), np.array([])
    r = np.asarray(rate)
    vals, cnt = np.unique(r, return_counts=True)
    keep = np.abs(r - vals[np.argmax(cnt)]) <= 0.11
    return np.asarray(n)[keep], np.asarray(q)[keep]


def parse_batterylife(args: tuple[str, str]) -> pd.DataFrame:
    """One BatteryLife pickle -> unified schema."""
    key, path = args
    with open(path, "rb") as fh:
        d = safe_load(fh)
    name = Path(path).stem
    if key == "mich_exp" and "_50-100_" in name:
        return pd.DataFrame(columns=SCHEMA)
    if key == "tongji":
        m = _TONGJI.search(name)
        temp = float(m.group(1)) if m else np.nan
        chem = {"1": "NCA", "2": "NMC", "3": "NMC_NCA"}.get(name[len("Tongji"):][:1], "unknown")
    elif key == "calb":                                  # CALB_<temperature>_<cell>
        temp, chem = float(name.split("_")[1]), "NMC"
    else:
        m = _TEMP.search(name)
        temp = _CONST_T.get(key, float(m.group(1)) if m else np.nan)
        chem = _CHEM.get(key) or name.split("_")[2]      # SNL_18650_<chem>_...
    m = _RATES.search(name)
    if m:
        c_rate = float(m.group(2))
    elif key == "calb":
        c_rate = 1.0
    else:
        prot = d.get("discharge_protocol") or [{}]
        try:
            c_rate = abs(float(prot[0].get("rate_in_C") or np.nan))
        except (TypeError, ValueError):                 # e.g. "stepcharge"
            c_rate = np.nan
    n, q = _capacity_per_cycle(d["cycle_data"], float(d["nominal_capacity_in_Ah"]))
    return to_schema(str(d.get("cell_id", name)), n, q, temp, c_rate, chem, key)


def _load_batterylife(key: str, workers: int) -> pd.DataFrame:
    files = sorted((RAW / key).rglob("*.pkl"))
    if not files:
        raise FileNotFoundError(f"no .pkl under {RAW / key}")
    with ProcessPoolExecutor(workers) as ex:
        return pd.concat(list(ex.map(parse_batterylife, [(key, str(f)) for f in files])),
                         ignore_index=True)


def _load_oxford(_: int) -> pd.DataFrame:
    """1C characterisation discharge, performed every 100 drive cycles."""
    import scipy.io as sio
    m = sio.loadmat(str(RAW / "oxford" / "Oxford_Battery_Degradation_Dataset_1.mat"),
                    squeeze_me=True, struct_as_record=False)
    out = []
    for k in range(1, 9):
        c = m[f"Cell{k}"]
        n, q = [], []
        for f in c._fieldnames:
            dc = getattr(getattr(c, f), "C1dc", None)
            if dc is not None:
                n.append(float(f[3:]))
                q.append(float(np.ptp(np.asarray(dc.q, float))) / 1000.0)
        # cycle 0 is the fresh cell; shift by one so that ln(cycle) is defined
        out.append(to_schema(f"OXFORD_Cell{k}", np.asarray(n) + 1.0, q, 40.0, 1.0,
                             "LCO_NCO", "oxford"))
    return pd.concat(out, ignore_index=True)


def _load_wheeler(_: int) -> pd.DataFrame:
    """Characterisation points of the Wheeler cells (``extractedData.mat``)."""
    import scipy.io as sio
    out = []
    for c in sio.loadmat(str(WHEELER_MAT), squeeze_me=True, struct_as_record=False)["cell"]:
        # the ageing temperature is only encoded in the original folder names
        folders = {str(f.folder).split("\\")[-1] for f in np.atleast_1d(c.agingfileslist).ravel()}
        temps = sorted({int(m.group(1)) for f in folders if (m := re.search(r"(\d+)degC", f))})
        points = [(np.ravel(np.asarray(k.cycle, float)), np.ravel(np.asarray(k.chargecapacity, float)))
                  for k in np.atleast_1d(c.charac).ravel()]
        n, q = (np.array([p[i][0] if p[i].size else np.nan for p in points]) for i in (0, 1))
        if (np.isfinite(n) & (q > 0)).sum() >= 3:
            out.append(to_schema(f"WHEELER_{c.name}", n, q, float(temps[0]) if len(temps) == 1 else np.nan,
                                 np.nan, "LFP", "wheeler"))
    return pd.concat(out, ignore_index=True)


def available() -> list[str]:
    """Datasets whose raw or processed files are present on this machine."""
    raw = {"wheeler": WHEELER_MAT,
           "oxford": RAW / "oxford" / "Oxford_Battery_Degradation_Dataset_1.mat"}
    return [k for k in DATASETS if (PROCESSED / f"{k}.parquet").exists()
            or (raw[k].exists() if k in raw else any((RAW / k).rglob("*.pkl")))]


def load(keys: list[str] | None = None, workers: int = 4, refresh: bool = False) -> pd.DataFrame:
    """Load datasets in the unified schema (all the available ones by default)."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = []
    for key in keys or available():
        f = PROCESSED / f"{key}.parquet"
        if refresh or not f.exists():
            d = (_load_oxford(workers) if key == "oxford"
                 else _load_wheeler(workers) if key == "wheeler"
                 else _load_batterylife(key, workers))
            validate(d)
            d.to_parquet(f, index=False)
        out.append(pd.read_parquet(f))
    df = pd.concat(out, ignore_index=True)
    validate(df)
    return df


def benchmark_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the datasets that are documented but unusable for forecasting."""
    bad = [k for k, d in DATASETS.items() if d.role == "excluded"]
    return df[~df.dataset_source.isin(bad)]


def ood_sources() -> set[str]:
    """Datasets that never enter any calibration."""
    return {k for k, d in DATASETS.items() if d.role == "ood"}
