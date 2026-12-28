"""Unified schema, causal cleaning and leakage-safe cell splits."""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

SCHEMA = ["cell_id", "cycle", "SOH", "capacity", "temperature", "C_rate",
          "chemistry", "dataset_source"]
SPLITS = ("calibration", "conformal", "test", "ood")

REF_CYCLES = 10        # reference capacity = median over the first 10 cycles
SOH_FAILURE = 0.60     # trajectories are cut at the first crossing of 60 % SOH


@dataclass(frozen=True)
class Cell:
    """One trajectory. ``y`` is SOH in percent of the cell's own initial capacity."""

    cell_id: str
    source: str
    chemistry: str
    T: float
    C: float
    n: np.ndarray
    y: np.ndarray

    @property
    def group(self) -> str:
        """Population to which the cell is exchangeable: dataset x chemistry."""
        return f"{self.source}/{self.chemistry}"

    def until(self, cycle: float) -> "Cell":
        """The cell as known at ``cycle``: later measurements are removed."""
        m = self.n <= cycle
        return Cell(self.cell_id, self.source, self.chemistry, self.T, self.C,
                    self.n[m], self.y[m])


def causal_outlier_mask(q: np.ndarray, window: int = 15, tol: float = 0.10) -> np.ndarray:
    """Keep cycles within ``tol`` of the *trailing* median.

    Only past values are used, so cleaning cycle ``n`` never looks at ``n+1``.
    """
    s = pd.Series(np.asarray(q, float))
    past = s.shift(1).rolling(window, min_periods=3).median()
    return (past.isna() | ((s - past).abs() <= tol * past)).to_numpy()


def to_schema(cell_id: str, cycle, capacity, temperature: float, c_rate: float,
              chemistry: str, source: str) -> pd.DataFrame:
    """Clean one raw trajectory and express it in :data:`SCHEMA`."""
    n, q = np.asarray(cycle, float), np.asarray(capacity, float)
    ok = np.isfinite(n) & np.isfinite(q) & (q > 0)
    n, q = n[ok], q[ok]
    o = np.argsort(n, kind="stable")
    n, q = n[o], q[o]
    if n.size > 3 and np.median(np.diff(n[:20])) < 5:
        # Only for per-cycle records. With one check every ~100 cycles, the fade
        # accumulated over the window is itself larger than the tolerance.
        keep = causal_outlier_mask(q)
        n, q = n[keep], q[keep]
    if n.size == 0:
        return pd.DataFrame(columns=SCHEMA)
    early = q[n <= n[0] + REF_CYCLES]
    return pd.DataFrame({
        "cell_id": cell_id, "cycle": n, "SOH": q / np.median(early), "capacity": q,
        "temperature": float(temperature), "C_rate": float(c_rate),
        "chemistry": chemistry, "dataset_source": source})[SCHEMA]


def validate(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if a frame violates the unified schema."""
    if list(df.columns) != SCHEMA:
        raise ValueError(f"columns {list(df.columns)} != {SCHEMA}")
    if df[["cell_id", "cycle", "SOH", "capacity", "chemistry", "dataset_source"]].isna().any().any():
        raise ValueError("missing values outside temperature / C_rate")
    if df.duplicated(["cell_id", "cycle"]).any():
        raise ValueError("duplicated (cell_id, cycle)")
    if not df.SOH.between(0, 1.6).all():
        raise ValueError("SOH outside (0, 1.6)")
    if df.groupby("cell_id").dataset_source.nunique().max() > 1:
        raise ValueError("a cell belongs to two datasets")


def to_cells(df: pd.DataFrame, min_points: int = 15) -> list[Cell]:
    """Frame -> list of :class:`Cell`, cut at the first crossing of 60 % SOH."""
    out = []
    for cid, g in df.sort_values("cycle").groupby("cell_id", sort=True):
        n, y = g.cycle.to_numpy(float), g.SOH.to_numpy(float) * 100
        dead = np.flatnonzero(y < 100 * SOH_FAILURE)
        if dead.size:
            n, y = n[:dead[0]], y[:dead[0]]
        if n.size < min_points:
            continue
        r = g.iloc[0]
        out.append(Cell(str(cid), r.dataset_source, r.chemistry,
                        float(r.temperature), float(r.C_rate), n, y))
    return out


def cut_at(cell: Cell, level: float) -> Cell:
    """The record as it stood when the trailing 5-point median first fell to ``level`` % SOH."""
    med = np.array([np.median(cell.y[max(0, i - 4):i + 1]) for i in range(len(cell.y))])
    hit = np.flatnonzero(med <= level)
    return cell.until(cell.n[hit[0]]) if hit.size else cell


def assign_splits(cells: list[Cell], ood_sources: set[str], seed: int = 20260101,
                  fractions: tuple[float, float] = (0.5, 0.2)) -> dict[str, str]:
    """Cell-level split, stratified by dataset x chemistry.

    A cell is entirely in one split, so neither its future cycles nor its other
    cycles can leak. Every cell of an ``ood_sources`` dataset is ``"ood"``.
    The permutation of a group does not depend on which other groups are loaded.
    """
    split: dict[str, str] = {}
    for grp in sorted({c.group for c in cells}):
        ids = sorted(c.cell_id for c in cells if c.group == grp)
        if grp.split("/")[0] in ood_sources:
            split.update({i: "ood" for i in ids})
            continue
        rng = np.random.default_rng([seed, zlib.crc32(grp.encode())])
        ids = [ids[i] for i in rng.permutation(len(ids))]
        a = round(fractions[0] * len(ids))
        b = a + round(fractions[1] * len(ids))
        for k, i in enumerate(ids):
            split[i] = "calibration" if k < a else "conformal" if k < b else "test"
    return split
