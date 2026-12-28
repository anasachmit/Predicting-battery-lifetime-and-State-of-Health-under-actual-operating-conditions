"""Registry of the public datasets this project knows how to fetch and parse.

``role`` drives leakage control:

* ``pool``      cells are split into calibration / conformal / test;
* ``ood``       the *whole dataset* is held out: never used to calibrate anything;
* ``excluded``  parsed and documented, but unusable for SOH forecasting (see ``note``).
"""
from __future__ import annotations

from dataclasses import dataclass

ZENODO = "https://zenodo.org/api/records/19688272/files/{name}.zip/content"


@dataclass(frozen=True)
class Dataset:
    """Provenance and handling of one dataset."""

    key: str
    url: str
    license: str
    role: str
    size_mb: float
    md5: str | None = None
    auto: bool = True          # fetched by default by scripts/download_data.py
    original: bool = False     # used by the first version of the prior
    note: str = ""


def _bl(name: str, md5: str, size: float, role: str, **kw) -> Dataset:
    """A dataset re-packaged by BatteryLife (Tan et al., KDD 2025) on Zenodo."""
    return Dataset(name.lower(), ZENODO.format(name=name), "CC-BY-4.0", role, size, md5, **kw)


DATASETS: dict[str, Dataset] = {d.key: d for d in [
    _bl("SNL", "900a5bb283ffb0b3255da618118510b7", 115.2, "pool", original=True),
    _bl("HNEI", "27d009bbb908f04e90ecd9a145d81b62", 43.1, "pool"),
    _bl("MICH", "cc34ea7ed8edc6419cb30757548ca3da", 120.3, "pool"),
    _bl("MATR", "83a1528858b9e1b7b6886757bb561669", 4864.9, "pool", auto=False,
        note="4.9 GB: fetch explicitly with --only matr"),
    _bl("CALCE", "f0f5f1436bc7182d7d5cda05423de8c7", 88.9, "ood"),
    _bl("MICH_EXP", "e267051a90f0fc02f8e6701b9f3ecc58", 67.6, "ood",
        note="the six 50-100 % DoD cells are dropped: their capacity is clipped"),
    _bl("UL_PUR", "65551018b3d67d96eda724552a0360bd", 6.0, "excluded",
        note="~200 cycles with protocol-induced capacity steps"),
    _bl("CALB", "2b1006e96e0ca42765a732060f964687", 12.7, "excluded",
        note="~100 cycles per cell, almost no fade"),
    _bl("RWTH", "f5a0f039503b882613770ef138eb66f4", 1059.0, "ood", auto=False),
    _bl("HUST", "de6b6d1b0b20616fbb96c72f3231c082", 1393.2, "ood", auto=False),
    _bl("Tongji", "432b52d30d655c4c45c6fc6a414dd443", 1440.0, "ood", auto=False),
    _bl("XJTU", "ec68d223209b9ddac6c7f5592b2463cd", 396.9, "ood", auto=False),
    Dataset("wheeler", "https://doi.org/10.57745/OLBXKT", "CC-BY-4.0", "pool", 0.5,
            auto=False, original=True,
            note="download extractedData.mat by hand into data/raw/wheeler/"),
    Dataset("oxford",
            "https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac"
            "/files/m5ac36a1e2073852e4f1f7dee647909a7", "ODbL-1.0", "ood", 253.8),
    Dataset("target", "", "private (not redistributable)", "ood", 560.0,
            auto=False, note="six 102 Ah LFP cells in data/forfinetune/, optional"),
]}
