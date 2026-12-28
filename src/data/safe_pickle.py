"""Restricted unpickler: third-party ``.pkl`` files may only contain plain data.

``pickle.load`` executes arbitrary code. The BatteryLife files only need built-in
containers and numpy arrays, so everything else is refused.
"""
from __future__ import annotations

import pickle
from typing import IO, Any

_NUMPY = {"_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"}


class _DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.split(".")[0] == "numpy" and name in _NUMPY:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def safe_load(fh: IO[bytes]) -> Any:
    """Load a pickle that contains only builtin containers and numpy arrays."""
    return _DataOnlyUnpickler(fh).load()
