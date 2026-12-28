"""Download the public datasets, verify their checksum and unpack them.

    python scripts/download_data.py                 # small, cleanly licensed sets
    python scripts/download_data.py --only matr tongji   # large ones, on request
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RAW                    # noqa: E402
from src.data.registry import DATASETS        # noqa: E402


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def fetch(key: str) -> None:
    d = DATASETS[key]
    dest = RAW / key
    dest.mkdir(parents=True, exist_ok=True)
    if key == "oxford":
        out = dest / "Oxford_Battery_Degradation_Dataset_1.mat"
    elif d.md5 is None:
        print(f"[{key}] manual step: {d.note} ({d.url})")
        return
    else:
        out = dest / d.url.split("/")[-2]
        if next(dest.rglob("*.pkl"), None):
            print(f"[{key}] already unpacked")
            return
    if not out.exists():
        print(f"[{key}] downloading {d.size_mb:.0f} MB, licence {d.license}", flush=True)
        part = out.with_suffix(".part")
        urllib.request.urlretrieve(d.url, part)
        part.replace(out)
    if d.md5 and md5sum(out) != d.md5:
        raise RuntimeError(f"[{key}] checksum mismatch: delete {out} and retry")
    if out.suffix == ".zip":
        root = (dest / "pkl").resolve()
        with zipfile.ZipFile(out) as z:
            for m in z.infolist():
                if m.filename.endswith(".pkl"):        # flat, no path traversal
                    root.mkdir(exist_ok=True)
                    (root / Path(m.filename).name).write_bytes(z.read(m))
    print(f"[{key}] ready")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="+", choices=sorted(DATASETS))
    for k in ap.parse_args().only or [k for k, d in DATASETS.items() if d.auto]:
        fetch(k)
