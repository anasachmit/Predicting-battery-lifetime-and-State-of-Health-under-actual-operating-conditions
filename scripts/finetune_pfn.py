"""Transfer step: teach the pretrained PFN to condition on a cell's own prefix.

    python scripts/finetune_pfn.py --steps 2000      # about 10 min on 8 CPU cores
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RANDOM_SEED, RESULTS                       # noqa: E402
from src.pfn.conditional import finetune, load_weights            # noqa: E402
from src.priors.hierarchical import HierarchicalPrior             # noqa: E402

PRETRAINED = RESULTS / "checkpoints" / "pfn_pretrained.pt"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--init", type=Path, default=PRETRAINED)
    ap.add_argument("--prior", type=Path, default=RESULTS / "priors" / "prior_expanded.json")
    ap.add_argument("--out", type=Path, default=RESULTS / "checkpoints" / "pfn_conditional.pt")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    net = load_weights(a.init)
    t0 = time.time()
    log = finetune(net, HierarchicalPrior.load(a.prior), a.steps, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=net.state_dict()), a.out)
    a.out.with_suffix(".json").write_text(json.dumps(dict(
        steps=a.steps, seed=a.seed, seconds=round(time.time() - t0), log=log), indent=1))
    print(f"saved {a.out} after {time.time() - t0:.0f} s")
