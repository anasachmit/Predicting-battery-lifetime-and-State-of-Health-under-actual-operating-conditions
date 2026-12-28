"""Prefix-conditioned BatteryPFN: the transfer step used for uncertainty work.

The pretrained network only learnt to predict a cell from *other* cells. Shown the
target's own early cycles, its 90 % intervals do not shrink, so its predictive
cannot be used for predictive resampling (every pseudo-observation would be
ignored). This module fine-tunes it, still on synthetic data only, to condition on

* 0 to 4 reference cells (0 = cold start on an unseen dataset),
* the target's own prefix, plus latent points further along its trajectory, which
  is exactly the form of context met during an autoregressive roll-out.

Synthetic cells come from :class:`~src.priors.hierarchical.HierarchicalPrior`, i.e.
from calibration cells only. One learnt marker flags the target's own tokens.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..priors.hierarchical import HierarchicalPrior, decay, first_crossing
from .data import SOH_ECH, SOH_MOY, normalise
from .model import BatteryPFN, perte_pinball
from .prior import _x_of

N_REF_PTS, N_OWN, M_GRID = 16, 24, 24
HORIZON, N_MAX = 12.0, 12000.0
SOH_FLOOR = 40.0          # targets are clipped there: deeper values are irrelevant
R_GAS = 8.314e-3


def future_grid(n0: float | np.ndarray, m: int = M_GRID, horizon: float = HORIZON) -> np.ndarray:
    """``m`` geometric cycles in ``(n0, min(horizon * n0, 12000)]``."""
    n0 = np.asarray(n0, float)
    top = np.maximum(np.minimum(horizon * n0, N_MAX), 1.5 * n0)
    return n0[..., None] * (top / n0)[..., None] ** (np.arange(1, m + 1) / m)


class ConditionalPFN(BatteryPFN):
    """BatteryPFN with a marker for the target cell's own observations."""

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.own_marker = nn.Parameter(torch.zeros(self.d_model))

    def forward(self, x_ref: torch.Tensor, x_req: torch.Tensor,
                x_own: torch.Tensor | None = None) -> torch.Tensor:
        """(B, Nr, 4), (B, Nq, 3), (B, No, 4) -> quantiles (B, Nq, 7), normalised SOH."""
        h = [self.enc_ctx(x_ref) + self.marqueur[0]]
        if x_own is not None:
            h.append(self.enc_ctx(x_own) + self.marqueur[0] + self.own_marker)
        h.append(self.enc_req(x_req) + self.marqueur[1])
        z = torch.cat(h, dim=1)
        for b in self.blocs:
            z = b(z)
        raw = self.tete(self.norme(z[:, -x_req.shape[1]:]))
        inc = torch.nn.functional.softplus(raw[..., 1:])
        return torch.cat([raw[..., :1], raw[..., :1] + torch.cumsum(inc, -1)], -1)


# The packaged pretrained weights use English layer names for the same network.
_RENAME = (("token_type", "marqueur"), ("context_encoder", "enc_ctx"), ("query_encoder", "enc_req"),
           ("blocks.", "blocs."), (".norm1.", ".n1."), (".norm2.", ".n2."), (".attn.", ".att."),
           ("norm_out.", "norme."), ("head.", "tete."))


def _canonical(name: str) -> str:
    for a, b in _RENAME:
        name = name.replace(a, b)
    return name


def load_weights(path: Path) -> ConditionalPFN:
    """Load a pretrained BatteryPFN or a fine-tuned ConditionalPFN state dict."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = ConditionalPFN()
    missing, unexpected = net.load_state_dict(
        {_canonical(k): v for k, v in ck["state_dict"].items()}, strict=False)
    if unexpected or set(missing) - {"own_marker"}:
        raise RuntimeError(f"incompatible weights: {missing} {unexpected}")
    return net.eval()


def _temperature_shift(rng: np.random.Generator, labs: int, T: np.ndarray, T0: np.ndarray) -> np.ndarray:
    """ln L(T) - ln L(T0): Arrhenius or hinge, one structure per laboratory."""
    ea = rng.uniform(0, 45, (labs, 1))
    tb = rng.uniform(25, 45, (labs, 1))
    hinge = rng.random((labs, 1)) < 0.5

    def f(t: np.ndarray) -> np.ndarray:
        x = _x_of(t) / 1000.0
        return np.where(hinge, ea / R_GAS * np.maximum(_x_of(tb) / 1000.0 - x, 0), -ea / R_GAS * x)
    return f(T) - f(T0)


def synthetic_batch(prior: HierarchicalPrior, labs: int, rng: np.random.Generator,
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One batch ``(x_ref, x_query, x_own, y_query)`` of synthetic laboratories."""
    k_ref = int(rng.choice([0, 1, 2, 4], p=[0.35, 0.15, 0.2, 0.3]))
    k = k_ref + 1                                   # the last cell is the target
    known = np.stack(list(prior.group_mu.values()))
    centre = np.where(rng.random((labs, 1)) < 0.5, prior.mu, known[rng.integers(len(known), size=labs)])
    scale = np.where(np.all(centre == prior.mu, axis=1), 1.0, 0.4)[:, None]
    mu = centre + scale * rng.multivariate_normal(np.zeros(6), prior.between, labs)
    phi = mu[:, None] + rng.multivariate_normal(np.zeros(6), prior.within, (labs, k))

    T0, C0 = rng.uniform(-5, 60, (labs, 1)), np.exp(rng.uniform(np.log(0.2), np.log(4.5), (labs, 1)))
    varied = rng.random((labs, 1)) < 0.5
    T = np.clip(np.where(varied, T0 + rng.normal(0, 10, (labs, k)), T0), -10, 65)
    C = np.clip(np.where(varied, C0 * np.exp(rng.normal(0, 0.5, (labs, k))), C0), 0.1, 5)
    phi[..., 1] += _temperature_shift(rng, labs, T, T0) + rng.normal(0, 0.3, (labs, 1)) * np.log(C / C0)

    g = np.geomspace(1, N_MAX, 160)
    clean = decay(phi, np.broadcast_to(g, (labs, k, g.size)))
    end = np.minimum(first_crossing(clean.reshape(-1, g.size), g, 60.0), N_MAX).reshape(labs, k)
    amp = rng.uniform(0, 1.5, (labs, k)) * (rng.random((labs, k)) < 0.7)
    coef = rng.normal(size=(labs, k, 3)) / np.arange(1, 4) / np.sqrt(0.5 * (1 + 1 / 4 + 1 / 9))

    def latent(c: slice | int, n: np.ndarray) -> np.ndarray:
        """Decay law plus a smooth model error, zero at n = 0 and frozen at EOL."""
        u = np.minimum(n / end[:, c][..., None], 1.0)
        modes = np.sin((np.arange(3) + 0.5) * np.pi * u[..., None])
        return decay(phi[:, c], n) + amp[:, c][..., None] * (modes * coef[:, c][..., None, :]).sum(-1)

    noise = np.exp(rng.uniform(np.log(0.05), np.log(1.0), (labs, 1)))
    ref = np.zeros((labs, 0, 4), np.float32)
    if k_ref:
        stop = first_crossing(clean[:, :k_ref].reshape(-1, g.size), g, rng.uniform(60, 90))
        stop = np.clip(stop, 20, N_MAX).reshape(labs, k_ref)
        n = 1 + (stop - 1)[..., None] * np.linspace(0, 1, N_REF_PTS)
        y = latent(slice(0, k_ref), n) + rng.normal(size=n.shape) * noise[..., None]
        ref = normalise(np.broadcast_to(T[:, :k_ref, None], n.shape),
                        np.broadcast_to(C[:, :k_ref, None], n.shape), n,
                        np.clip(y, SOH_FLOOR, 115)).reshape(labs, -1, 4)

    level = rng.uniform(85, 99.0, labs)
    env = np.minimum.accumulate(clean[:, -1], axis=1)
    j = (env <= level[:, None]).argmax(1)
    n0 = np.clip(np.where((env <= level[:, None]).any(1), g[j], 1000.0), 10, 6000)
    own_n = 1 + (n0 - 1)[:, None] * np.linspace(0, 1, N_OWN)
    fut = future_grid(n0)
    extra = int(rng.integers(0, M_GRID)) if rng.random() < 0.6 else 0
    y_own = latent(-1, own_n) + rng.normal(size=own_n.shape) * noise
    y_fut = latent(-1, fut)
    n_all = np.concatenate([own_n, fut[:, :extra]], 1)
    y_all = np.clip(np.concatenate([y_own, y_fut[:, :extra]], 1), SOH_FLOOR, 115)

    def rep(v: np.ndarray, n: np.ndarray) -> np.ndarray:
        return np.broadcast_to(v[:, -1:], n.shape)
    own = normalise(rep(T, n_all), rep(C, n_all), n_all, y_all)
    q = fut[:, extra:]
    return (ref.astype(np.float32), normalise(rep(T, q), rep(C, q), q).astype(np.float32),
            own.astype(np.float32),
            ((np.clip(y_fut[:, extra:], SOH_FLOOR, 115) - SOH_MOY) / SOH_ECH).astype(np.float32))


def finetune(net: ConditionalPFN, prior: HierarchicalPrior, steps: int, seed: int,
             batch: int = 64, lr: float = 3e-4, log_every: int = 100) -> list[dict]:
    """Fine-tune in place with the pinball loss; returns the training log."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    log, hist = [], []
    net.train()
    for s in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr * min(1, (s + 1) / 50) * (0.03 + 0.97 * 0.5 * (1 + np.cos(np.pi * s / steps)))
        ref, xq, own, yq = (torch.from_numpy(a) for a in synthetic_batch(prior, batch, rng))
        loss = perte_pinball(net(ref, xq, own), yq, net.quantiles)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        hist.append(float(loss.detach()))
        if (s + 1) % log_every == 0:
            log.append(dict(step=s + 1, loss=float(np.mean(hist[-log_every:]))))
            print(log[-1], flush=True)
    net.eval()
    return log
