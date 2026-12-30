"""Fixed input scaling, identical at training and inference time."""
from __future__ import annotations

import numpy as np

T_MEAN, T_SCALE = 40.0, 15.0            # temperature, degC
LNC_MEAN, LNC_SCALE = -0.35, 0.35       # ln C-rate
LNN_MEAN, LNN_SCALE = 4.9, 2.1          # ln cycle
SOH_MEAN, SOH_SCALE = 85.0, 15.0        # SOH points


def normalise(T, C, n, soh=None):
    """(T, C-rate, cycle[, SOH]) -> scaled features, stacked on the last axis."""
    z = [(np.asarray(T, np.float32) - T_MEAN) / T_SCALE,
         (np.log(np.asarray(C, np.float32)) - LNC_MEAN) / LNC_SCALE,
         (np.log(np.maximum(np.asarray(n, np.float32), 1.0)) - LNN_MEAN) / LNN_SCALE]
    if soh is not None:
        z.append((np.asarray(soh, np.float32) - SOH_MEAN) / SOH_SCALE)
    return np.stack(z, axis=-1)


def denormalise_soh(z):
    return z * SOH_SCALE + SOH_MEAN
