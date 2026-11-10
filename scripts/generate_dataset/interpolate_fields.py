"""Interpolate simulation fields using linear interpolation and a nearest-neighbour fallback."""
import numpy as np
from scipy.interpolate import griddata


def interpolate_fields(pos, vals, V):
    """vals (N, C) per raw point -> (M, C) at mesh vertices V (linear + nearest fill)."""
    out = griddata(pos, vals, V, method="linear")
    if out.ndim == 1:
        out = out[:, None]
    nan = np.isnan(out).any(axis=1)
    if nan.any():
        fill = griddata(pos, vals, V[nan], method="nearest")
        out[nan] = fill if fill.ndim == 2 else fill[:, None]
    return out.astype("float32")
