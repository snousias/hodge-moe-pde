# ========================================================================================
# HELPER for data/dataset.py — the lift functional as a per-vertex weight vector.
# ========================================================================================
#!/usr/bin/env python
"""Per-vertex pressure-integration weights for the lift coefficient.

The mesh geometry and inlet direction define a fixed weight vector w.
The pressure contribution is C_L = w dot p_physical. Non-wall entries have zero weight.
The optional training loss uses these weights after target scaling and standardization."""
import numpy as np


def order_wall_loop(P):
    """Permutation of wall-node indices forming a simple airfoil loop (camber split).
    Copied verbatim from eval_cl_native_* so the training loss integrates the SAME contour the
    evaluation metric does."""
    i_le = int(np.argmin(P[:, 0])); i_te = int(np.argmax(P[:, 0]))
    le = P[i_le]; te = P[i_te]; d = te - le; d = d / (np.linalg.norm(d) + 1e-12)
    nrm = np.array([-d[1], d[0]]); t = (P - le) @ d; s = (P - le) @ nrm
    nbin = 60; edges = np.linspace(t.min(), t.max(), nbin + 1); mid = 0.5 * (edges[:-1] + edges[1:])
    camb = np.full(nbin, np.nan)
    for b in range(nbin):
        m = (t >= edges[b]) & (t <= edges[b + 1])
        if m.any():
            camb[b] = 0.5 * (s[m].min() + s[m].max())
    ok = ~np.isnan(camb); camb_t = np.interp(t, mid[ok], camb[ok])
    up = np.where(s >= camb_t)[0]; lo = np.where(s < camb_t)[0]
    return np.concatenate([up[np.argsort(t[up])], lo[np.argsort(-t[lo])]])


def cl_weights(pos, wall, normals, inlet, n_vert=None):
    """Per-vertex weights w with `C_L = w . p_physical` (w = 0 off the wall).

    pos (N,2), wall (N,) bool/0-1, normals (N,2) wall outward normals, inlet (2,) freestream.
    """
    n_vert = int(n_vert or pos.shape[0])
    w = np.zeros(n_vert, dtype="float64")
    widx = np.flatnonzero(np.asarray(wall).reshape(-1) > 0.5)
    if widx.size < 3:
        return w
    P = pos[widx].astype("float64"); Nw = normals[widx].astype("float64")
    order = order_wall_loop(P)
    q = widx[order]                                  # global ids, in loop order
    P = P[order]; Nw = Nw[order]
    Nw = Nw / (np.linalg.norm(Nw, axis=1, keepdims=True) + 1e-12)

    L = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    N_mid = 0.5 * (Nw + np.roll(Nw, -1, axis=0))
    N_mid = N_mid / (np.linalg.norm(N_mid, axis=1, keepdims=True) + 1e-12)

    v = float(np.linalg.norm(inlet)); aoa = float(np.arctan2(inlet[1], inlet[0]))
    lift_dir = np.array([-np.sin(aoa), np.cos(aoa)])   # basis row 1 the lift direction
    a = 0.5 * L * (N_mid @ lift_dir) / (0.5 * v ** 2)  # per-edge coefficient
    np.add.at(w, q, a + np.roll(a, 1))                 # each node gets its two incident edges
    return w


def cl_weights_zscored(pos, wall, normals, inlet, p_mean, p_std, n_vert=None):
    """Fold the target normalisation in returns (w_prime, b) with `C_L = w' . p_zscored + b`.

    p_mean / p_std are the pressure channel's z-score statistics (on the NON-DIMENSIONAL target,
    which is how the datasets store them), U^2 re-dimensionalises.
    """
    w = cl_weights(pos, wall, normals, inlet, n_vert)
    u2 = float(np.linalg.norm(inlet)) ** 2
    return (w * u2 * float(p_std)).astype("float32"), float(u2 * float(p_mean) * w.sum())
