# ========================================================================================
# Architecture component the spectral controller. Built by arch.model, not used directly.
# ========================================================================================
#!/usr/bin/env python
"""The controller produces routing weights from vertex, edge, and face features together with the mesh incidence matrices and neighborhood indices."""
import torch
import torch.nn as nn

from mesh_opformer.layers.embedding import NeighborEmbedding
from arch.psd_hodge import PSDHodgeLayer


class HodgeGate(nn.Module):
    """The controller uses two PSD-Hodge layers followed by a vertex readout."""

    def __init__(self, v_in, e_in, f_in, n_experts, d=64, d_hidden=256, h=4, n_layers=2,
                 dropout=0.1, embed_kw=None, readout_hidden=64, activation="gelu", window=64,
                 modes="v", window_e=None):
        super().__init__()
        A = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[activation]
        self.embed = NeighborEmbedding(v_in=v_in, e_in=e_in, f_in=f_in, d_v=d, d_e=d, d_f=d,
                                       **(embed_kw or {}))
        self.hodge = nn.ModuleList([
            PSDHodgeLayer(d_v=d, d_e=d, d_f=d, d_hidden=d_hidden, h=h, dropout=dropout,
                          modes=modes)
            for _ in range(int(n_layers))])
        self.norm = nn.LayerNorm(d)
        self.readout = nn.Sequential(nn.Linear(d, readout_hidden), A(),
                                     nn.Linear(readout_hidden, int(n_experts)))
        # The controller uses the configured vertex and edge list lengths.
        self.window = int(window)
        # The edge support is ~3x as long as the vertex support, and modes with "e"/"f" run stars
        # over it, `window_e` truncates it independently so the edge operators stay affordable.
        self.window_e = int(window_e) if window_e is not None else int(window)
        self.modes = str(modes)

    def forward(self, x_v, x_e, x_f, d_0, d_1, v_idx, e_idx, f_idx, mask=None):
        xv, xe, xf = self.embed(x_v, x_e, x_f, d_0, d_1)
        w = self.window
        vi = v_idx[..., :w] if v_idx is not None and v_idx.shape[-1] > w else v_idx
        we = self.window_e
        ei = e_idx[..., :we] if e_idx is not None and e_idx.shape[-1] > we else e_idx
        for lyr in self.hodge:
            xv, xe, xf = lyr(xv, xe, xf, d_0, d_1, vi, ei, f_idx, mask)
        return self.readout(self.norm(xv))                     # (B, N, K) logits
