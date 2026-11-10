# ========================================================================================
# Architecture component the Hodge-Laplacian attention layer used by the controller.
# ========================================================================================
#!/usr/bin/env python
"""The Hodge-Laplacian attention layer used by the controller.

Each layer applies a learned Hodge star to the vertex, edge and face streams, then a
position-wise feedforward network per stream. Which streams a layer updates is set by `modes`.
The face star uses a diagonal form, because no neighbourhoods are considered for mesh faces.

See the paper for the construction and its properties.
"""
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-8


def _gather(x, idx):
    """x (b,h,N,d), idx (N,W) long (−1 pad) → (b,h,N,W,d) via advanced indexing on the N axis."""
    safe = idx.clamp(min=0)                       # (N,W), pad handled by the caller's weight mask
    return x[:, :, safe, :]                        # (b,h,N,W,d)


def sparse_apply(op, z):
    """Apply an incidence operator to per-head values in 32-bit floating point.

    op has shape (b,M,N), z has shape (b,h,N,d), output has shape (b,h,M,d).
    For a single mesh, flatten the head and feature axes for one sparse matrix product."""
    with torch.autocast(z.device.type, enabled=False):
        z = z.float()
        b, h, N, d = z.shape
        op2 = op[0] if op.dim() == 3 else op
        if b == 1 and op2.dim() == 2:                              # batch_size=1 throughout
            flat = z[0].permute(1, 0, 2).reshape(N, h * d)         # (N, h·d)
            y = torch.sparse.mm(op2, flat) if op2.is_sparse else op2 @ flat
            return y.view(-1, h, d).permute(1, 0, 2).unsqueeze(0)
        return torch.stack([torch.bmm(op, z[:, k, ...]) for k in range(h)], dim=1)


def psd_diag_star(x, phi, log_sigma, theta_beta):
    """Apply one diagonal Hodge star — the star for a cell type with no neighbour list.

    Used for the face star, since no neighbourhoods are considered for mesh faces. It scales each
    cell independently, using the same kernel features as the neighbourhood form.
    """
    h, p = x.shape[1], phi.shape[-1]
    eps, pp = log_sigma.new_tensor(_EPS), log_sigma.new_tensor(float(p))   # vef_v2 no Python scalars on
    sigma2 = (F.softplus(log_sigma) + eps) ** 2                  # (h,)    the per-head params (torch 2.14)
    z = (phi ** 2).sum(-1) / (pp * sigma2.view(1, h, 1))         # (b,h,N)
    lam = torch.exp(-z).unsqueeze(-1)                            # (b,h,N,1) ∈ (0,1]
    # Create scalar tensors on the parameter device for autograd compatibility.
    half, one = theta_beta.new_tensor(0.5), theta_beta.new_tensor(1.0)
    beta = half * torch.sigmoid(theta_beta).view(1, h, 1, 1)
    return (one - beta) * x + beta * lam * x


def psd_star(x, phi, idx, log_sigma, theta_beta):
    """Apply one Gaussian Hodge star to values `x` over the neighbour support.

    Falls back to `psd_diag_star` when the support is a single column (self only) — see that
    function.

    x          (b,h,N,d)  values to smooth, on the N cells of one degree.
    phi        (b,h,N,p)  kernel features, query and key tied.
    idx        (N,W)      neighbour indices, −1 padded, self must be included.
    log_sigma  (h,)       per-head log bandwidth.
    theta_beta (h,)       per-head mixing logit.
    """
    b, h, N, d = x.shape
    W = idx.shape[1]
    if W < 2:
        return psd_diag_star(x, phi, log_sigma, theta_beta)
    pad = (idx < 0).view(1, 1, N, W)                              # (1,1,N,W)

    phi_j = _gather(phi, idx)                                     # (b,h,N,W,p)
    sq = ((phi.unsqueeze(3) - phi_j) ** 2).sum(-1)               # (b,h,N,W)  ‖φ_i−φ_j‖²
    eps, two = log_sigma.new_tensor(_EPS), log_sigma.new_tensor(2.0)   # vef_v2 see psd_diag_star
    sigma2 = (F.softplus(log_sigma) + eps) ** 2                  # (h,)
    w = torch.exp(-sq / (two * sigma2.view(1, h, 1, 1)))         # (b,h,N,W)  RBF, in (0,1]
    w = w.masked_fill(pad, 0.0)

    D = w.sum(-1)                                                 # (b,h,N)   row sums (incl self)
    D_j = _gather(D.unsqueeze(-1), idx).squeeze(-1)              # (b,h,N,W)  neighbour degrees
    Shat = w / torch.sqrt(D.unsqueeze(-1) * D_j + eps)          # (b,h,N,W)  D^{-1/2} W D^{-1/2}

    x_j = _gather(x, idx)                                         # (b,h,N,W,d)
    agg = (Shat.unsqueeze(-1) * x_j).sum(3)                      # (b,h,N,d)   Ŝ x

    half, one = theta_beta.new_tensor(0.5), theta_beta.new_tensor(1.0)   # vef_v2 see psd_diag_star
    beta = half * torch.sigmoid(theta_beta).view(1, h, 1, 1)     # (1,h,1,1) ∈ (0,½)
    return (one - beta) * x + beta * agg                         # (1−β)x + βŜx  (SPD star)


class PSDHodgeAttentionVertices(nn.Module):
    """The vertex operator. It reads the vertex and edge feature arrays.

    Mirrors the stock `mesh_attention_v` structure the incidence operators are exact and only the
    stars are learned.
    """
    def __init__(self, d_v, d_e, h=4, p_head=None, dropout=0.1):
        super().__init__()
        assert d_v % h == 0, "d_v must be divisible by heads"
        self.h = h
        self.dh = d_v // h                                        # per-head value dim
        self.p = p_head or self.dh                                # per-head kernel-feature dim
        # tied query=key kernel features (φ), one per stream, plus the vertex value projection.
        self.v_phi = nn.Linear(d_v, h * self.p, bias=False)      # ⋆₀⁻¹ vertex feature
        self.v_phi_inv = nn.Linear(d_v, h * self.p, bias=False)  # separate feature for the inverse star
        self.e_phi = nn.Linear(d_e, h * self.p, bias=False)      # ⋆₁   edge feature
        self.v_V = nn.Linear(d_v, h * self.dh, bias=False)
        self.linear_out = nn.Linear(d_v, d_v)
        # per-head bandwidths σ and mixing β (learnable). σ init ~1 (softplus(0.54)≈1), β init ≈0.30.
        self.e_log_sigma = nn.Parameter(torch.full((h,), 0.5413))
        self.v_log_sigma = nn.Parameter(torch.full((h,), 0.5413))
        self.e_theta_beta = nn.Parameter(torch.full((h,), -0.85))  # initial mixing coefficient
        self.v_theta_beta = nn.Parameter(torch.full((h,), -0.85))
        self.drop = nn.Dropout(dropout)

    def _heads(self, lin, x, dim):
        b, n, _ = x.shape
        return lin(x).view(b, n, self.h, dim).transpose(1, 2)    # (b,h,n,dim)

    def forward(self, x_v, x_e, d_0, v_idx, e_idx):
        h, dh = self.h, self.dh
        # collate adds a batch axis idx is (B,N,W). This project is batch_size=1 throughout, so
        # use the single mesh's (N,W) support for the sparse gather.
        if v_idx.dim() == 3:
            v_idx = v_idx[0]
        if e_idx.dim() == 3:
            e_idx = e_idx[0]
        v_V = self._heads(self.v_V, x_v, dh)                      # (b,h,N_v,dh)
        e_phi = self._heads(self.e_phi, x_e, self.p)             # (b,h,N_e,p)
        v_phi_inv = self._heads(self.v_phi_inv, x_v, self.p)     # (b,h,N_v,p)

        _x = v_V
        # d₀  lift 0-form (vertices) to 1-form (edges) — exact sparse op, fp32.
        _x = sparse_apply(d_0, _x)
        # ⋆₁  learned symmetric-PSD edge star.
        _x = psd_star(_x, e_phi, e_idx, self.e_log_sigma, self.e_theta_beta)
        # d₀ᵀ  co-boundary back to vertices.
        _x = sparse_apply(d_0.transpose(-2, -1), _x)
        # ⋆₀⁻¹  learned symmetric-PSD vertex star (own feature φ').
        _x = psd_star(_x, v_phi_inv, v_idx, self.v_log_sigma, self.v_theta_beta)

        out = _x.transpose(1, 2).contiguous().view(x_v.size(0), x_v.size(1), h * dh)
        return self.linear_out(self.drop(out))


class PSDHodgeAttentionEdges(nn.Module):
    """The edge operator. It reads all three feature arrays.

    Two terms act on the same projected edge values and their outputs are added, the same operator
    sequence the stock `mesh_attention_e` builds. Only the stars differ. Each of the four stars
    carries its own kernel features, bandwidth and mixing logit.
    """
    def __init__(self, d_v, d_e, d_f, h=4, p_head=None, dropout=0.1):
        super().__init__()
        assert d_e % h == 0, "d_e must be divisible by heads"
        self.h = h
        self.dh = d_e // h
        self.p = p_head or self.dh
        self.e_V = nn.Linear(d_e, h * self.dh, bias=False)
        self.e_phi = nn.Linear(d_e, h * self.p, bias=False)        # ⋆₁    (down, first)
        self.v_phi_inv = nn.Linear(d_v, h * self.p, bias=False)    # ⋆₀⁻¹  (down)
        self.f_phi = nn.Linear(d_f, h * self.p, bias=False)        # ⋆₂    (up)
        self.e_phi_inv = nn.Linear(d_e, h * self.p, bias=False)    # ⋆₁⁻¹  (up)
        self.linear_out = nn.Linear(d_e, d_e)
        for nm in ("e", "v", "f", "ei"):
            self.register_parameter(f"{nm}_log_sigma", nn.Parameter(torch.full((h,), 0.5413)))
            self.register_parameter(f"{nm}_theta_beta", nn.Parameter(torch.full((h,), -0.85)))
        self.drop = nn.Dropout(dropout)

    def _heads(self, lin, x, dim):
        b, n, _ = x.shape
        return lin(x).view(b, n, self.h, dim).transpose(1, 2)

    def forward(self, x_v, x_e, x_f, d_0, d_1, v_idx, e_idx, f_idx, mask=None):
        h = self.h
        if v_idx is not None and v_idx.dim() == 3:
            v_idx = v_idx[0]
        if e_idx is not None and e_idx.dim() == 3:
            e_idx = e_idx[0]
        if f_idx is not None and f_idx.dim() == 3:
            f_idx = f_idx[0]

        e_V = self._heads(self.e_V, x_e, self.dh)                     # (b,h,N_e,dh)
        e_phi = self._heads(self.e_phi, x_e, self.p)
        v_phi_inv = self._heads(self.v_phi_inv, x_v, self.p)
        f_phi = self._heads(self.f_phi, x_f, self.p)
        e_phi_inv = self._heads(self.e_phi_inv, x_e, self.p)

        _bmm = sparse_apply                                           # exact sparse lift, fp32

        # DOWN ⋆₁ → d₀ᵀ (edges→vertices) → ⋆₀⁻¹ → d₀ (vertices→edges)
        _y = psd_star(e_V, e_phi, e_idx, self.e_log_sigma, self.e_theta_beta)
        _y = _bmm(d_0.transpose(-2, -1), _y)
        _y = psd_star(_y, v_phi_inv, v_idx, self.v_log_sigma, self.v_theta_beta)
        _y = _bmm(d_0, _y)
        # UP d₁ (edges→faces) → ⋆₂ → d₁ᵀ (faces→edges) → ⋆₁⁻¹
        _x = _bmm(d_1, e_V)
        _x = psd_star(_x, f_phi, f_idx, self.f_log_sigma, self.f_theta_beta)
        _x = _bmm(d_1.transpose(-2, -1), _x)
        _x = psd_star(_x, e_phi_inv, e_idx, self.ei_log_sigma, self.ei_theta_beta)

        out = (_y + _x).transpose(1, 2).contiguous().view(x_e.size(0), x_e.size(1), h * self.dh)
        return self.linear_out(self.drop(out))


class PSDHodgeAttentionFaces(nn.Module):
    """The face operator. It reads the edge and face feature arrays.

    Same sequence as the stock `mesh_attention_f`, with the learned stars substituted.
    """
    def __init__(self, d_e, d_f, h=4, p_head=None, dropout=0.1):
        super().__init__()
        assert d_f % h == 0, "d_f must be divisible by heads"
        self.h = h
        self.dh = d_f // h
        self.p = p_head or self.dh
        self.f_V = nn.Linear(d_f, h * self.dh, bias=False)
        self.f_phi = nn.Linear(d_f, h * self.p, bias=False)        # ⋆₂
        self.e_phi_inv = nn.Linear(d_e, h * self.p, bias=False)    # ⋆₁⁻¹
        self.linear_out = nn.Linear(d_f, d_f)
        self.f_log_sigma = nn.Parameter(torch.full((h,), 0.5413))
        self.e_log_sigma = nn.Parameter(torch.full((h,), 0.5413))
        self.f_theta_beta = nn.Parameter(torch.full((h,), -0.85))
        self.e_theta_beta = nn.Parameter(torch.full((h,), -0.85))
        self.drop = nn.Dropout(dropout)

    def _heads(self, lin, x, dim):
        b, n, _ = x.shape
        return lin(x).view(b, n, self.h, dim).transpose(1, 2)

    def forward(self, x_e, x_f, d_1, e_idx, f_idx, mask=None):
        h = self.h
        if e_idx is not None and e_idx.dim() == 3:
            e_idx = e_idx[0]
        if f_idx is not None and f_idx.dim() == 3:
            f_idx = f_idx[0]
        f_V = self._heads(self.f_V, x_f, self.dh)                     # (b,h,N_f,dh)
        f_phi = self._heads(self.f_phi, x_f, self.p)
        e_phi_inv = self._heads(self.e_phi_inv, x_e, self.p)

        _bmm = sparse_apply

        _y = psd_star(f_V, f_phi, f_idx, self.f_log_sigma, self.f_theta_beta)
        _y = _bmm(d_1.transpose(-2, -1), _y)                          # faces → edges
        _y = psd_star(_y, e_phi_inv, e_idx, self.e_log_sigma, self.e_theta_beta)
        _y = _bmm(d_1, _y)                                            # edges → faces

        out = _y.transpose(1, 2).contiguous().view(x_f.size(0), x_f.size(1), h * self.dh)
        return self.linear_out(self.drop(out))


class PSDHodgeLayer(nn.Module):
    """Transformer layers apply normalization before both the attention and feedforward sublayers.

    modes selects vertex, edge, and face Hodge operators. Each stream also has a feedforward sublayer."""
    def __init__(self, d_v, d_e, d_f, d_hidden, h=4, dropout=0.1, modes="v"):
        super().__init__()
        self.modes = str(modes)
        self.attn = (PSDHodgeAttentionVertices(d_v, d_e, h=h, dropout=dropout)
                     if "v" in self.modes else None)
        self.e_attn = (PSDHodgeAttentionEdges(d_v, d_e, d_f, h=h, dropout=dropout)
                       if "e" in self.modes else None)
        self.f_attn = (PSDHodgeAttentionFaces(d_e, d_f, h=h, dropout=dropout)
                       if "f" in self.modes else None)
        self.n_v1 = nn.LayerNorm(d_v); self.n_e1 = nn.LayerNorm(d_e)
        # The edge and face operators read face features.
        # Face normalization is created when either operator is enabled.
        self.n_f1 = (nn.LayerNorm(d_f)
                     if ("e" in self.modes or "f" in self.modes) else None)
        self.n_v2 = nn.LayerNorm(d_v); self.n_e2 = nn.LayerNorm(d_e); self.n_f2 = nn.LayerNorm(d_f)
        self.v_ff = self._ff(d_v, d_hidden)
        self.e_ff = self._ff(d_e, d_hidden)
        self.f_ff = self._ff(d_f, d_hidden)
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def _ff(d, d_hidden):
        return nn.Sequential(nn.Linear(d, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d))

    def forward(self, x_v, x_e, x_f, d_0, d_1, v_idx, e_idx, f_idx, mask=None):
        # sublayer 1 PSD Hodge attention. All three operators read the SAME pre-update streams —
        # this is how the stock MeshHodgeFormerAttention composes its modes (v/e/f are computed from
        # x_v, x_e, x_f and returned together), so the layer stays a single simultaneous step rather
        # than a v→e→f cascade whose result would depend on stream ordering.
        nv, ne = self.n_v1(x_v), self.n_e1(x_e)
        nf = self.n_f1(x_f) if self.n_f1 is not None else x_f
        if self.attn is not None:
            x_v = x_v + self.drop(self.attn(nv, ne, d_0, v_idx, e_idx))
        if self.e_attn is not None:
            x_e = x_e + self.drop(self.e_attn(nv, ne, nf, d_0, d_1, v_idx, e_idx, f_idx, mask))
        if self.f_attn is not None:
            x_f = x_f + self.drop(self.f_attn(ne, nf, d_1, e_idx, f_idx, mask))
        # sublayer 2 position-wise FFNs.
        x_v = x_v + self.drop(self.v_ff(self.n_v2(x_v)))
        x_e = x_e + self.drop(self.e_ff(self.n_e2(x_e)))
        x_f = x_f + self.drop(self.f_ff(self.n_f2(x_f)))
        return x_v, x_e, x_f
