# ========================================================================================
# Auxiliary target decomposition used during training.
# ========================================================================================
#!/usr/bin/env python
"""During training, the reference fields are decomposed into components at different spatial scales by repeated smoothing with a mesh Laplacian."""
import torch
import torch.nn as nn


class LearnedHodgeAnalyzer(nn.Module):
    """The conductances define two diagonal operators and a Laplacian.

    The reference field is averaged at eight increasing step counts, from two to thirty-two."""

    def __init__(self, e_in, v_in, hidden=64, ladder=(2, 4, 6, 8, 12, 16, 24, 32), learn_mass=False,
                 w_floor=1e-4, activation="gelu"):
        super().__init__()
        A = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[activation]
        self.edge_mlp = nn.Sequential(nn.Linear(e_in, hidden), A(), nn.Linear(hidden, 1))
        self.mass_mlp = (nn.Sequential(nn.Linear(v_in, hidden), A(), nn.Linear(hidden, 1))
                         if learn_mass else None)
        self.ladder = tuple(sorted(int(m) for m in ladder))
        self.w_floor = float(w_floor)

    # ── the operator ──────────────────────────────────────────────────────────────────────
    def stars(self, x_v, x_e, d_0):
        """Edge conductance (B,E,1) and vertex mass (B,N,1).

        The vertex mass is the total conductance of the edges containing each vertex.
        The optional learn_mass setting applies a learned vertex multiplier."""
        w = nn.functional.softplus(self.edge_mlp(x_e)) + self.w_floor
        deg = self._apply_d0T(torch.abs(d_0), w)                 # |d_0|^T w = sum of incident w
        if self.mass_mlp is None:
            a = deg.clamp_min(self.w_floor)
        else:
            a = (deg * nn.functional.softplus(self.mass_mlp(x_v))).clamp_min(self.w_floor)
        return w, a

    @staticmethod
    def _apply_d0(d_0, x):
        """d_0 @ x for a (possibly batched) sparse d_0 of shape (B,E,N) or (E,N)."""
        if d_0.dim() == 3:
            return torch.bmm(d_0, x)
        return torch.matmul(d_0, x)

    @staticmethod
    def _apply_d0T(d_0, x):
        if d_0.dim() == 3:
            return torch.bmm(d_0.transpose(1, 2), x)
        return torch.matmul(d_0.transpose(0, 1), x)

    def laplacian(self, x, w, a, d_0):
        """Apply the analyzer's Laplacian to x."""
        return self._apply_d0T(d_0, w * self._apply_d0(d_0, x)) / a

    def tau(self, w, a, d_0):
        """Smoothing step size 1/2."""
        return torch.as_tensor(0.5, device=w.device, dtype=w.dtype).view(1, 1, 1)

    def lambda_max_estimate(self, w, a, d_0, n_iter=8):
        """Detached power-iteration estimate of the largest eigenvalue for diagnostics."""
        with torch.no_grad():
            v = torch.randn(w.shape[0], d_0.shape[-1], 1, device=w.device, dtype=w.dtype)
            v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
            lam = torch.zeros(w.shape[0], device=w.device, dtype=w.dtype)
            for _ in range(n_iter):
                Lv = self.laplacian(v, w, a, d_0)
                n = Lv.norm(dim=1, keepdim=True).clamp_min(1e-12)
                lam = n.view(-1); v = Lv / n
        return lam

    # ── bands ─────────────────────────────────────────────────────────────────────────────
    def bands(self, y, x_v, x_e, d_0):
        """The reference field is averaged at eight increasing step counts, from two to thirty-two.

        The nine components are the most averaged field, the differences between consecutive averaged
        fields, and the difference between the reference field and the least averaged one.
        Input y has shape (B,N,C), output has shape (B,N,C,M), where M=len(ladder)+1."""
        w, a = self.stars(x_v, x_e, d_0)
        t = self.tau(w, a, d_0)
        lows, cur, done = [], y, 0
        for m in self.ladder:
            for _ in range(m - done):
                cur = cur - t * self.laplacian(cur, w, a, d_0)      # one explicit smoothing step
            done = m
            lows.append(cur)
        out = [lows[-1]]
        for i in range(len(lows) - 2, -1, -1):
            out.append(lows[i] - lows[i + 1])
        out.append(y - lows[0])
        return torch.stack(out, dim=-1)

    # Target-share penalty.
    @staticmethod
    def band_floor_penalty(bands, min_share=None, eps=1e-9):
        """Penalty for components with a small share of the total squared target norm.

        Returns the penalty and mean component shares."""
        e = (bands ** 2).sum(dim=(1, 2))                     # (B,K)
        p = e / e.sum(dim=-1, keepdim=True).clamp_min(eps)
        K = p.shape[-1]
        floor = (0.5 / K) if min_share is None else float(min_share)
        return (torch.relu(floor - p) ** 2).sum(-1).mean(), p.mean(0)

    @staticmethod
    def band_energy_entropy(bands, eps=1e-9):
        """Entropy in nats of component shares of the total squared target norm.

        Returns the mean entropy and mean shares."""
        e = (bands ** 2).sum(dim=(1, 2))                     # (B,K)
        p = e / e.sum(dim=-1, keepdim=True).clamp_min(eps)
        h = -(p.clamp_min(eps) * p.clamp_min(eps).log()).sum(-1)
        return h.mean(), p.mean(0)
