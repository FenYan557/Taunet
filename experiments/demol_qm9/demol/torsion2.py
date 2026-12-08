# TorsionGNN v2: stronger standalone torsion-correction model.
#
# Differences vs v1 (demol/torsion.py):
#   - RBF distance encoding in messages (v1 used raw d^2)
#   - deeper (default 6 layers) and wider (default dim 128), still < 1M params
#   - same per-round interface as v1; iteration (2 rounds, shared weights)
#     is driven by the training/eval script via apply_torsions
#
# Per user decision: G is trained STANDALONE (no coupling with LoRA); the
# analytic rotation operator keeps inference at millisecond cost.

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RBF(nn.Module):
    def __init__(self, n_rbf: int = 16, cutoff: float = 5.0):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, cutoff, n_rbf))
        self.gamma = (n_rbf / cutoff) ** 2

    def forward(self, d):  # d (E,1) -> (E,n_rbf)
        return torch.exp(-self.gamma * (d - self.centers.view(1, -1)).square())


class MPLayer2(nn.Module):
    def __init__(self, dim: int, n_rbf: int = 16):
        super().__init__()
        self.rbf = RBF(n_rbf)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * dim + n_rbf, dim), nn.SiLU(),
            nn.Linear(dim, dim), nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, pos_flat, src, dst, inv_deg):
        d = (pos_flat[src] - pos_flat[dst]).norm(dim=-1, keepdim=True)
        m = self.edge_mlp(torch.cat([h[src], h[dst], self.rbf(d)], dim=-1))
        agg = torch.zeros_like(h).index_add_(0, dst, m) * inv_deg
        return self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))


def batch_torsion_cossin(pos: torch.Tensor, quads: torch.Tensor):
    # pos (B,N,3), quads (B,Q,4) -> (cos tau, sin tau) each (B,Q)
    ar = torch.arange(pos.shape[0], device=pos.device)
    p = pos[ar.view(-1, 1, 1), quads]                     # (B,Q,4,3)
    b0 = p[..., 0, :] - p[..., 1, :]
    b1 = p[..., 2, :] - p[..., 1, :]
    b2 = p[..., 3, :] - p[..., 2, :]
    b1n = F.normalize(b1, dim=-1)
    v = b0 - (b0 * b1n).sum(-1, keepdim=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdim=True) * b1n
    x = (v * w).sum(-1)
    y = (torch.cross(b1n, v, dim=-1) * w).sum(-1)
    nrm = (x.square() + y.square()).sqrt().clamp(min=1e-8)
    return x / nrm, y / nrm


class TorsionGNN2(nn.Module):
    def __init__(self, n_elements: int = 64, dim: int = 128, n_layers: int = 6):
        super().__init__()
        self.z_emb = nn.Embedding(n_elements, dim)
        self.layers = nn.ModuleList([MPLayer2(dim) for _ in range(n_layers)])
        self.head = nn.Sequential(
            nn.Linear(4 * dim + 3, dim), nn.SiLU(),
            nn.Linear(dim, dim), nn.SiLU(),
            nn.Linear(dim, 2),
        )
        # zero-init last layer -> identity at start (pred=(0,0) normalized is
        # degenerate, so bias the init toward (1,0) via a learnable shift)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("init_dir", torch.tensor([1.0, 0.0]))

    def forward(self, pos, atom_class, atom_mask, bond_idx, bond_mask,
                quads, quad_mask):
        # quads (B,Q,4) long, quad_mask (B,Q) bool -> (B,Q,2) unit (cos,sin)
        b, n, _ = pos.shape
        device = pos.device
        off = (torch.arange(b, device=device) * n).view(b, 1, 1)
        edges = (bond_idx.long() + off)[bond_mask]
        src = torch.cat([edges[:, 0], edges[:, 1]])
        dst = torch.cat([edges[:, 1], edges[:, 0]])
        deg = torch.zeros(b * n, device=device).index_add_(
            0, dst, torch.ones_like(dst, dtype=torch.float32))
        inv_deg = deg.clamp(min=1.0).reciprocal().unsqueeze(-1)

        h = self.z_emb(atom_class.long().reshape(-1).clamp(0, self.z_emb.num_embeddings - 1))
        pos_flat = pos.reshape(b * n, 3)
        for layer in self.layers:
            h = layer(h, pos_flat, src, dst, inv_deg)
        h = h.view(b, n, -1)

        qi, qa, qb, ql = quads[..., 0], quads[..., 1], quads[..., 2], quads[..., 3]
        ar = torch.arange(b, device=device).unsqueeze(1)
        # geometric input features only; detach: backward through the 1/nrm
        # normalization is unstable for near-collinear quads (NaN grads)
        pos_g = pos.detach()
        cos_t, sin_t = batch_torsion_cossin(pos_g, quads)
        bond_len = (pos_g[ar, qb] - pos_g[ar, qa]).norm(dim=-1)
        feat = torch.cat([
            h[ar, qi], h[ar, qa], h[ar, qb], h[ar, ql],
            torch.stack([cos_t, sin_t, bond_len], dim=-1),
        ], dim=-1)
        raw = self.head(feat) + self.init_dir                # (B,Q,2)
        out = F.normalize(raw, dim=-1)
        out = out * quad_mask.unsqueeze(-1).float()
        return out
