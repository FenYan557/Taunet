# Torsion-correction GNN ("TorsionGNN").
#
# Unlike RefineGNN (which regresses per-atom coordinate increments and can only
# learn local geometry), this model predicts a scalar torsion correction
# dTau = (cos, sin) per rotatable bond; a fixed geometric operator
# (apply_torsions) then rotates the whole fragment around the bond axis.
# Local message passing is sufficient because a rotatable-bond torsion is
# decided by the local environment of the bond; the global coordinate change
# comes from the analytic rotation, not from message passing.

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MPLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * dim + 1, dim), nn.SiLU(),
            nn.Linear(dim, dim), nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, h, pos_flat, src, dst, inv_deg):
        rel = pos_flat[src] - pos_flat[dst]
        d2 = rel.square().sum(dim=-1, keepdim=True)
        m = self.edge_mlp(torch.cat([h[src], h[dst], d2], dim=-1))
        agg = torch.zeros_like(h).index_add_(0, dst, m) * inv_deg
        return h + self.node_mlp(torch.cat([h, agg], dim=-1))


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


class TorsionGNN(nn.Module):
    def __init__(self, n_elements: int = 64, dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.z_emb = nn.Embedding(n_elements, dim)
        self.layers = nn.ModuleList([MPLayer(dim) for _ in range(n_layers)])
        self.head = nn.Sequential(
            nn.Linear(4 * dim + 3, dim), nn.SiLU(),
            nn.Linear(dim, dim), nn.SiLU(),
            nn.Linear(dim, 2),
        )

    def forward(self, pos, atom_class, atom_mask, bond_idx, bond_mask,
                quads, quad_mask):
        # quads (B,Q,4) long, quad_mask (B,Q) bool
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
        cos_t, sin_t = batch_torsion_cossin(pos, quads)
        bond_len = (pos[ar, qb] - pos[ar, qa]).norm(dim=-1)
        feat = torch.cat([
            h[ar, qi], h[ar, qa], h[ar, qb], h[ar, ql],
            torch.stack([cos_t, sin_t, bond_len], dim=-1),
        ], dim=-1)
        out = self.head(feat)                              # (B,Q,2)
        out = F.normalize(out, dim=-1)
        out = out * quad_mask.unsqueeze(-1).float()
        return out                                         # (cos dTau, sin dTau)


def apply_torsions(pos, quads, pred, frag_mask, atom_mask, quad_mask):
    """Rotate fragments by predicted dTau. Differentiable w.r.t. pred.

    pos (B,N,3); quads (B,Q,4); pred (B,Q,2) unit (cos,sin);
    frag_mask (B,Q,N) bool: atoms to rotate for each quad (smaller side,
    sign of dTau already folded in at dataset level NOT used -- here we always
    rotate the frag side by +dTau where frag was built from the b side, or the
    a side with negated angle; the dataset stores frag and a sign column).
    """
    b, n, _ = pos.shape
    q_max = quads.shape[1]
    ar = torch.arange(b, device=pos.device)
    cos_d, sin_d = pred[..., 0], pred[..., 1]
    cos_d = torch.where(quad_mask, cos_d, torch.ones_like(cos_d))
    sin_d = torch.where(quad_mask, sin_d, torch.zeros_like(sin_d))
    new = pos
    for q in range(q_max):
        a = quads[:, q, 1]
        bb = quads[:, q, 2]
        pa = new[ar, a]                                    # (B,3)
        pb = new[ar, bb]
        u = F.normalize(pb - pa, dim=-1)
        cos_q = cos_d[:, q].view(b, 1, 1)
        sin_q = sin_d[:, q].view(b, 1, 1)
        p = new - pa.unsqueeze(1)
        up = (u.unsqueeze(1) * p).sum(-1, keepdim=True)
        rot = p * cos_q + torch.cross(u.unsqueeze(1).expand_as(p), p, dim=-1) * sin_q \
            + u.unsqueeze(1) * up * (1.0 - cos_q)
        cand = pa.unsqueeze(1) + rot
        m = (frag_mask[:, q] & atom_mask.bool()).unsqueeze(-1)
        new = torch.where(m, cand, new)
    return new
