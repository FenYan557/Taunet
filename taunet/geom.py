"""几何基元：内坐标、τ 空间运算、构象课程、图距离。

全部运算不依赖坐标之外的化学信息；τ 更新严格不碰坐标（τ 空间精确加法）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


def safe_norm(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """零点可微的 L2 范数（.norm() 在零向量处反向传播出 NaN）。"""
    return x.square().sum(dim).clamp_min(1e-24).sqrt()


def angle_wrap(d: torch.Tensor) -> torch.Tensor:
    """任意弧度角差 wrap 到 (−π, π]。"""
    return torch.atan2(torch.sin(d), torch.cos(d))


def tau_add(cs: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """τ ← τ + delta（cs=(cos,sin) 表示，delta (B,Q) 弧度）。精确角度加法。"""
    c, s = cs[..., 0], cs[..., 1]
    cd, sd = torch.cos(delta), torch.sin(delta)
    return torch.stack([c * cd - s * sd, s * cd + c * sd], dim=-1)


def torsion_cossin(
    pos: torch.Tensor,          # (B,N,3)
    quads: torch.Tensor,        # (B,Q,4) = (a,f,r,d)
) -> tuple[torch.Tensor, torch.Tensor]:
    """二面角 τ 的 (cos, sin)。

    轴向 b1 = r−f（单位化），v/w 为 a−f、d−r 去掉轴向分量后的垂足向量；
    cos τ = v̂·ŵ，sin τ = (b̂1 × v̂)·ŵ。padding 四元组（全同点）输出 0，
    由调用方用 quad_mask 屏蔽。
    """
    ar = torch.arange(pos.shape[0], device=pos.device).view(-1, 1, 1)
    p = pos[ar, quads]                                     # (B,Q,4,3)
    b0 = p[..., 0, :] - p[..., 1, :]
    b1 = p[..., 2, :] - p[..., 1, :]
    b2 = p[..., 3, :] - p[..., 2, :]
    b1n = F.normalize(b1, dim=-1)
    v = b0 - (b0 * b1n).sum(-1, keepdim=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdim=True) * b1n
    x = (v * w).sum(-1)
    y = (torch.cross(b1n, v, dim=-1) * w).sum(-1)
    nrm = (x.square() + y.square()).clamp_min(1e-16).sqrt()
    return x / nrm, y / nrm


def shuffle_tau(
    tau_cs: torch.Tensor,       # (B,Q,2)
    quad_mask: torch.Tensor,    # (B,Q) bool
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """分子内打乱 τ（D 臂：τ 敏感度探测）。无效位置排到末尾，掩码位不动。"""
    if generator is None:
        key = torch.rand(tau_cs.shape[0], tau_cs.shape[1], device=tau_cs.device)
    else:
        key = torch.rand(tau_cs.shape[0], tau_cs.shape[1],
                         generator=generator, device=generator.device)
        key = key.to(tau_cs.device)
    key = key.masked_fill(~quad_mask, 2.0)
    perm = key.argsort(dim=1)
    return tau_cs.gather(1, perm.unsqueeze(-1).expand(-1, -1, 2))


def spd_bfs(n: int, bond_pairs: np.ndarray, cap: int) -> np.ndarray:
    """原子图最短路径距离（BFS），截断到 [0, cap]；不可达 = cap。"""
    adj: list[list[int]] = [[] for _ in range(n)]
    for e in range(bond_pairs.shape[0]):
        i, j = int(bond_pairs[e, 0]), int(bond_pairs[e, 1])
        adj[i].append(j)
        adj[j].append(i)
    spd = np.full((n, n), cap, dtype=np.int16)
    for s in range(n):
        dist = np.full(n, -1, dtype=np.int64)
        dist[s] = 0
        q = [s]
        for u in q:
            du = dist[u] + 1
            if du >= cap:
                continue
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = du
                    q.append(v)
        np.clip(dist, 0, cap, out=dist)
        spd[s] = np.where(dist < 0, cap, dist)
    return spd


def geom_feats(
    pos: torch.Tensor,          # (B,N,3)
    bond_idx: torch.Tensor,     # (B,M,2) long
    line_shared: torch.Tensor,  # (B,M,M) long，共享原子或 −1
    bond_mask: torch.Tensor,    # (B,M) bool
) -> dict[str, torch.Tensor]:
    """静态内坐标特征：键长 (B,M)、cosθ (B,M,M)。

    θ 的对 (a,b) 由 line_shared 给共享原子 s；键 a 的另一端 = sum(bond_idx[a])−s
    （数值恒等式免分支）。非法对（无共享原子 / 自对）置 0。闭环 τ 更新不动
    r/θ（刚体旋转保内坐标），故每 batch 每轮几何只算一次。
    """
    b = bond_idx.shape[0]
    ar = torch.arange(b, device=pos.device).unsqueeze(1)
    bi = bond_idx.clamp(min=0)
    p0 = pos[ar, bi[..., 0]]
    p1 = pos[ar, bi[..., 1]]
    bond_len = safe_norm(p1 - p0) * bond_mask.to(pos.dtype)   # (B,M)

    m = bond_idx.shape[1]
    valid = line_shared >= 0
    eye = torch.eye(m, device=pos.device, dtype=torch.bool).unsqueeze(0)
    valid = valid & ~eye
    sh = line_shared.clamp(min=0)
    bi_sum = bi.sum(-1)                                       # (B,M)
    ar3 = torch.arange(b, device=pos.device).view(b, 1, 1)
    n = pos.shape[1]
    oa = (bi_sum.unsqueeze(2) - sh).clamp(0, n - 1)           # 行键 a 的另一端
    ob = (bi_sum.unsqueeze(1) - sh).clamp(0, n - 1)           # 列键 b 的另一端
    va = F.normalize(pos[ar3, oa] - pos[ar3, sh], dim=-1)
    vb = F.normalize(pos[ar3, ob] - pos[ar3, sh], dim=-1)
    cos_th = (va * vb).sum(-1)
    cos_th = torch.where(valid, cos_th, torch.zeros_like(cos_th))
    return {"bond_len": bond_len, "cos_th": cos_th}


def th_fourier(cos_th: torch.Tensor, n_k: int) -> torch.Tensor:
    """cos θ ∈ [−1,1] -> [cos kθ, sin kθ]_{k=1..n_k}（θ=arccos 截断防 NaN）。"""
    th = torch.arccos(cos_th.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    ks = torch.arange(1, n_k + 1, device=cos_th.device, dtype=th.dtype)
    ks = ks.view(*([1] * th.dim()), -1)
    z = ks * th.unsqueeze(-1)
    return torch.cat([torch.cos(z), torch.sin(z)], dim=-1)


# --------------------------------------------------------------------------
# 构象课程（Uni-Mol+ 语义）
# --------------------------------------------------------------------------
@dataclass
class CurriculumConfig:
    """课程概率与幅度（Uni-Mol+ 官方默认 label_prob=0.8 mid_prob=0.1）。"""

    label_prob: float = 0.8    # DFT+高斯噪声 支
    mid_prob: float = 0.1      # 插值支（其余 = 原始 RDKit）
    noise: float = 1.0         # DFT 支高斯噪声 std（Å）
    mid_lower: float = 0.4     # 插值系数 q ~ U(mid_lower, mid_upper)，q 乘 RDKit 侧
    mid_upper: float = 0.6


def kabsch_align(
    pos: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """把 pos 加权 Kabsch 对齐到 ref：返回 (pos−c_p) @ R + c_ref。请 fp32 调用。"""
    w = mask.unsqueeze(-1).to(pos.dtype)
    n = w.sum(dim=1, keepdim=True).clamp_min(1.0)
    c_p = (pos * w).sum(dim=1, keepdim=True) / n
    c_q = (ref * w).sum(dim=1, keepdim=True) / n
    P = (pos - c_p) * w
    Q = (ref - c_q) * w
    U, _, Vh = torch.linalg.svd(P.transpose(1, 2) @ Q)
    D = torch.eye(3, device=pos.device, dtype=pos.dtype).repeat(U.shape[0], 1, 1)
    D[:, 2, 2] = torch.linalg.det(U @ Vh)
    R = U @ D @ Vh
    return (pos - c_p) @ R + c_q


def sample_curriculum(
    pos_rdkit: torch.Tensor,
    pos_dft: torch.Tensor,
    atom_mask: torch.Tensor,
    cfg: CurriculumConfig,
) -> torch.Tensor:
    """逐分子采样输入构象（Uni-Mol+ 语义），返回零质心 (B,N,3) fp32。

    同一分子的 noisy_DFT 只采一次、label 支与 mid 支共用。请在 autocast
    之外调用（内部有 SVD）。
    """
    b = pos_rdkit.shape[0]
    device, dtype = pos_rdkit.device, pos_rdkit.dtype
    w = atom_mask.unsqueeze(-1).to(dtype)
    noisy_dft = pos_dft + torch.randn(pos_dft.shape, device=device, dtype=dtype) \
        * cfg.noise * w
    u = torch.rand(b, device=device)
    q = torch.rand(b, device=device) * (cfg.mid_upper - cfg.mid_lower) + cfg.mid_lower
    aligned = kabsch_align(pos_rdkit, pos_dft, atom_mask)
    mid = q.view(b, 1, 1) * aligned + (1.0 - q.view(b, 1, 1)) * noisy_dft
    is_label = (u < cfg.label_prob).view(b, 1, 1)
    is_mid = ((u >= cfg.label_prob) & (u < cfg.label_prob + cfg.mid_prob)).view(b, 1, 1)
    out = torch.where(is_label, noisy_dft, torch.where(is_mid, mid, pos_rdkit))
    cen = (out * w).sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (out - cen) * w
