"""双图模型：键图 transformer + 原子图 transformer + 双向 cross-attention。

几何特征化与 DeMol 的本质区别：不进坐标距离编码，进内坐标（键长 RBF +
键角 θ Fourier 偏置）；τ 是唯一状态，修正是 τ 空间加法。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TauNetConfig
from .geom import geom_feats, shuffle_tau, tau_add, th_fourier


class RBF(nn.Module):
    """键长高斯基编码。"""

    def __init__(self, n_rbf: int, d_min: float, d_max: float):
        super().__init__()
        self.register_buffer("centers", torch.linspace(d_min, d_max, n_rbf))
        self.gamma = (n_rbf / max(d_max - d_min, 1e-6)) ** 2

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.gamma * (d.unsqueeze(-1) - self.centers.view(1, -1)) ** 2)


class SelfAttention(nn.Module):
    """pre-LN 多头自注意力，可加性标量偏置（Graphormer 式）+ key padding。"""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.dk = dim // heads
        self.ln = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, bias: torch.Tensor,
                key_pad: torch.Tensor) -> torch.Tensor:
        b, xlen, d = x.shape
        h = self.ln(x)
        qkv = self.qkv(h).view(b, xlen, 3, self.heads, self.dk).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]           # (B,H,X,dk)
        attn = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        attn = attn + bias.unsqueeze(1).to(attn.dtype)
        if key_pad is not None:
            attn = attn.masked_fill(key_pad[:, None, None, :], float("-inf"))
        attn = F.softmax(attn, dim=-1)
        o = (attn @ v).transpose(1, 2).reshape(b, xlen, d)
        return x + self.drop(self.out(o))


class CrossAttention(nn.Module):
    """pre-LN 交叉注意力（q 读 kv），可加性偏置 + kv padding。"""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.dk = dim // heads
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, xq: torch.Tensor, xkv: torch.Tensor, bias: torch.Tensor,
                kv_pad: torch.Tensor) -> torch.Tensor:
        b, nq, d = xq.shape
        nk = xkv.shape[1]
        hq = self.ln_q(xq)
        hkv = self.ln_kv(xkv)
        q = self.q(hq).view(b, nq, self.heads, self.dk).transpose(1, 2)
        kv = self.kv(hkv).view(b, nk, 2, self.heads, self.dk).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]                        # (B,H,NK,dk)
        attn = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        attn = attn + bias.unsqueeze(1).to(attn.dtype)
        if kv_pad is not None:
            attn = attn.masked_fill(kv_pad[:, None, None, :], float("-inf"))
        attn = F.softmax(attn, dim=-1)
        o = (attn @ v).transpose(1, 2).reshape(b, nq, d)
        return xq + self.drop(self.out(o))


class Block(nn.Module):
    """注意力 + FFN 残差块。"""

    def __init__(self, dim: int, heads: int, ffn_mult: int, dropout: float):
        super().__init__()
        self.attn = SelfAttention(dim, heads, dropout)
        self.ln_ff = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_mult * dim), nn.GELU(),
            nn.Linear(ffn_mult * dim, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, bias: torch.Tensor,
                key_pad: torch.Tensor) -> torch.Tensor:
        x = self.attn(x, bias, key_pad)
        return x + self.drop(self.ffn(self.ln_ff(x)))


class TauNet(nn.Module):
    """双图骨干 + 闭环 τ 更新。状态只有 τ，更新只有加法。"""

    def __init__(self, cfg: TauNetConfig | None = None):
        super().__init__()
        self.cfg = cfg or TauNetConfig()
        c = self.cfg
        d = c.dim

        # ---- 键图节点 ----
        self.bond_emb = nn.Embedding(c.n_bond_types, d, padding_idx=0)
        self.rbf = RBF(c.n_rbf, c.rbf_min, c.rbf_max)
        self.r_proj = nn.Linear(c.n_rbf, d)
        self.tau_proj = nn.Linear(3, d)            # [cosτ, sinτ, is_rot]
        # 端点原子特征：两端点共用一张嵌入表（求和天然端点顺序不变）
        self.end_atom_emb = nn.Embedding(c.n_atom_types, d)
        # 键图偏置：θ Fourier + 线图 SPD + 自环
        self.th_bias = nn.Linear(2 * c.n_th_fourier, 1)
        self.spd_emb = nn.Embedding(c.spd_cap + 1, 1)
        self.self_bias = nn.Parameter(torch.zeros(1))

        # ---- 原子图节点 ----
        self.atom_emb = nn.Embedding(c.n_atom_types, d)
        self.spd_atom_emb = nn.Embedding(c.spd_cap + 1, 1)
        self.atom_self_bias = nn.Parameter(torch.zeros(1))

        # ---- 层 ----
        self.blocks = nn.ModuleList([
            Block(d, c.n_heads, c.ffn_mult, c.dropout) for _ in range(c.n_layers)
        ])
        self.atom_blocks = nn.ModuleList([
            Block(d, c.n_heads, c.ffn_mult, c.dropout) for _ in range(c.n_layers)
        ])
        self.cross_bond_reads_atom = nn.ModuleList([   # 键读原子
            CrossAttention(d, c.n_heads, c.dropout) for _ in range(c.n_layers)
        ])
        self.cross_atom_reads_bond = nn.ModuleList([   # 原子读键
            CrossAttention(d, c.n_heads, c.dropout) for _ in range(c.n_layers)
        ])
        self.inc_emb = nn.Embedding(2, 1)              # 键-原子关联偏置

        self.final_ln = nn.LayerNorm(d)
        # Δτ 头：读 [中心键 h, 两侧键 h, 当前 τ]；zero-init 起步恒等
        self.head_dtau = nn.Sequential(
            nn.Linear(3 * d + 2, d), nn.GELU(), nn.Linear(d, 1),
        )
        nn.init.zeros_(self.head_dtau[-1].weight)
        nn.init.zeros_(self.head_dtau[-1].bias)
        self.head_gap = nn.Linear(d, 1)                # 键节点 masked 均值池化后单线性
        # gap 标准化（训练前由数据统计填入）
        self.register_buffer("gap_mean", torch.zeros(1))
        self.register_buffer("gap_std", torch.ones(1))

    # ---- 特征 ----
    def _bond_tau_feat(self, tau_cs: torch.Tensor, batch: dict) -> torch.Tensor:
        """quad 的 τ 落到中心键节点：bt[b, quad_bond] = [cosτ, sinτ, 1]。"""
        b, m = batch["bond_mask"].shape
        bt = torch.zeros(b, m, 3, device=tau_cs.device, dtype=tau_cs.dtype)
        qb = batch["quad_bond"]
        valid = batch["quad_mask"] & (qb >= 0)
        src = torch.cat([tau_cs, valid.unsqueeze(-1).to(tau_cs.dtype)], dim=-1)
        flat_idx = qb.clamp(min=0) + torch.arange(
            b, device=tau_cs.device).view(-1, 1) * m
        bt.view(-1, 3)[flat_idx[valid]] = src[valid]
        return bt

    def _bond_bias(self, feats: dict, batch: dict) -> torch.Tensor:
        cos_th = feats["cos_th"]
        b, m = cos_th.shape[:2]
        bias = self.th_bias(th_fourier(cos_th, self.cfg.n_th_fourier)).squeeze(-1)
        spd = batch["spd_line"].clamp(min=0, max=self.cfg.spd_cap)
        bias = bias + self.spd_emb(spd).squeeze(-1)
        eye = torch.eye(m, device=cos_th.device, dtype=torch.bool).unsqueeze(0)
        return bias + eye.to(bias.dtype) * self.self_bias

    def _atom_bias(self, batch: dict) -> torch.Tensor:
        n = batch["atom_mask"].shape[1]
        bias = self.spd_atom_emb(
            batch["spd_atom"].clamp(min=0, max=self.cfg.spd_cap)).squeeze(-1)
        eye = torch.eye(n, device=bias.device, dtype=torch.bool).unsqueeze(0)
        return bias + eye.to(bias.dtype) * self.atom_self_bias

    def encode(self, feats: dict, tau_cs: torch.Tensor, batch: dict) -> torch.Tensor:
        """双图前向，返回键节点表示（gap/Δτ 头只读键图，口径与单图版一致）。"""
        c = self.cfg
        h = (self.bond_emb(batch["bond_class"].clamp(0, c.n_bond_types - 1))
             + self.r_proj(self.rbf(feats["bond_len"]))
             + self.tau_proj(self._bond_tau_feat(tau_cs, batch)))
        bz = batch["bond_z"].clamp(0, c.n_atom_types - 1)
        h = h + self.end_atom_emb(bz[..., 0]) + self.end_atom_emb(bz[..., 1])
        bias_b = self._bond_bias(feats, batch)
        key_pad = ~batch["bond_mask"]

        ha = self.atom_emb(batch["atom_z"].clamp(0, c.n_atom_types - 1))
        bias_a = self._atom_bias(batch)
        atom_pad = ~batch["atom_mask"]
        # 键-原子关联 (B,M,N)：键 t 以原子 i 为端点
        n = ha.shape[1]
        ar_n = torch.arange(n, device=ha.device)
        inc = ((batch["bond_idx"][..., 0:1] == ar_n)
               | (batch["bond_idx"][..., 1:2] == ar_n)).long()
        cbias = self.inc_emb(inc).squeeze(-1)              # (B,M,N)

        for l in range(c.n_layers):
            h = self.blocks[l](h, bias_b, key_pad)
            ha = self.atom_blocks[l](ha, bias_a, atom_pad)
            h = self.cross_bond_reads_atom[l](h, ha, cbias, atom_pad)
            ha = self.cross_atom_reads_bond[l](ha, h, cbias.transpose(1, 2), key_pad)
        return self.final_ln(h) * batch["bond_mask"].unsqueeze(-1).to(h.dtype)

    def dtau_head(self, h: torch.Tensor, tau_cs: torch.Tensor,
                  batch: dict) -> torch.Tensor:
        ar = torch.arange(h.shape[0], device=h.device).unsqueeze(1)
        qb = batch["quad_bond"].clamp(min=0)
        qs = batch["quad_side"].clamp(min=0)
        feat = torch.cat([h[ar, qb], h[ar, qs[..., 0]], h[ar, qs[..., 1]], tau_cs],
                         dim=-1)
        dt = torch.tanh(self.head_dtau(feat)).squeeze(-1) * self.cfg.max_dtau
        return dt * batch["quad_mask"].to(dt.dtype)

    def gap_head(self, h: torch.Tensor, batch: dict) -> torch.Tensor:
        m = batch["bond_mask"].unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.head_gap(pooled).squeeze(-1) * self.gap_std + self.gap_mean

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        rounds: int | None = None,
        geom_pos: torch.Tensor | None = None,
        tau0: torch.Tensor | None = None,
        shuffle: bool = False,
        detach_inter: bool = False,
    ) -> dict[str, torch.Tensor]:
        """闭环前向：R 轮 (encode → Δτ → τ 加法)，末轮状态出 gap。

        rounds=0 = T0 纯表示臂。geom_pos/tau0 供 DFT oracle 臂与课程输入。
        """
        c = self.cfg
        r = c.rounds if rounds is None else rounds
        pos = batch["pos"] if geom_pos is None else geom_pos
        feats = geom_feats(pos, batch["bond_idx"],
                           batch["line_shared"], batch["bond_mask"])
        tau = batch["tau_cs"] if tau0 is None else tau0
        if shuffle:
            tau = shuffle_tau(tau, batch["quad_mask"])
        dt_cum = torch.zeros_like(batch["dtau_target"])
        for t in range(r):
            h = self.encode(feats, tau, batch)
            dt = self.dtau_head(h, tau, batch)
            dt_cum = dt_cum + dt
            tau = tau_add(tau, dt)
            if detach_inter and t < r - 1:
                tau = tau.detach()
        tau_final = tau.detach() if c.detach_dtau_gap else tau
        h = self.encode(feats, tau_final, batch)   # 修正后几何上的闭环前向
        return {"gap": self.gap_head(h, batch), "dtau_cum": dt_cum}
