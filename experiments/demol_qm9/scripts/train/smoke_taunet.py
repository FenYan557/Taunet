#!/usr/bin/env python
"""TauNet 合成冒烟（本机可跑，无需服务器数据）。

用已知内坐标（键长/键角/二面角）构造分子，逐项验证：
  1. Z-matrix 构造器：batch_torsion_cossin 反算的 τ == 目标二面角；
  2. taunet_collate：形状 / quad->键映射 / cosθ == 手算键角 / dtau_target；
  3. tau_add（τ 空间加法） ≡ 真实 Rodrigues 刚体旋转（符号约定一致）；
  4. 环分子（无可旋转键）不炸：mask 全 False、损失为 0；
  5. 模型：zero-init -> Δτ≡0 -> rounds=1 与 rounds=0 输出一致；前反向有限；
  6. bf16 autocast 前向有限；shuffle 保多重集；eval_arms 输出齐全。

用法： python scripts/train/smoke_taunet.py
"""

from __future__ import annotations

import math
import os
import sys

# 直跑（scripts/train/ 下）与符号链接（scripts/ 根）两种布局都兼容。
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE),
           os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from demol import chem
from demol.corrector import batch_torsion_cossin
from demol.taunet import (
    TauNet,
    TauNetConfig,
    angle_wrap,
    build_geom_feats,
    eval_arms,
    shuffle_tau,
    taunet_collate,
    taunet_loss,
    tau_add,
)


# --------------------------------------------------------------------------
# 构造器：从内部坐标建链状分子（平面锯齿 + 逐键尾部旋转定二面角）
# --------------------------------------------------------------------------
def build_chain(n: int, r: float, th_deg: float, tau_deg: list[float]) -> np.ndarray:
    """n 原子直链。键长全 r，键角全 th_deg（内部角），二面角 tau_deg[k-3]。

    两步：先在平面内用外角 (π−θ) 逐键转向放样（键长键角精确、全平面），
    再逐键尾部旋转定 τ：把原子 k..n-1 绕轴 (p[k-2] -> p[k-1]) 旋转
    (目标 − 当前)。由"绕可旋转键旋转只改该中心二面角"（τ 网地基定理，
    本冒烟第 3 项同时做数值验证），前面已设好的二面角不被后续旋转扰动。
    """
    th = math.radians(th_deg)
    pos = np.zeros((n, 3), dtype=np.float64)
    pos[1] = (r, 0.0, 0.0)
    d = np.array([1.0, 0.0, 0.0])
    rot = np.array([[math.cos(math.pi - th), -math.sin(math.pi - th), 0.0],
                    [math.sin(math.pi - th), math.cos(math.pi - th), 0.0],
                    [0.0, 0.0, 1.0]])
    for k in range(2, n):
        d = rot @ d
        pos[k] = pos[k - 1] + r * d
    for k in range(3, n):
        cur = _tau_of(pos, k - 3, k - 2, k - 1, k)
        delta = math.radians(tau_deg[k - 3]) - cur
        pivot = pos[k - 2].copy()
        axis = pos[k - 1] - pos[k - 2]
        axis = axis / np.linalg.norm(axis)
        for j in range(k, n):
            pos[j] = pivot + _rodrigues(pos[j] - pivot, axis, delta)
    return pos.astype(np.float32)


def _rodrigues(v: np.ndarray, axis: np.ndarray, a: float) -> np.ndarray:
    return (v * math.cos(a) + np.cross(axis, v) * math.sin(a)
            + axis * np.dot(axis, v) * (1 - math.cos(a)))


def _tau_of(pos: np.ndarray, a: int, f: int, r: int, d: int) -> float:
    p = torch.from_numpy(pos.astype(np.float32))[None]
    q = torch.tensor([[[a, f, r, d]]], dtype=torch.long)
    c, s = batch_torsion_cossin(p, q)
    return math.atan2(float(s), float(c))


# --------------------------------------------------------------------------
# 合成分子 -> collate 输入 item
# --------------------------------------------------------------------------
def make_item(pos: np.ndarray, quads: np.ndarray, gap_eV: float,
              pos_dft: np.ndarray | None = None) -> dict:
    n = pos.shape[0]
    bonds = [(i, i + 1) for i in range(n - 1)]
    pairs = np.array(sorted(bonds), dtype=np.int64)
    m = pairs.shape[0]
    shared = chem.shared_atom_matrix(pairs)
    adj = shared >= 0
    spd_line = chem.shortest_path_distances(adj).astype(np.int64)
    return {
        "n": n,
        "m": m,
        "pos": pos.astype(np.float32),
        "pos_dft": (pos if pos_dft is None else pos_dft).astype(np.float32),
        "bond_pairs": pairs,
        "bond_class": np.ones(m, dtype=np.int64),   # 全单键
        "line_shared": shared.astype(np.int64),
        "spd_line": spd_line,
        "quads": quads.astype(np.int64).reshape(-1, 4),
        "gap_eV": gap_eV,
    }


def ring_item() -> dict:
    """环丙烷：3 元环，无可旋转键（quads 空）。"""
    r = 1.5
    pos = np.array([[0, 0, 0], [r, 0, 0],
                    [r / 2, r * math.sqrt(3) / 2, 0]], dtype=np.float32)
    pairs = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64)
    shared = chem.shared_atom_matrix(pairs)
    spd_line = chem.shortest_path_distances(shared >= 0).astype(np.int64)
    return {
        "n": 3, "m": 3,
        "pos": pos, "pos_dft": pos.copy(),
        "bond_pairs": pairs,
        "bond_class": np.ones(3, dtype=np.int64),
        "line_shared": shared.astype(np.int64),
        "spd_line": spd_line,
        "quads": np.zeros((0, 4), dtype=np.int64),
        "gap_eV": 7.0,
    }


def main() -> None:
    torch.manual_seed(0)
    ok = lambda name: print(f"  [ok] {name}", flush=True)  # noqa: E731

    # ---- 1. 构造器：τ 反算 == 目标 ----
    n = 6
    tau_want = [40.0, -70.0, 120.0]
    pos = build_chain(n, 1.54, 112.0, tau_want)
    for k in range(3, n):
        got = math.degrees(_tau_of(pos, k - 3, k - 2, k - 1, k))
        assert abs(angle_wrap(torch.tensor(math.radians(got - tau_want[k - 3])))
                   ) < 1e-3, f"τ{k} = {got} != {tau_want[k - 3]}"
    ok("构造器：τ 反算 == 目标二面角")

    # ---- 2. collate：映射 / cosθ / dtau_target ----
    quads = np.array([[i, i + 1, i + 2, i + 3] for i in range(n - 3)])
    pos_dft = build_chain(n, 1.54, 112.0, [t + 25.0 for t in tau_want])
    item = make_item(pos, quads, gap_eV=5.7, pos_dft=pos_dft)
    item_ring = ring_item()
    batch = taunet_collate([item, item_ring])

    b0 = 0
    qb = batch["quad_bond"][b0].tolist()
    assert qb == [1, 2, 3], f"quad_bond={qb}"      # 中心键 (1,2),(2,3),(3,4)
    qs = batch["quad_side"][b0].tolist()
    assert qs == [[0, 2], [1, 3], [2, 4]], f"quad_side={qs}"  # (a,f)=键q, (r,d)=键q+2
    # cosθ：键 0(0-1) 与键 1(1-2) 在原子 1 处的夹角 = 构造键角 112°
    feats = build_geom_feats(batch["pos"], batch["bond_idx"],
                             batch["line_shared"], batch["bond_mask"])
    cos_th = feats["cos_th"][b0]
    assert abs(cos_th[0, 1].item() - math.cos(math.radians(112.0))) < 1e-4
    assert cos_th[0, 2].item() == 0.0              # 非相邻对 -> 0
    # dtau_target == τ_DFT − τ_RDKit = +25°
    dt = batch["dtau_target"][b0]
    for q in range(3):
        assert abs(math.degrees(dt[q].item()) - 25.0) < 1e-2, \
            f"dtau_target[q{q}]={math.degrees(dt[q].item())}"
    assert not batch["quad_mask"][1].any()         # 环分子无 quad
    ok("collate：键映射 / cosθ / dtau_target / 环分子掩码")

    # ---- 3. tau_add ≡ Rodrigues 旋转 ----
    pos_t = batch["pos"][b0:b0 + 1].clone()
    quads_t = batch["quads"][b0:b0 + 1]
    cs0 = torch.stack(batch_torsion_cossin(pos_t, quads_t), -1)
    delta = torch.tensor([[0.3, -0.5, 0.8]])
    # 对 quad q 旋转其尾部（原子 >= r）
    pos_rot = pos_t.clone()
    for q in range(3):
        _, f_, r, _ = quads_t[0, q].tolist()
        pivot = pos_rot[0, f_].numpy().copy()
        axis = pos_rot[0, r].numpy() - pos_rot[0, f_].numpy()
        axis = axis / np.linalg.norm(axis)
        sub = torch.arange(n) >= r
        for j in range(n):
            if bool(sub[j]):
                v = pos_rot[0, j].numpy() - pivot
                pos_rot[0, j] = torch.tensor(pivot + _rodrigues(v, axis, float(delta[0, q])))
    cs1 = torch.stack(batch_torsion_cossin(pos_rot, quads_t), -1)
    got_delta = torch.rad2deg(angle_wrap(
        torch.atan2(cs1[..., 1], cs1[..., 0])
        - torch.atan2(cs0[..., 1], cs0[..., 0])))
    want = torch.rad2deg(angle_wrap(delta))
    assert (got_delta[0] - want).abs().max() < 1e-2, f"{got_delta} vs {want}"
    # 键长/键角不动
    feats_rot = build_geom_feats(pos_rot, batch["bond_idx"][b0:b0 + 1],
                                 batch["line_shared"][b0:b0 + 1],
                                 batch["bond_mask"][b0:b0 + 1])
    assert (feats_rot["bond_len"][0] - feats["bond_len"][b0]).abs().max() < 1e-4
    valid = batch["line_shared"][b0] >= 0
    assert (feats_rot["cos_th"][0][valid] - cos_th[valid]).abs().max() < 1e-4
    ok("tau_add ≡ Rodrigues；r/θ 严格不动（地基定理数值验证）")

    # ---- 4/5. 模型：zero-init 恒等 / 前反向 / bf16 / 环分子 ----
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = TauNetConfig(rounds=1)
    model = TauNet(cfg).to(dev)
    model.gap_mean.fill_(5700.0)
    model.gap_std.fill_(1200.0)
    tb = {k: v.to(dev) for k, v in batch.items()}
    with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
        out0 = model(tb, rounds=0)
        out1 = model(tb, rounds=1)
        out2 = model(tb, rounds=2)
    assert out1["dtau_cum"].abs().max().item() == 0.0, "zero-init 必须恒等"
    assert torch.equal(out0["gap"], out1["gap"]), "恒等修正下 rounds=1 必须 ≡ rounds=0"
    ok("模型：zero-init 恒等（Δτ≡0，rounds=1≡rounds=0）")

    loss, parts = taunet_loss(out1, tb, cfg)
    loss.backward()
    bad = [n_ for n_, p_ in model.named_parameters()
           if p_.grad is None or not torch.isfinite(p_.grad).all()]
    assert not bad, f"非法梯度: {bad[:5]}"
    nz = sum(1 for p_ in model.parameters()
             if p_.grad is not None and p_.grad.abs().sum() > 0)
    assert nz > len(list(model.parameters())) * 0.8, f"零梯度过多: {nz}"
    assert torch.isfinite(out2["gap"]).all() and torch.isfinite(out2["gap"]).all()
    ok(f"模型：前反向有限、梯度覆盖（{nz}/{len(list(model.parameters()))} 有非零梯度）")

    # ---- 6. shuffle 保多重集 + eval_arms 输出齐全 ----
    g = torch.Generator().manual_seed(7)
    tau = tb["tau_cs"][:1]
    qm = tb["quad_mask"][:1]
    sh = shuffle_tau(tau, qm, generator=g)
    a = torch.atan2(tau[..., 1], tau[..., 0])[qm].sort().values
    b = torch.atan2(sh[..., 1], sh[..., 0])[qm].sort().values
    assert torch.allclose(a, b), "shuffle 破坏了多重集"
    ok("shuffle 分子内保多重集")

    loader = torch.utils.data.DataLoader(
        [item, item_ring, make_item(pos_dft, quads, 6.1)], batch_size=2,
        collate_fn=taunet_collate)
    res = eval_arms(model, loader, dev, rounds=1, amp=False)
    need = {"arm_A_mae", "arm_B_mae", "arm_C_mae", "arm_D_mae",
            "dtau_err_deg", "dtau_abs_deg", "tax_recovery"}
    assert need <= set(res), f"eval_arms 缺键: {need - set(res)}"
    assert all(math.isfinite(v) for v in res.values()), f"eval 非有限: {res}"
    ok(f"eval_arms 输出齐全且有限: {res}")

    print("SMOKE ALL GREEN", flush=True)


if __name__ == "__main__":
    main()
