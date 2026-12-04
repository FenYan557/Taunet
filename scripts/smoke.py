#!/usr/bin/env python
"""端到端冒烟（无需 RDKit）：合成分子 cache -> 读取 -> collate -> 模型
前向/损失/四臂评测/课程采样，全部断言无 NaN、键映射齐全、可反传。
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from taunet import cacheio  # noqa: E402
from taunet.config import TauNetConfig  # noqa: E402
from taunet.data import TauDataset, tau_collate  # noqa: E402
from taunet.geom import (  # noqa: E402
    CurriculumConfig, kabsch_align, sample_curriculum, torsion_cossin,
)
from taunet.loss import eval_arms, tau_loss  # noqa: E402
from taunet.model import TauNet  # noqa: E402


def synth_molecule(rng: np.random.Generator, idx: int) -> dict:
    """随机链状/环状分子：C/N/O 骨架，链键 + 一个环 closure。"""
    n = int(rng.integers(8, 14))
    z = np.array([6, 6, 7, 8, 6, 6, 7, 6, 8, 6, 6, 7, 6][:n])
    bonds = [(i, i + 1) for i in range(n - 1)]
    if n >= 6:
        bonds.append((0, n - 1))          # 一个环（其上键不可旋转）
    bonds = [(min(i, j), max(i, j)) for i, j in bonds]
    m = len(bonds)
    pos = rng.normal(0, 1.2, (n, 3)).astype(np.float32)
    pos_dft = pos + rng.normal(0, 0.15, (n, 3)).astype(np.float32)

    # 线图共享原子矩阵
    ls = np.full((m, m), -1, dtype=np.int16)
    for a in range(m):
        for b in range(a + 1, m):
            shared = set(bonds[a]) & set(bonds[b])
            if shared:
                s = next(iter(shared))
                ls[a, b] = s
                ls[b, a] = s

    from taunet.geom import spd_bfs
    pairs = np.asarray(bonds, dtype=np.int64)
    spd = spd_bfs(n, pairs, cap=8)

    # quads：非环、单键、两端重原子、两侧有重邻居（链中间键）
    ring_bond = {tuple(sorted((0, n - 1)))} if n >= 6 else set()
    quads = []
    for k, (i, j) in enumerate(bonds):
        if (i, j) in ring_bond:
            continue
        nb_i = [x for x in range(n) if (min(x, i), max(x, i)) in set(bonds)
                and x != j and z[x] > 1]
        nb_j = [x for x in range(n) if (min(x, j), max(x, j)) in set(bonds)
                and x != i and z[x] > 1]
        if not nb_i or not nb_j:
            continue
        f, r = (i, j) if i < j else (j, i)
        quads.append((min(nb_i), f, r, min(nb_j)))
    quads = np.asarray(quads, dtype=np.int16).reshape(-1, 4)

    atom_class = np.array([{6: 1, 7: 2, 8: 3}[zz] for zz in z], dtype=np.int8)
    return {
        "atom_class": atom_class,
        "pos": pos,
        "pos_dft": pos_dft,
        "bond_pairs": pairs.astype(np.int32),
        "bond_class": np.ones((m,), dtype=np.int8),
        "line_shared": ls,
        "spd_line": spd.astype(np.int16),
        "spd_atom": spd.astype(np.int16),
        "quads": quads,
        "gap_eV": float(3.0 + 2.0 * rng.random()),
        "split": 0,
    }


def main() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp(prefix="taunet_smoke_")
    try:
        # ---- 写 cache（一个 shard 直接当最终目录用）----
        store = cacheio.new_store()
        for i in range(48):
            cacheio.add_molecule(store, synth_molecule(rng, i))
        cacheio.write_shard(store, tmp, 0)
        meta = {"has_dft": True, "targets": [{"name": "gap", "unit": "eV"}],
                "format": "taunet-v1"}
        import json
        with open(os.path.join(tmp, "cache_stats.json"), "w",
                  encoding="utf-8") as f:
            json.dump(meta, f)

        # ---- 读取 + collate ----
        ds = TauDataset(tmp, carve="all")
        assert len(ds) == 48, len(ds)
        items = [ds[i] for i in range(8)]
        batch = tau_collate(items)
        for k, v in batch.items():
            assert not torch.isnan(v.float()).any(), f"NaN in batch[{k}]"
        print(f"[smoke] batch ok: n={batch['pos'].shape[1]} "
              f"m={batch['bond_idx'].shape[1]} q={batch['quads'].shape[1]}")

        # ---- 模型前向 / 损失 / 反传 ----
        cfg = TauNetConfig(dim=64, n_layers=2, n_heads=4, ffn_mult=2,
                           rounds=2, lambda_tau=20.0)
        model = TauNet(cfg)
        model.gap_mean.fill_(float(batch["gap"].mean()))
        model.gap_std.fill_(float(batch["gap"].std()))
        for r in (0, 1, 2):
            out = model(batch, rounds=r)
            assert not torch.isnan(out["gap"]).any(), f"NaN gap rounds={r}"
            assert not torch.isnan(out["dtau_cum"]).any(), f"NaN dtau rounds={r}"
        loss, parts = tau_loss(out, batch, cfg)
        loss.backward()
        gn = sum(p.grad.abs().sum().item() for p in model.parameters()
                 if p.grad is not None)
        assert gn == gn and gn > 0, "grad 全零或 NaN"
        print(f"[smoke] forward/backward ok: loss={loss.item():.2f} "
              f"l_gap={parts['l_gap']:.2f} l_tau={parts['l_tau']:.4f} "
              f"grad_sum={gn:.1f}")

        # ---- 课程采样 + τ 重算 ----
        geom = sample_curriculum(batch["pos"].float(), batch["pos_dft"].float(),
                                 batch["atom_mask"], CurriculumConfig())
        assert not torch.isnan(geom).any()
        cos_t, sin_t = torsion_cossin(geom, batch["quads"])
        tau0 = torch.stack([cos_t, sin_t], -1) * batch["quad_mask"].unsqueeze(-1).float()
        assert not torch.isnan(tau0).any()
        aligned = kabsch_align(batch["pos"].float(), batch["pos_dft"].float(),
                               batch["atom_mask"])
        assert not torch.isnan(aligned).any()
        print("[smoke] curriculum ok")

        # ---- 四臂评测 ----
        loader = torch.utils.data.DataLoader(
            ds, batch_size=16, shuffle=False, collate_fn=tau_collate)
        res = eval_arms(model, loader, torch.device("cpu"), rounds=2, amp=False)
        assert all(v == v for v in res.values()), res
        print(f"[smoke] eval_arms ok: {res}")
        print("[smoke] ALL PASS")
    finally:
        # Windows 下 mmap 句柄会锁目录，先关再删
        try:
            ds.close()  # noqa: F821
        except Exception:
            pass
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
