#!/usr/bin/env python
"""TauNet 扰动恢复探针（探针二：τ 空间"力场"测试，2026-12-04）。

回答"修得不不够狠/修正头有没有能力"：以 DFT 几何为基准（r/θ/τ 全真），
人为给 τ 注入已知扰动 δ（tau_add 精确加法），看修正头：
  - 预测累计 Δτ 是否 ≈ −δ（恢复精度，逐 δ 档）；
  - gap 预测是否被扰动破坏（rounds=0 读数上升多少）、修正能否还原
    （rounds=1 读数回落多少）。
若大 δ 也能恢复 -> 修正能力在，真值 Δτ 不可预测是死因；
若小 δ 都恢复不了 -> 能力/限幅是瓶颈，"修得更狠"才有讨论空间。

用法::

    python scripts/eval/probe_taunet_recovery.py \
        --ckpt runs/taunet_mix50/last.pt --ema --n 2000
"""

from __future__ import annotations

import argparse
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE),
           os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from demol.taunet import (
    TauNet,
    TauNetConfig,
    TauPairDataset,
    angle_wrap,
    taunet_collate,
    tau_add,
)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--plans", default="data/pcq_cache_pairs132k_plans")
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--carve", default="val", choices=("val", "all"),
                    help="val=1/50 切片（默认）；all=全部 132,141 分子")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--deltas-deg", type=float, nargs="+",
                    default=[15.0, 30.0, 60.0, 90.0, 120.0])
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = TauNetConfig(**{k: v for k, v in ck["cfg"].items()
                          if k in TauNetConfig.__dataclass_fields__})
    model = TauNet(cfg).to(device)
    sd = model.state_dict()
    src = ck["ema"] if args.ema else ck["model"]
    for k in sd:
        if k in src:
            sd[k] = src[k].to(sd[k].dtype)
    model.load_state_dict(sd, strict=True)
    model.eval()

    ds = TauPairDataset(args.cache, args.dftpos, args.plans,
                        split_ids=(0,), carve=args.carve, val_mod=50,
                        subset=args.n)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=taunet_collate, num_workers=8, pin_memory=True)

    base = {"gap0": 0.0, "gap1": 0.0, "cnt": 0, "rec": {}, "g0": {}, "g1": {}}
    deltas = [math.radians(d) for d in args.deltas_deg]
    for name in ("base",) + tuple(f"d{i}" for i in range(len(deltas))):
        base["rec"][name] = 0.0
        base["g0"][name] = 0.0
        base["g1"][name] = 0.0
    nq = 0.0

    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        m = batch["quad_mask"].float()
        y = batch["gap"]
        with torch.autocast("cuda", torch.bfloat16, enabled=device == "cuda"):
            # base：DFT 基准，无扰动（理想头应输出 ~0）
            o0 = model(batch, rounds=0, geom_pos=batch["pos_dft"],
                       tau0=batch["tau_cs_dft"])
            o1 = model(batch, rounds=1, geom_pos=batch["pos_dft"],
                       tau0=batch["tau_cs_dft"])
        d = angle_wrap(o1["dtau_cum"].float())
        base["rec"]["base"] += (d.abs() * m).sum().item()
        base["g0"]["base"] += (o0["gap"].float() - y).abs().sum().item()
        base["g1"]["base"] += (o1["gap"].float() - y).abs().sum().item()
        nq += m.sum().item()
        base["cnt"] += y.numel()
        for i, dl in enumerate(deltas):
            pert = tau_add(batch["tau_cs_dft"],
                           torch.full_like(batch["dtau_target"], dl))
            with torch.autocast("cuda", torch.bfloat16,
                                enabled=device == "cuda"):
                p0 = model(batch, rounds=0, geom_pos=batch["pos_dft"],
                           tau0=pert)
                p1 = model(batch, rounds=1, geom_pos=batch["pos_dft"],
                           tau0=pert)
            rec = angle_wrap(p1["dtau_cum"].float() + dl)  # 理想 = −dl
            nm = f"d{i}"
            base["rec"][nm] += (rec.abs() * m).sum().item()
            base["g0"][nm] += (p0["gap"].float() - y).abs().sum().item()
            base["g1"][nm] += (p1["gap"].float() - y).abs().sum().item()

    tag = "ema" if args.ema else "raw"
    print(f"[probe] ckpt={args.ckpt} weights={tag} n={base['cnt']} "
          f"quads={int(nq)} carve={args.carve}", flush=True)
    print(f"[probe] base(DFT 无扰动): rec={np.degrees(base['rec']['base'] / nq):.2f}deg "
          f"gap0={base['g0']['base'] / base['cnt']:.1f} gap1={base['g1']['base'] / base['cnt']:.1f}",
          flush=True)
    for i, dl in enumerate(args.deltas_deg):
        nm = f"d{i}"
        print(f"[probe] delta={dl:6.1f}deg rec_err={np.degrees(base['rec'][nm] / nq):7.2f}deg "
              f"gap0={base['g0'][nm] / base['cnt']:7.1f} gap1={base['g1'][nm] / base['cnt']:7.1f} "
              f"restore={base['g0'][nm] / base['cnt'] - base['g1'][nm] / base['cnt']:+6.2f}",
              flush=True)


if __name__ == "__main__":
    main()
