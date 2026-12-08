#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""面偏好统计：RDKit vs DFT 的面间角边际分布对比（2026-12-08，用户提问）。

与 §48/§51 的配对残差不同，这里对比**边际分布**：按面型对（kind pair）
统计 α=|wrap_p180(θ)|（商空间坐标，[0,90°]）在 RDKit 输入几何与 DFT
几何上各自的均值/中位/10° 直方图。若某种面型存在系统性偏好差
（mean α_d − mean α_r 显著非零，或直方图形状系统性移位），则存在
免逐样本预测的"查表式"修正空间；若边际分布重合而配对残差大，则
构象税是纯逐样本噪声，修正（逐样本或查表）均无意义，只剩分布吸收。

θ 的计算复用 demol.taunet._batch_plane_feats（与训练特征同定义，红线）。

用法（服务器）：
    python scripts/eval/plane_pref.py   # 全量 132k，~5-10 min
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE),
           os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from demol.taunet import TauPairDataset, _batch_plane_feats, _wrap_p180_torch  # noqa: E401

KIND = ["sp2", "arom", "carbonyl"]


def cat_name(ka: int, kb: int) -> str:
    a, b = sorted((int(ka), int(kb)))
    return f"{KIND[a]}-{KIND[b]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--plans", default="data/pcq_cache_pairs132k_plans")
    ap.add_argument("--plane-plans", default="data/pcq_cache_pairs132k_pplanes")
    ap.add_argument("--limit", type=int, default=0, help="0=全量")
    ap.add_argument("--out", default="data/pcq/plane_pref.json")
    args = ap.parse_args()

    ds = TauPairDataset(args.cache, args.dftpos, args.plans,
                        split_ids=(0,), carve="all",
                        plane_plan_dir=args.plane_plans)
    n_rows = len(ds) if not args.limit else min(args.limit, len(ds))
    print(f"[data] {n_rows} rows", flush=True)

    ar_list, ad_list, cat_list = [], [], []
    t0 = time.time()
    for k in range(n_rows):
        it = ds[k]
        ipb = it["ipb"]
        if ipb.shape[0] == 0:
            continue
        n, p = it["n"], ipb.shape[0]
        pos_r = np.zeros((1, n, 3), dtype=np.float32); pos_r[0] = it["pos"]
        pos_d = np.zeros((1, n, 3), dtype=np.float32); pos_d[0] = it["pos_dft"]
        _, th_r, ok_r = _batch_plane_feats(pos_r, [it], p)
        _, th_d, ok_d = _batch_plane_feats(pos_d, [it], p)
        ok = ok_r[0] & ok_d[0]
        if not ok.any():
            continue
        fm = it["frag_meta"]
        for j in np.nonzero(ok)[0]:
            ka, kb = int(fm[ipb[j, 2], 2]), int(fm[ipb[j, 3], 2])
            ar_list.append(float(th_r[0, j]))
            ad_list.append(float(th_d[0, j]))
            cat_list.append(cat_name(ka, kb))
        if (k + 1) % 20000 == 0:
            print(f"[scan] {k + 1}/{n_rows} ipb={len(ar_list)} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    thr = np.asarray(ar_list); thd = np.asarray(ad_list)
    # 商空间坐标 α ∈ [0, π/2]
    import torch
    ar = _wrap_p180_torch(torch.from_numpy(thr)).abs().numpy()
    ad = _wrap_p180_torch(torch.from_numpy(thd)).abs().numpy()
    cats = np.asarray(cat_list)

    bins = np.arange(0, 91, 10, dtype=np.float64)         # 9 个 10° bin
    report = {}
    for c in sorted(set(cat_list)) + ["ALL"]:
        m = np.ones(len(ar), dtype=bool) if c == "ALL" else (cats == c)
        n = int(m.sum())
        if n == 0:
            continue
        r_deg = np.degrees(ar[m]); d_deg = np.degrees(ad[m])
        hr, _ = np.histogram(r_deg, bins=bins)
        hd, _ = np.histogram(d_deg, bins=bins)
        report[c] = {
            "n": n,
            "mean_rdkit": float(r_deg.mean()),
            "mean_dft": float(d_deg.mean()),
            "mean_shift": float(d_deg.mean() - r_deg.mean()),
            "p50_rdkit": float(np.median(r_deg)),
            "p50_dft": float(np.median(d_deg)),
            "hist_rdkit_pct": (hr / n * 100).round(1).tolist(),
            "hist_dft_pct": (hd / n * 100).round(1).tolist(),
            "paired_resid_mean": float(np.abs(d_deg - r_deg).mean()),
            "paired_resid_p50": float(np.median(np.abs(d_deg - r_deg))),
        }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"bins_deg": bins.tolist(), "cats": report}, f,
                  ensure_ascii=False, indent=2)
    np.savez_compressed(args.out.replace(".json", ".npz"),
                        alpha_r=ar, alpha_d=ad, cats=cats)

    print(f"bins: {bins.tolist()}", flush=True)
    for c, r in report.items():
        print(f"[{c}] n={r['n']} mean {r['mean_rdkit']:.1f}->{r['mean_dft']:.1f} "
              f"(shift {r['mean_shift']:+.1f}) p50 {r['p50_rdkit']:.1f}->{r['p50_dft']:.1f}"
              f"  resid mean/p50 {r['paired_resid_mean']:.1f}/{r['paired_resid_p50']:.1f}",
              flush=True)
        print(f"   RDKit% {r['hist_rdkit_pct']}", flush=True)
        print(f"   DFT  % {r['hist_dft_pct']}", flush=True)
    print(f"[done] -> {args.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

