#!/usr/bin/env python
"""TauNet 纯 Δτ 修正器的坐标级应用 + 修正前后对照（12-08 用户拍板，
实验设计见 experiment_log §50）。

闭环外验证"修 vs 不修"：修正器（--lambda-gap 0 纯 Δτ 监督训练）只负责
把输入构象的可旋转键 τ 修向 DFT；修正后的**坐标**用手术计划
（apply_corrections，quad 子树旋转、BFS 序）真算出来，交给外部裁判
（DeMol）评 gap——绕开 TauNet 自身 gap 头对 τ 通道不敏感（D−A≈1）的
盲区。

两种模式：
  sanity   pairs132k val 切片（有 DFT 配对）：报告修正前后
           ① Kabsch RMSD vs DFT（全原子，float64）
           ② τ 空间残差 mean|wrap(τ_R+Δpred−τ_D)|（对照零动作地板
              = mean|Δτ|）
           不写 cache。
  correct  pcq_cache_v2 valid（split=1，73,257 条）：写出修正版 cache
           （复制全部数组、覆写 pos.npy），供 eval_pcq_zeroshot.py 裁判。

用法（repo 根目录）：
  python scripts/eval/apply_tau_corrector.py --mode sanity \
      --ckpt runs/taunet_tauonly/last.pt --ema
  python scripts/eval/apply_tau_corrector.py --mode correct \
      --ckpt runs/taunet_tauonly/last.pt --ema \
      --cache data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
      --out data/pcq_cache_v2_taufix
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE),
           os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from demol.corrector import (apply_corrections, batch_torsion_cossin,
                             collate_plans, load_plan_arrays, plan_row)
from demol.taunet import TauNet, TauNetConfig, taunet_collate


def kabsch(mobile: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """mobile 旋转+平移到 ref 框架（无缩放，全原子，行向量约定）。"""
    cm, cr = mobile.mean(0), ref.mean(0)
    h = (mobile - cm).T @ (ref - cr)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return (mobile - cm) @ rot + cr


def load_model(ckpt: str, ema: bool, device: str) -> TauNet:
    ck = torch.load(ckpt, map_location="cpu")
    cfg = TauNetConfig(**{k: v for k, v in ck["cfg"].items()
                          if k in TauNetConfig.__dataclass_fields__})
    model = TauNet(cfg).to(device)
    sd = model.state_dict()
    src = ck["ema"] if ema else ck["model"]
    for k in sd:
        if k in src:
            sd[k] = src[k].to(sd[k].dtype)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


@torch.no_grad()
def predict_dtau(model, loader, device, rounds):
    """逐样本收集 dtau_cum（rad），返回 list[ndarray (n_quad_row,)]。"""
    out_rows = []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", torch.bfloat16, enabled=device == "cuda"):
            out = model(batch, rounds=rounds)
        dtc = out["dtau_cum"].float().cpu()
        qm = batch["quad_mask"].cpu()
        for k in range(dtc.shape[0]):
            nq = int(qm[k].sum().item())   # quad 模式 mask 前 nq 连续
            out_rows.append(dtc[k, :nq].numpy().astype(np.float64))
    return out_rows


def apply_one(pos: np.ndarray, plans: dict, row: int,
              dtau: np.ndarray) -> np.ndarray:
    """单分子 τ 手术：quad 子树按 BFS 序旋转 dtau（rad）。"""
    if len(dtau) == 0:
        return pos                       # 无可旋转键，原样返回
    n = pos.shape[0]
    item = plan_row(plans, row)
    plan = collate_plans([item], n)
    plan = {k: torch.from_numpy(np.asarray(v)) for k, v in plan.items()}
    pos_t = torch.from_numpy(pos.astype(np.float32)).unsqueeze(0)
    dt = torch.from_numpy(dtau.astype(np.float32)).unsqueeze(0)
    mask = torch.ones(1, n, dtype=torch.bool)
    return apply_corrections(pos_t, plan, {"dtau": dt}, mask)[0].numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("sanity", "correct"), required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--cache", default="")
    ap.add_argument("--plans", default="")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--out", default="", help="correct 模式：修正版 cache 目录")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.ckpt, args.ema, device)
    rounds = model.cfg.rounds

    # ---- 数据集与行号 ------------------------------------------------------
    if args.mode == "sanity":
        from demol.taunet import TauPairDataset
        cache = args.cache or "data/pcq_cache_pairs132k"
        plans_dir = args.plans or "data/pcq_cache_pairs132k_plans"
        ds = TauPairDataset(cache, args.dftpos, plans_dir,
                            split_ids=(0,), carve="val", val_mod=50,
                            subset=args.limit)
        dft = np.load(args.dftpos)
        dft_pos = np.asarray(dft["pos_dft"], dtype=np.float64)
        dft_off = np.concatenate(
            [[0], np.cumsum(dft["n_atoms"])]).astype(np.int64)
    else:
        from eval_taunet_pcq import TauOfficialValid
        cache = args.cache or "data/pcq_cache_v2"
        plans_dir = args.plans or "data/pcq_cache_v2_plans"
        if not args.out:
            raise SystemExit("correct 模式必须给 --out")
        ds = TauOfficialValid(cache, plans_dir)
        if args.limit:
            ds.rows = ds.rows[:args.limit]

    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=taunet_collate, num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0, pin_memory=True)

    t0 = time.time()
    dtau_rows = predict_dtau(model, loader, device, rounds)
    rows = [int(r) for r in ds.rows]
    assert len(dtau_rows) == len(rows)
    print(f"[apply] predicted {len(rows)} rows, rounds={rounds} "
          f"({time.time() - t0:.0f}s)", flush=True)
    all_dt = np.concatenate([d for d in dtau_rows if len(d)]) \
        if any(len(d) for d in dtau_rows) else np.zeros(0)
    print(f"[apply] mean|d tau_pred|={np.degrees(np.abs(all_dt).mean()):.2f}deg "
          f"p90={np.degrees(np.percentile(np.abs(all_dt), 90)):.1f}deg",
          flush=True)

    plans = load_plan_arrays(plans_dir)
    cache_arr = {k: np.load(os.path.join(cache, f"{k}.npy"), mmap_mode="r")
                 for k in ("pos", "atom_offsets")}
    atom_off = cache_arr["atom_offsets"]

    # ---- sanity：修正前后 vs DFT -------------------------------------------
    if args.mode == "sanity":
        rmsd_b, rmsd_a, res_b, res_a = [], [], [], []
        for row, dtau in zip(rows, dtau_rows):
            a0, a1 = int(atom_off[row]), int(atom_off[row + 1])
            pos_r = np.asarray(cache_arr["pos"][a0:a1], dtype=np.float64)
            pos_d = np.asarray(dft_pos[dft_off[row]:dft_off[row + 1]])
            pos_f = apply_one(pos_r, plans, row, dtau).astype(np.float64)
            d_al = kabsch(pos_d, pos_r)
            rmsd_b.append(float(np.sqrt(((pos_r - d_al) ** 2).sum(-1).mean())))
            rmsd_a.append(float(np.sqrt(((pos_f - d_al) ** 2).sum(-1).mean())))
            # τ 空间残差（修正后 vs DFT；零动作地板 = 修正前）
            if len(dtau):
                q0 = int(plans["quad_offsets"][row])
                q1 = int(plans["quad_offsets"][row + 1])
                quads = torch.from_numpy(np.asarray(
                    plans["quad_atoms"][q0:q1], dtype=np.int64
                ).reshape(1, -1, 4))
                cr, sr = batch_torsion_cossin(
                    torch.from_numpy(pos_r).float().unsqueeze(0), quads)
                cf, sf = batch_torsion_cossin(
                    torch.from_numpy(pos_f).float().unsqueeze(0), quads)
                cd, sd_ = batch_torsion_cossin(
                    torch.from_numpy(pos_d).float().unsqueeze(0), quads)
                def w(x, y):  # wrap(x - y) on (cos,sin) pairs
                    return torch.atan2(x[1] * y[0] - x[0] * y[1],
                                       x[0] * y[0] + x[1] * y[1])
                res_b.append(w((cr, sr), (cd, sd_)).abs().numpy().ravel())
                res_a.append(w((cf, sf), (cd, sd_)).abs().numpy().ravel())
        rmsd_b, rmsd_a = np.asarray(rmsd_b), np.asarray(rmsd_a)
        rb = np.degrees(np.concatenate(res_b))
        ra = np.degrees(np.concatenate(res_a))
        report = {
            "ckpt": os.path.abspath(args.ckpt), "ema": args.ema,
            "n_mol": len(rows),
            "rmsd_before": {"mean": float(rmsd_b.mean()),
                            "p50": float(np.median(rmsd_b))},
            "rmsd_after": {"mean": float(rmsd_a.mean()),
                           "p50": float(np.median(rmsd_a))},
            "tau_resid_deg_before": {"mean": float(rb.mean()),
                                     "p50": float(np.median(rb))},
            "tau_resid_deg_after": {"mean": float(ra.mean()),
                                    "p50": float(np.median(ra))},
        }
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        out_json = os.path.join(os.path.dirname(os.path.abspath(args.ckpt)),
                                "tau_corrector_sanity.json")
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print(f"[done] -> {out_json}", flush=True)
        return

    # ---- correct：写修正版 cache -------------------------------------------
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} 已存在，拒绝覆盖（先手动删）")
    shutil.copytree(cache, args.out)
    pos_all = np.asarray(cache_arr["pos"]).copy()
    for i, (row, dtau) in enumerate(zip(rows, dtau_rows)):
        a0, a1 = int(atom_off[row]), int(atom_off[row + 1])
        pos_all[a0:a1] = apply_one(np.asarray(pos_all[a0:a1]), plans,
                                   row, dtau)
        if (i + 1) % 5000 == 0:
            print(f"[apply] surgery {i + 1}/{len(rows)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    np.save(os.path.join(args.out, "pos.npy"), pos_all.astype(np.float32))
    meta = {"src_cache": os.path.abspath(cache),
            "ckpt": os.path.abspath(args.ckpt), "ema": args.ema,
            "rounds": rounds, "n_corrected_rows": len(rows)}
    with open(os.path.join(args.out, "taufix_meta.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(f"[done] corrected cache -> {args.out} "
          f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
