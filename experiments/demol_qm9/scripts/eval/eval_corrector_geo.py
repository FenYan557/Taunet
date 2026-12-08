#!/usr/bin/env python
"""修正器 holdout 几何终评（双裁判之几何裁判）。

对 PCQ holdout（pcq_cache_holdout_rdkit，6.9 万分子）跑修正器 T 轮，
在图同构对齐（torsion_surgery.map_atoms，与 §34/verify 同工具）后与
pcq_cache_holdout_dft 对比：
  - 二面角残差（计划内可旋转键四元组，圆形 |Δτ|，mean/median）；
  - 重原子 Kabsch RMSD（mean/median）；
  - 恒等基线（原始 RDKit 同口径）——§34 参考值：二面角 ~40°、RMSD 1.11 Å。

用法（repo 根目录）::

  python scripts/eval_corrector_geo.py --ckpt runs/corrector_geo_torsion/best.pt \
      --cache data/pcq_cache_holdout_rdkit \
      --plans data/pcq_cache_holdout_rdkit_plans \
      --dft-cache data/pcq_cache_holdout_dft \
      --out runs/corrector_geo_torsion/holdout_geo.json
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import torch

from demol.corrector import (
    ConformerCorrector,
    CorrectorConfig,
    collate_plans,
    correct_conformation,
    load_plan_arrays,
    plan_row,
)
from demol.qm9 import QM9Dataset, load_cache_arrays, qm9_collate
from torsion_surgery import dihedral, map_atoms, wrap180


def kabsch_rmsd_np(p: np.ndarray, q: np.ndarray) -> float:
    """行向量约定 Kabsch RMSD（与 demol.coupled.kabsch_align 同公式）。"""
    pc = p - p.mean(0)
    qc = q - q.mean(0)
    U, _, Vt = np.linalg.svd(pc.T @ qc)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return float(np.sqrt((((pc @ R) - qc) ** 2).sum(-1).mean()))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="修正器 checkpoint（best.pt）")
    ap.add_argument("--cache", default="data/pcq_cache_holdout_rdkit")
    ap.add_argument("--plans", default="data/pcq_cache_holdout_rdkit_plans")
    ap.add_argument("--dft-cache", default="data/pcq_cache_holdout_dft")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=0,
                    help="0 = 用 ckpt 里存的 n_rounds")
    ap.add_argument("--metric-limit", type=int, default=3000,
                    help="逐分子对齐指标只算前 N 个（map_atoms 是 Python 循环）")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = args.device

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = CorrectorConfig(**payload["corrector_config"])
    n_rounds = args.rounds or int(payload.get("n_rounds", 3))
    model = ConformerCorrector(cfg).to(device).eval()
    if "corrector" in payload:
        # 耦合 run 的 ckpt：修正器权重在 corrector/ema_corrector 键
        # （model 键是骨干），EMA 优先——与 eval_pcq_zeroshot_coupled 同口径
        model.load_state_dict(payload.get("ema_corrector") or payload["corrector"])
    else:
        model.load_state_dict(payload["model"])
    print(f"[info] ckpt={args.ckpt} head={cfg.head_type} "
          f"rounds={n_rounds} step={payload.get('step')}", flush=True)

    ds = QM9Dataset(args.cache, split_ids=(0, 1, 2))
    plans = load_plan_arrays(args.plans)
    arrays = load_cache_arrays(args.cache)
    arr_t = load_cache_arrays(args.dft_cache)
    n_rows = len(ds)
    print(f"[info] holdout rows={n_rows}", flush=True)

    # ---- 批量修正器前向（全量行）-------------------------------------------
    corrected: list[np.ndarray] = [None] * n_rows
    with torch.no_grad():
        for lo in range(0, n_rows, args.batch_size):
            idxs = list(range(lo, min(lo + args.batch_size, n_rows)))
            items = [ds[i] for i in idxs]
            batch = qm9_collate(items)
            plan_items = [plan_row(plans, int(ds.rows[i])) for i in idxs]
            plan = collate_plans(plan_items, int(batch["atom_mask"].shape[1]))
            batch = {k: v.to(device) for k, v in batch.items()}
            plan = {k: v.to(device) for k, v in plan.items()}
            pos_t, _, _ = correct_conformation(
                model, batch["pos"].float(), batch["atom_class"],
                batch["atom_mask"].bool(), batch["bond_idx"],
                batch["bond_mask"], batch["bond_class"], plan,
                n_rounds=n_rounds)
            pos_np = pos_t.float().cpu().numpy()
            for k, i in enumerate(idxs):
                corrected[i] = pos_np[k, : items[k]["n"]]
            if (lo // args.batch_size) % 50 == 0:
                print(f"[info] corrector forward {lo}/{n_rows}", flush=True)

    # ---- 逐分子对齐指标（前 metric_limit 个）--------------------------------
    n_cmp = min(args.metric_limit, n_rows)
    res_id, res_co = [], []          # 二面角残差（度）
    rmsd_id, rmsd_co = [], []        # 重原子 Kabsch RMSD（Å）
    n_skip = 0
    for i in range(n_cmp):
        row = int(ds.rows[i])
        a0, a1 = arrays["atom_offsets"][row], arrays["atom_offsets"][row + 1]
        b0, b1 = arrays["bond_offsets"][row], arrays["bond_offsets"][row + 1]
        z = np.asarray(arrays["z"][a0:a1])
        bonds = np.asarray(arrays["bond_pairs"][b0:b1])
        pos_b = np.asarray(arrays["pos"][a0:a1]).astype(np.float64)
        t0, t1 = arr_t["atom_offsets"][row], arr_t["atom_offsets"][row + 1]
        tb0, tb1 = arr_t["bond_offsets"][row], arr_t["bond_offsets"][row + 1]
        z_t = np.asarray(arr_t["z"][t0:t1])
        bonds_t = np.asarray(arr_t["bond_pairs"][tb0:tb1])
        pos_tgt = np.asarray(arr_t["pos"][t0:t1]).astype(np.float64)
        h_b, perm_t = map_atoms(z, bonds, z_t, bonds_t)
        if h_b is None:
            n_skip += 1
            continue
        b2t = {int(a): int(t) for a, t in zip(h_b, perm_t)}
        pos_c = corrected[i].astype(np.float64)

        pr = plan_row(plans, row)
        for a, f, r, d in pr["quad_atoms"]:
            tau_t = dihedral(pos_tgt[b2t[a]], pos_tgt[b2t[f]],
                             pos_tgt[b2t[r]], pos_tgt[b2t[d]])
            res_id.append(abs(wrap180(
                dihedral(pos_b[a], pos_b[f], pos_b[r], pos_b[d]) - tau_t)))
            res_co.append(abs(wrap180(
                dihedral(pos_c[a], pos_c[f], pos_c[r], pos_c[d]) - tau_t)))

        # h_b/perm_t 只含重原子（map_atoms 语义）→ 重原子 Kabsch RMSD，
        # 与 §34 审计同口径
        hb = np.asarray(h_b)
        pt = np.asarray(perm_t)
        rmsd_id.append(kabsch_rmsd_np(pos_b[hb], pos_tgt[pt]))
        rmsd_co.append(kabsch_rmsd_np(pos_c[hb], pos_tgt[pt]))
        if (i + 1) % 500 == 0:
            print(f"[info] align metrics {i + 1}/{n_cmp}", flush=True)

    res = {
        "ckpt": args.ckpt,
        "head": cfg.head_type,
        "n_rounds": n_rounds,
        "n_mols_compared": len(rmsd_id),
        "n_skipped_isomorphism": n_skip,
        "n_dihedrals": len(res_co),
        "identity": {
            "tau_mean_deg": float(np.mean(res_id)),
            "tau_median_deg": float(np.median(res_id)),
            "rmsd_mean": float(np.mean(rmsd_id)),
            "rmsd_median": float(np.median(rmsd_id)),
        },
        "corrected": {
            "tau_mean_deg": float(np.mean(res_co)),
            "tau_median_deg": float(np.median(res_co)),
            "rmsd_mean": float(np.mean(rmsd_co)),
            "rmsd_median": float(np.median(rmsd_co)),
        },
    }
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2, ensure_ascii=False)
        print(f"[info] 写入 {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
