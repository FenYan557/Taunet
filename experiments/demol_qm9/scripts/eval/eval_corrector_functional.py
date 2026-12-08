#!/usr/bin/env python
"""修正器功能裁判：冻结 mix-LoRA DeMol 评测修正后的 holdout 构象。

几何指标（eval_corrector_geo.py）只回答"像不像 DFT"；多模态下合法修正
可能偏离参考 DFT 极小（§26），所以加第二裁判：把修正后的 holdout RDKit
构象喂给冻结的 pcq_lora_mix_m3d/best.pt 算 gap MAE，与 §34 手术 lane
标尺对照解读（同模型同 holdout 实测锚点）：

    rdkit 126.3 | r2d（完美非环扭转修正）114.2 | d2r 130.2 | dft 91.4 meV

注意（§34 结论 2/4）：冻结模型只见过天然构象，对杂交/off-manifold 构象
有系统性惩罚——功能分偏低不等于修正器差；本裁判与几何裁判方向相反地
悲观，两个一起读。任务级终审只能由耦合门控（骨干共同进化）给出。

数值口径与 surgery_eval.py 一致：bf16 autocast、pred 反标准化、
label 用 cache 原始 eV、全量行。恒等 lane（原始 RDKit）同脚本重算，
应复现 ~126.3 meV 作为口径锚点。

用法（repo 根目录）::

  python scripts/eval_corrector_functional.py \
      --corrector-ckpt runs/corrector_geo_torsion/best.pt \
      --out runs/corrector_geo_torsion/holdout_functional.json
"""
import argparse
import json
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
from demol.coupled import aa_mask_from_pos
from demol.qm9 import QM9Dataset, qm9_collate
from eval_pcq_lora import load_finetuned
from run_common import resolve_device


def predict_all(model, std, ds, plans, device, batch_size,
                corrector=None, n_rounds=3):
    """holdout 全量预测；corrector 非 None 时先修正再喂骨干。"""
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=False, collate_fn=qm9_collate)
    preds, trues = [], []
    row_cursor = 0
    with torch.no_grad():
        for batch in loader:
            n_b = batch["pos"].shape[0]
            batch = {k: v.to(device) for k, v in batch.items()}
            atom_mask = batch["atom_mask"].bool()
            if corrector is not None:
                rows = [int(ds.rows[row_cursor + k]) for k in range(n_b)]
                row_cursor += n_b
                plan_items = [plan_row(plans, r) for r in rows]
                plan = collate_plans(plan_items, int(atom_mask.shape[1]))
                plan = {k: v.to(device) for k, v in plan.items()}
                pos_t, _, _ = correct_conformation(
                    corrector, batch["pos"].float(), batch["atom_class"],
                    atom_mask, batch["bond_idx"], batch["bond_mask"],
                    batch["bond_class"], plan, n_rounds=n_rounds)
                aa_mask = aa_mask_from_pos(pos_t.float(),
                                           batch["bond_gt"].bool(), atom_mask)
                batch = {**batch, "pos": pos_t, "aa_mask": aa_mask}
            with torch.autocast(device, dtype=torch.bfloat16):
                out = model({**batch, "targets": batch["targets"]},
                            mask_ratio=0.0, coord_noise=0.0)
            p = out["prop"][:, 0].float().cpu().numpy()
            preds.append(p * std.std[0] + std.mean[0])
            trues.append(batch["targets"][:, 0].float().cpu().numpy())
    return np.concatenate(preds), np.concatenate(trues)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corrector-ckpt", default=None,
                    help="缺省 = 只跑恒等 lane")
    ap.add_argument("--judge-ckpt", default="runs/pcq_lora_mix_m3d/best.pt")
    ap.add_argument("--cache", default="data/pcq_cache_holdout_rdkit")
    ap.add_argument("--plans", default="data/pcq_cache_holdout_rdkit_plans")
    ap.add_argument("--rounds", type=int, default=0,
                    help="0 = 用 ckpt 里存的 n_rounds")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = resolve_device(args.device)
    model, std = load_finetuned(args.judge_ckpt, None, None)
    model.to(device).eval()
    print(f"[info] judge={args.judge_ckpt} device={device} "
          f"batch={args.batch_size}", flush=True)

    ds = QM9Dataset(args.cache, split_ids=(0, 1, 2))
    plans = load_plan_arrays(args.plans) if args.corrector_ckpt else None

    results = {"judge_ckpt": args.judge_ckpt, "n": len(ds),
               "anchors_meV": {"rdkit": 126.3, "r2d": 114.2,
                               "d2r": 130.2, "dft": 91.4}}

    p_id, t = predict_all(model, std, ds, plans, device, args.batch_size)
    mae_id = float(np.abs(p_id - t).mean())
    results["identity_mae_meV"] = mae_id * 1000.0
    print(f"[eval] identity  : MAE = {mae_id * 1000.0:7.1f} meV "
          f"(n={len(t)})  [锚点 rdkit=126.3]", flush=True)

    if args.corrector_ckpt:
        payload = torch.load(args.corrector_ckpt, map_location="cpu",
                             weights_only=False)
        cfg = CorrectorConfig(**payload["corrector_config"])
        n_rounds = args.rounds or int(payload.get("n_rounds", 3))
        corrector = ConformerCorrector(cfg).to(device).eval()
        if "corrector" in payload:
            # 耦合 run 的 ckpt：修正器权重在 corrector/ema_corrector 键
            corrector.load_state_dict(
                payload.get("ema_corrector") or payload["corrector"])
        else:
            corrector.load_state_dict(payload["model"])
        print(f"[info] corrector={args.corrector_ckpt} head={cfg.head_type} "
              f"rounds={n_rounds} step={payload.get('step')}", flush=True)

        p_co, t2 = predict_all(model, std, ds, plans, device,
                               args.batch_size, corrector, n_rounds)
        assert np.allclose(t, t2, atol=1e-4), "labels mismatch"
        mae_co = float(np.abs(p_co - t2).mean())
        tax = np.abs(p_co - t2) - np.abs(p_id - t)
        results.update({
            "corrector_ckpt": args.corrector_ckpt,
            "head": cfg.head_type,
            "n_rounds": n_rounds,
            "corrected_mae_meV": mae_co * 1000.0,
            "tax_corrected_minus_identity_meV": float(tax.mean() * 1000.0),
            "tax_median_meV": float(np.median(tax) * 1000.0),
        })
        print(f"[eval] corrected : MAE = {mae_co * 1000.0:7.1f} meV "
              f"(head={cfg.head_type}, rounds={n_rounds})", flush=True)
        print(f"[tax ] corrected - identity: {tax.mean() * 1000.0:+.1f} meV "
              f"(median {np.median(tax) * 1000.0:+.1f})", flush=True)
        print("[info] §34 锚点: rdkit 126.3 | r2d 114.2 | d2r 130.2 | "
              "dft 91.4 meV", flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
        print(f"[info] 写入 {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
