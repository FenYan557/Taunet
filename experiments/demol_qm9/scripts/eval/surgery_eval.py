#!/usr/bin/env python
"""一次加载模型，同口径评测多个 cache（torsion surgery lanes 对照）。

数值口径与 analyze_tax_strat.py 完全一致：bf16 autocast、pred 反标准化、
label 用 cache 原始 eV、split_ids=(0,1,2) 全量行。

用法（repo 根目录，GPU 紧张用小 batch）：
  CUDA_VISIBLE_DEVICES=1 python scripts/surgery_eval.py \
      --ckpt runs/pcq_lora_mix_m3d/best.pt --batch-size 48 \
      --caches rdkit=data/pcq_cache_holdout_rdkit \
               dft=data/pcq_cache_holdout_dft \
               r2d=data/pcq_cache_holdout_surgery_r2d \
               d2r=data/pcq_cache_holdout_surgery_d2r
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from eval_pcq_lora import load_finetuned
from demol.qm9 import QM9Dataset, qm9_collate
from run_common import resolve_device


def predict_all(model, std, cache_dir, device, batch_size, limit=None):
    ds = QM9Dataset(cache_dir, split_ids=(0, 1, 2))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size,
                                         shuffle=False, collate_fn=qm9_collate)
    preds, trues = [], []
    seen = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device, dtype=torch.bfloat16):
                out = model({**batch, "targets": batch["targets"]},
                            mask_ratio=0.0, coord_noise=0.0)
            p = out["prop"][:, 0].float().cpu().numpy()
            preds.append(p * std.std[0] + std.mean[0])
            trues.append(batch["targets"][:, 0].float().cpu().numpy())
            seen += len(p)
            if limit and seen >= limit:
                break
    p = np.concatenate(preds)
    t = np.concatenate(trues)
    if limit:
        p, t = p[:limit], t[:limit]
    return p, t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--caches", nargs="+", required=True,
                    help="name=path 列表，顺序即评测顺序")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="结果 JSON 路径")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model, std = load_finetuned(args.ckpt, None, None)
    model.to(device).eval()
    print(f"[info] device={device} batch={args.batch_size} ckpt={args.ckpt}",
          flush=True)

    results = {}
    ref = {}
    for spec in args.caches:
        name, path = spec.split("=", 1)
        p, t = predict_all(model, std, path, device, args.batch_size, args.limit)
        mae = float(np.abs(p - t).mean())
        results[name] = {"mae_meV": mae * 1000.0, "n": int(len(t))}
        ref[name] = (p, t)
        print(f"[eval] {name:>10}: MAE = {mae * 1000.0:7.1f} meV (n={len(t)})",
              flush=True)

    # 逐分子税（若两侧都在）
    def report_tax(a, b):
        if a in ref and b in ref:
            pa, ta = ref[a]
            pb, tb = ref[b]
            n = min(len(ta), len(tb))
            assert np.allclose(ta[:n], tb[:n], atol=1e-4), f"labels mismatch {a}/{b}"
            tax = np.abs(pa[:n] - ta[:n]) - np.abs(pb[:n] - tb[:n])
            print(f"[tax ] {a} - {b}: {tax.mean() * 1000.0:+.1f} meV (n={n})",
                  flush=True)
            return float(tax.mean() * 1000.0)
        return None

    results["tax_rdkit_minus_dft"] = report_tax("rdkit", "dft")
    results["tax_r2d_minus_dft"] = report_tax("r2d", "dft")
    results["tax_rdkit_minus_d2r"] = report_tax("rdkit", "d2r")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
        print(f"[info] 写入 {args.out}", flush=True)


if __name__ == "__main__":
    main()
