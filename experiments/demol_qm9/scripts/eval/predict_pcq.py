#!/usr/bin/env python
# 批量推理：对缓存里的分子预测 gap（eV），输出 csv（subset_idx, gap_pred）。
#
# 与 eval_pcq_lora.py 的区别：不算 MAE、不需要标签，把每个分子的预测值
# 落盘。subset_idx 由上游 jsonl 记录携带，用来回查 SMILES/名称。
#
# 用法（A100）：
#   ~/yangsensen/venvs/demol/bin/python scripts/predict_pcq.py \
#       --ckpt runs/pcq_lora_mix/best.pt \
#       --cache-dir data/commercial_cache --split train \
#       --out runs/commercial_pred.csv

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from demol.qm9 import QM9Dataset, qm9_collate
from eval_pcq_lora import load_finetuned
from run_common import resolve_device


@torch.no_grad()
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--split", choices=("train", "val"), default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--skip", type=int, default=0, help="跳过前 N 条（调试用）")
    ap.add_argument("--limit", type=int, default=None, help="只推理 N 条（调试用）")
    ap.add_argument("--max-atoms", type=int, default=60,
                    help="原子数超过该值的分子跳过（超出训练分布，预测不可信）")
    ap.add_argument("--lora-rank", type=int, default=None)
    ap.add_argument("--lora-alpha", type=float, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    model, standardizer = load_finetuned(args.ckpt, args.lora_rank, args.lora_alpha)
    model.to(device).eval()

    ds = QM9Dataset(args.cache_dir, split_ids=(0 if args.split == "train" else 1,))
    if args.skip or args.limit is not None:
        rows = ds.rows[args.skip: None if args.limit is None else args.skip + args.limit]
        ds.rows = rows
    if args.max_atoms is not None:
        sizes = np.diff(ds.arrays["atom_offsets"])
        keep = sizes[ds.rows] <= args.max_atoms
        n_drop = int((~keep).sum())
        if n_drop:
            print(f"[info] 过滤超大分子(>{args.max_atoms} 原子): {n_drop} 条")
        ds.rows = ds.rows[keep]
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, collate_fn=qm9_collate)
    print(f"[info] {args.split} split: {len(ds)} molecules")

    # shuffle=False -> 预测顺序与 ds.rows 一致，回查原始 index
    cache_index = np.asarray(ds.arrays["index"])
    rows = ds.rows

    preds: list[np.ndarray] = []
    seen = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch, mask_ratio=0.0, coord_noise=0.0)
        pred = out["prop"][:, 0].float().cpu().numpy()
        pred = pred * standardizer.std[0] + standardizer.mean[0]
        preds.append(pred)
        seen += len(pred)
        if seen % 20000 < args.batch_size:
            print(f"       {seen}/{len(ds)}", flush=True)
    pred = np.concatenate(preds)
    idx = cache_index[rows][: len(pred)]

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["subset_idx", "gap_pred_ev"])
        for i, p in zip(idx, pred):
            w.writerow([int(i), f"{float(p):.4f}"])
    print(f"[ok  ] {len(pred)} 条预测 -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
