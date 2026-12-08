#!/usr/bin/env python
# 交叉评测：TorsionGNN 修过的 valid RDKit 构象 -> 喂给别的 DeMol LoRA
# （默认纯 DFT LoRA runs/pcq_lora/last.pt），看 G 的输出在"只认 DFT 构象"
# 的模型眼里值多少。对照：同模型同 val 集不过 G 的 MAE。
#
# 用法：
#   python scripts/eval_torsion_cross.py \
#       --g-ckpt runs/torsion_couple/best.pt \
#       --model-ckpt runs/pcq_lora/last.pt

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from demol.qm9 import qm9_collate
from demol.torsion import TorsionGNN
from eval_pcq_lora import load_finetuned
from run_torsion_couple import ValDataset, frag_collate, evaluate


@torch.no_grad()
def evaluate_plain(model, loader, standardizer, device, limit=None):
    model.eval()
    errs, seen = [], 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(batch, mask_ratio=0.0, coord_noise=0.0)
        pred = out["prop"][:, 0].float() * standardizer.std[0] + standardizer.mean[0]
        errs.append((pred.cpu() - batch["targets"][:, 0].float().cpu()).abs().numpy())
        seen += len(pred)
        if limit and seen >= limit:
            break
    return float(np.concatenate(errs).mean()) * 1000.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--g-ckpt", default="runs/torsion_couple/best.pt")
    ap.add_argument("--model-ckpt", default="runs/pcq_lora/last.pt")
    ap.add_argument("--val-cache-dir", default="data/pcq_cache_v2")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, standardizer = load_finetuned(args.model_ckpt, None, None)
    model.to(device).eval()

    g = TorsionGNN().to(device)
    sd = torch.load(args.g_ckpt, map_location="cpu", weights_only=False)
    g.load_state_dict(sd["g"] if isinstance(sd, dict) and "g" in sd else sd)
    g.eval()
    print(f"[info] G <- {args.g_ckpt}, model <- {args.model_ckpt}", flush=True)

    val_ds = ValDataset(args.val_cache_dir)
    loader = torch.utils.data.DataLoader(
        val_ds, batch_size=512, shuffle=False, collate_fn=frag_collate,
        num_workers=4)
    print(f"[info] val={len(val_ds)}", flush=True)

    mae_plain = evaluate_plain(model, loader, standardizer, device, args.limit)
    print(f"[eval] {os.path.basename(args.model_ckpt)} 原样(不过G) val MAE = {mae_plain:.1f} meV", flush=True)

    mae_g = evaluate(model, g, loader, standardizer, device, args.limit)
    print(f"[eval] {os.path.basename(args.model_ckpt)} + G({os.path.basename(os.path.dirname(args.g_ckpt))}) val MAE = {mae_g:.1f} meV", flush=True)


if __name__ == "__main__":
    main()
