#!/usr/bin/env python
"""耦合管线 smoke：修正器 -> L8 骨干 -> 预训练四损失 -> 反向，验证管线是否通。

回答一个问题：前向（RDKit 构象 -> 修正器 T 轮 -> pos_T -> DeMol -> 四损失）
之后，反向梯度能否同时到达修正器和骨干、optimizer 能否正常更新。
不追求任何指标，只跑几步、打印损失与梯度量级、断言有限且非零。

注意（smoke 阶段的已知简化，正式管线再处理）：
  - aa_mask 等 pair mask 由 collate 按原始 pos 计算，pos_T 改变后 5 Å 截断
    掩码是陈旧的（模型内部的高斯基/二面角编码已是 pos_T 现算）；
  - 无 DDP、无课程采样、fp32。

用法（repo 根目录，服务器）：
  python scripts/smoke_corrector_coupled.py \
      --cache data/qm9_m3d_rdkit8_full --plans data/qm9_m3d_rdkit8_full_plans \
      --backbone-run runs/pretrain_rdkit8_gaponly_L8 --steps 3
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
from demol.losses import DeMolLoss, LossConfig, TargetStandardizer
from demol.model import DeMol, DeMolConfig
from demol.qm9 import QM9Dataset, qm9_collate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="data/qm9_m3d_rdkit8_full")
    ap.add_argument("--plans", default="data/qm9_m3d_rdkit8_full_plans")
    ap.add_argument("--backbone-run", default="runs/pretrain_rdkit8_gaponly_L8")
    ap.add_argument("--ema", default=None, help="默认 <backbone-run>/ema_best40k.pt")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--torsions-only", action="store_true")
    args = ap.parse_args()
    device = args.device

    # ---- 骨干：config.json 是唯一权威（红线），权重用 40k EMA -------------
    with open(os.path.join(args.backbone_run, "config.json")) as fh:
        run_cfg = json.load(fh)
    model_cfg = DeMolConfig.from_dict(run_cfg["model"])
    backbone = DeMol(model_cfg).to(device)
    ema_path = args.ema or os.path.join(args.backbone_run, "ema_best40k.pt")
    missing, unexpected = backbone.load_pretrained(ema_path, strict=False)
    n_bb = sum(p.numel() for p in backbone.parameters())
    print(f"[info] 骨干 {n_bb / 1e6:.2f}M <- {ema_path} "
          f"(missing={len(missing)} unexpected={len(unexpected)})", flush=True)

    corrector = ConformerCorrector(
        CorrectorConfig(torsions_only=args.torsions_only)).to(device)
    n_co = sum(p.numel() for p in corrector.parameters())
    print(f"[info] 修正器 {n_co / 1e6:.2f}M（zero-init，起步恒等）", flush=True)

    std = TargetStandardizer.load(os.path.join(args.backbone_run, "standardizer.json"))
    loss_cfg = LossConfig(
        w_prop=run_cfg["loss"]["w_prop"], w_mask=run_cfg["loss"]["w_mask"],
        w_coord=run_cfg["loss"]["w_coord"], w_bond=run_cfg["loss"]["w_bond"],
        prop_mode=run_cfg["loss"]["prop_mode"],
        target_indices=tuple(run_cfg["loss"]["target_indices"]),
        target_weights=tuple(run_cfg["loss"]["target_weights"]),
        coord_mode=run_cfg["loss"]["coord_mode"],
    )
    criterion = DeMolLoss(loss_cfg)
    mask_ratio = run_cfg["train"]["mask_ratio"]
    coord_noise = run_cfg["train"]["coord_noise"]
    # ---- 数据：cache + plans（plans 可能只建了前 N 行，过滤超界行）---------
    plans = load_plan_arrays(args.plans)
    n_planned = len(plans["n_atoms"])
    rot_counts = np.diff(plans["quad_offsets"])
    ds = QM9Dataset(args.cache, split_ids=(0,))
    # 只取 plans 覆盖且含可旋转键的行：无可旋转键的 batch 里 quad_mask 全
    # False，Δτ 头梯度被掩码精确归零（正确行为，但 smoke 要验的是通路）
    valid_idx = np.array(
        [i for i in range(len(ds))
         if ds.rows[i] < n_planned and rot_counts[ds.rows[i]] > 0],
        dtype=np.int64)
    print(f"[info] cache={args.cache} plans 覆盖 {n_planned} 行，"
          f"含可旋转键的 train 行 {len(valid_idx)}", flush=True)
    assert len(valid_idx) >= args.batch_size * args.steps, "plans 覆盖行数不足"

    def make_batch(k0):
        sel = valid_idx[k0:k0 + args.batch_size]
        items = [ds[int(i)] for i in sel]
        batch = qm9_collate(items)
        plan_items = [plan_row(plans, int(ds.rows[int(i)])) for i in sel]
        plan = collate_plans(plan_items, batch["atom_mask"].shape[1])
        batch = {k: v.to(device) for k, v in batch.items()}
        plan = {k: v.to(device) for k, v in plan.items()}
        batch["targets"] = torch.from_numpy(
            std.normalize(batch["targets"].float().cpu().numpy())).to(device)
        return batch, plan

    params = list(backbone.parameters()) + list(corrector.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999))

    # ---- 几步耦合前向/反向 --------------------------------------------------
    for step in range(args.steps):
        t0 = time.time()
        batch, plan = make_batch(step * args.batch_size)
        pos_t, _, deltas = correct_conformation(
            corrector, batch["pos"], batch["atom_class"], batch["atom_mask"],
            batch["bond_idx"], batch["bond_mask"], batch["bond_class"],
            plan, n_rounds=args.rounds)
        out = backbone({**batch, "pos": pos_t},
                       mask_ratio=mask_ratio, coord_noise=coord_noise)
        loss, parts = criterion(out, batch)
        loss.backward()

        g_co_head = max(
            float(getattr(corrector, h)[-1].weight.grad.abs().max())
            for h in ("head_dtau", "head_dr", "head_dtheta")
            if hasattr(corrector, h))
        g_co_body = corrector.layers[0].node_mlp[0].weight.grad
        g_bb = backbone.blocks[0].atom_self.attn.q_proj.weight.grad
        gn = torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        opt.zero_grad()

        dt_max = max(float(deltas[-1]["dtau"].abs().max()),
                     float(deltas[-1].get("dtheta", deltas[-1]["dtau"]).abs().max()))
        print(f"[step {step}] loss={parts['total']:.4f} "
              f"(prop={parts['prop']:.4f} mask={parts['mask']:.4f} "
              f"coord={parts['coord']:.4f} bond={parts['bond']:.4f}) "
              f"|dmax|={dt_max:.2e} "
              f"g_co_head={g_co_head:.2e} "
              f"g_co_body={0.0 if g_co_body is None else float(g_co_body.abs().max()):.2e} "
              f"g_bb={0.0 if g_bb is None else float(g_bb.abs().max()):.2e} "
              f"gnorm={float(gn):.2f} {time.time() - t0:.1f}s", flush=True)
        assert np.isfinite(parts["total"]), "loss 非有限"
        assert g_co_head > 0, "红线：修正器头部无梯度"
        assert g_bb is not None and float(g_bb.abs().max()) > 0, "骨干无梯度"
        if step >= 1:
            assert g_co_body is not None and float(g_co_body.abs().max()) > 0, \
                "主干第二步起应有梯度（zero-init 结构：第 0 步只到头）"

    print("[ok  ] 耦合管线 smoke 通过：前向 -> 四损失 -> 反向 -> 双模型更新，全链路通")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
