#!/usr/bin/env python
"""耦合模型（骨干+修正器）零样本 PCQ valid 评估——20k 门控的裁判脚本。

协议与 ``eval_pcq_zeroshot.py`` 完全一致（同 cache、同 split、同词表降级、
同 standardizer 反归一化、报 gap MAE meV），唯一区别：骨干前向之前先跑
修正器 T 轮（输入 = cache 里的 RDKit 构象，无课程、无噪声），aa_mask 按
pos_T 现算。对照数字：纯 RDKit8 L8 零样本 **299.8 meV**。

检查点：耦合 run 的 best.pt/last.pt（含 ``corrector``/``ema_corrector`` 键，
由 CoupledTrainer 的 checkpoint 钩子写入；EMA 优先，与基线口径一致）。

用法（单卡）::

    ~/yangsensen/venvs/demol/bin/python scripts/eval_pcq_zeroshot_coupled.py \
        --ckpt runs/coupled_rdkit8_L8_gate20k/best.pt \
        --cache-dir data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
        --split val --batch-size 128
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from demol.corrector import (  # noqa: E402
    ConformerCorrector,
    CorrectorConfig,
    collate_plans,
    correct_conformation,
    load_plan_arrays,
    plan_row,
)
from demol.coupled import aa_mask_from_pos  # noqa: E402
from demol.losses import TargetStandardizer  # noqa: E402
from demol.model import DeMol, DeMolConfig  # noqa: E402
from demol.pcq import VocabDowngradeDataset  # noqa: E402
from demol.qm9 import QM9Dataset, TARGET_NAMES, qm9_collate  # noqa: E402
from run_common import resolve_device  # noqa: E402

GAP_INDEX = TARGET_NAMES.index("gap")       # 4


class _PlanWrap(torch.utils.data.Dataset):
    """VocabDowngradeDataset + 按行号附带手术计划。"""

    def __init__(self, inner, rows: np.ndarray, plans: dict):
        self.inner = inner
        self.rows = rows          # 底层 QM9Dataset.rows（k -> cache 行号）
        self.plans = plans

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, k: int) -> dict:
        item = self.inner[int(k)]
        item["plan"] = plan_row(self.plans, int(self.rows[int(k)]))
        return item


def _collate(items: list[dict]) -> dict:
    base = qm9_collate(items)
    base["plan"] = collate_plans([it["plan"] for it in items],
                                 int(base["atom_mask"].shape[1]))
    return base


@torch.no_grad()
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="耦合 run 的 best.pt / last.pt")
    ap.add_argument("--cache-dir", default="data/pcq_cache_v2")
    ap.add_argument("--plans", default="data/pcq_cache_v2_plans")
    ap.add_argument("--split", choices=("train", "val"), default="val")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=None,
                    help="修正器轮数（默认读 ckpt 里的 n_rounds）")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if "corrector" not in payload:
        raise SystemExit(f"[err ] {args.ckpt} 没有 corrector 键，"
                         "不是 CoupledTrainer 的检查点")

    model = DeMol(DeMolConfig.from_dict(payload["model_config"]))
    # 与基线口径一致：EMA 优先（ema_corrector 与 ema 必须配对使用）
    bb_weights = payload.get("ema", payload.get("model"))
    model.load_state_dict(bb_weights, strict=False)
    model.to(device).eval()

    corrector = ConformerCorrector(CorrectorConfig(**{
        k: v for k, v in payload["corrector_config"].items()
        if k in CorrectorConfig.__dataclass_fields__}))
    co_weights = payload.get("ema_corrector", payload["corrector"])
    corrector.load_state_dict(co_weights, strict=False)
    corrector.to(device).eval()
    # args.rounds 允许显式 0（T=0 消融：骨干直读，隔离修正器的推理期贡献）；
    # 不能用 `args.rounds or ...`——0 会被 or 吞掉
    n_rounds = int(payload.get("n_rounds", 3)) if args.rounds is None else args.rounds
    used_ema = "ema" in payload and "ema_corrector" in payload

    std = payload.get("standardizer")
    if std is None:
        sibling = os.path.join(os.path.dirname(os.path.abspath(args.ckpt)),
                               "standardizer.json")
        import json
        with open(sibling, encoding="utf-8") as fh:
            std = json.load(fh)
    standardizer = TargetStandardizer(np.asarray(std["mean"]), np.asarray(std["std"]))
    print(f"[info] ckpt step={payload.get('step')} rounds={n_rounds} "
          f"ema={used_ema} 修正器 "
          f"{sum(p.numel() for p in corrector.parameters()) / 1e6:.2f}M")

    base = QM9Dataset(args.cache_dir,
                      split_ids=(0 if args.split == "train" else 1,))
    plans = load_plan_arrays(args.plans)
    dataset = _PlanWrap(VocabDowngradeDataset(base), base.rows, plans)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, collate_fn=_collate)

    preds, gts = [], []
    seen = 0
    for batch in loader:
        plan = batch.pop("plan")
        batch = {k: v.to(device) for k, v in batch.items()}
        plan = {k: v.to(device) for k, v in plan.items()}
        atom_mask = batch["atom_mask"].bool()
        pos_t, _, _ = correct_conformation(
            corrector, batch["pos"].float(), batch["atom_class"], atom_mask,
            batch["bond_idx"], batch["bond_mask"], batch["bond_class"],
            plan, n_rounds=n_rounds)
        aa_mask = aa_mask_from_pos(pos_t.float(), batch["bond_gt"].bool(),
                                   atom_mask)
        out = model({**batch, "pos": pos_t, "aa_mask": aa_mask},
                    mask_ratio=0.0, coord_noise=0.0)
        pred_z = out["prop"][:, GAP_INDEX].float().cpu().numpy()
        pred_mev = pred_z * standardizer.std[GAP_INDEX] + standardizer.mean[GAP_INDEX]
        preds.append(pred_mev / 1000.0)
        gts.append(batch["targets"][:, 0].float().cpu().numpy())
        seen += len(pred_mev)
        if seen % (args.batch_size * 40) < args.batch_size:
            print(f"[prog] {seen} mols", flush=True)
        if args.limit and seen >= args.limit:
            break
    pred = np.concatenate(preds)
    gt = np.concatenate(gts)
    if args.limit:
        pred, gt = pred[: args.limit], gt[: args.limit]

    mae_ev = float(np.abs(pred - gt).mean())
    naive_mae_ev = float(np.abs(gt - gt.mean()).mean())
    print(f"[eval] split={args.split} n={len(gt)} rounds={n_rounds}")
    print(f"[eval] 耦合零样本 gap MAE = {mae_ev * 1000:.1f} meV "
          f"（纯 RDKit8 L8 对照 299.8 meV）")
    print(f"[eval] 平凡基线（预测均值）MAE = {naive_mae_ev:.4f} eV")
    print(f"[eval] 预测分布: mean={pred.mean():.3f} std={pred.std():.3f} eV")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
