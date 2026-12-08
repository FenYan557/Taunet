#!/usr/bin/env python
"""耦合 Trainer 出厂 smoke（CPU + 合成分子，不依赖服务器数据）。

验证清单（任一不过即退出码 1）：
  1. kabsch_align 行向量约定的数值正确性（随机旋转+平移可还原）；
  2. sample_curriculum：label_prob=0/1 强制分支的语义 + 默认配比下
     RDKit 支占比 ≈ 0.1；
  3. CoupledDataset/coupled_collate：mol_id→DFT 行映射、plan 附带、
     pos_dft 与 DFT cache 逐元素一致；
  4. CoupledTrainer 全链路：fit 几步（总损失+几何辅助损失有限、修正器
     头拿到梯度且参数更新）、evaluate 走修正器前向、checkpoint 存取往返
     （含 corrector 与 ema_corrector）一致。

用法（repo 根目录）::

    python scripts/train/smoke_coupled_trainer.py
"""
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

for _stream in (sys.stdout, sys.stderr):
    _reconfigure = getattr(_stream, "reconfigure", None)
    if _reconfigure is not None:
        try:
            _reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass

import numpy as np  # noqa: E402
import torch  # noqa: E402

from demol.corrector import ConformerCorrector, CorrectorConfig  # noqa: E402
from demol.coupled import (  # noqa: E402
    CoupledDataset,
    CoupledTrainer,
    CurriculumConfig,
    aa_mask_from_pos,
    build_coupled_loaders,
    kabsch_align,
    sample_curriculum,
)
from demol.data import cycling_loader, fit_standardizer  # noqa: E402
from demol.losses import LossConfig  # noqa: E402
from demol.model import DeMol, DeMolConfig  # noqa: E402
from demol.qm9 import write_cache  # noqa: E402
from demol.trainer import TrainConfig, set_seed  # noqa: E402
from smoke_test import _build_temp_cache, _cleanup, _scratch_dir, synthetic_records  # noqa: E402

FAILED = []


def check(name: str, ok: bool, detail: str = ""):
    tag = "ok  " if ok else "FAIL"
    print(f"[{tag}] {name}" + (f"  {detail}" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def check_kabsch() -> None:
    rng = np.random.default_rng(0)
    P = torch.from_numpy(rng.normal(size=(4, 11, 3))).float()
    P = P - P.mean(dim=1, keepdim=True)
    A = torch.from_numpy(rng.normal(size=(4, 3, 3))).float()
    Qr, _ = torch.linalg.qr(A)                     # 随机旋转（可能带反射，无碍）
    t = torch.from_numpy(rng.normal(size=(4, 1, 3))).float()
    Q = P @ Qr + t
    mask = torch.ones(4, 11, dtype=torch.bool)
    err = float((kabsch_align(P, Q, mask) - Q).abs().max())
    check("kabsch_align 还原随机旋转+平移", err < 1e-4, f"max err={err:.3e}")


def check_curriculum() -> None:
    torch.manual_seed(0)
    B, N = 64, 8
    pos_r = torch.randn(B, N, 3)
    pos_d = pos_r + 0.05 * torch.randn(B, N, 3)    # 同分子、几何微扰
    mask = torch.ones(B, N, dtype=torch.bool)
    w = mask.unsqueeze(-1).float()

    # 强制全 RDKit 支：输出 ≡ 零质心 RDKit
    out_r = sample_curriculum(pos_r, pos_d, mask,
                              CurriculumConfig(label_prob=0.0, mid_prob=0.0))
    zc_r = (pos_r - (pos_r * w).sum(1, keepdim=True) / N)
    check("课程 RDKit 支恒等（零质心）",
          float((out_r - zc_r).abs().max()) < 1e-6)

    # 强制全 DFT 支：输出 − 零质心 DFT 的残差 std ≈ noise
    noise = 1.0
    out_d = sample_curriculum(pos_r, pos_d, mask,
                              CurriculumConfig(label_prob=1.0, noise=noise))
    zc_d = pos_d - (pos_d * w).sum(1, keepdim=True) / N
    resid_std = float((out_d - zc_d).std())
    check("课程 DFT 支残差 std ≈ noise", abs(resid_std - noise) < 0.08,
          f"std={resid_std:.3f} (noise={noise})")

    # 默认配比：RDKit 支占比 ≈ 1 − 0.8 − 0.1 = 0.1
    torch.manual_seed(1)
    big_r = torch.randn(4000, N, 3)
    big_d = big_r + 0.05 * torch.randn(4000, N, 3)
    out = sample_curriculum(big_r, big_d, torch.ones(4000, N, dtype=torch.bool),
                            CurriculumConfig())
    zc_br = big_r - big_r.mean(1, keepdim=True)
    frac_rdkit = float(((out - zc_br).abs().amax(dim=(1, 2)) < 1e-6).float().mean())
    check("默认课程 RDKit 支占比 ≈ 0.1", abs(frac_rdkit - 0.1) < 0.03,
          f"frac={frac_rdkit:.3f}")
def _build_dft_cache(records: list[dict]) -> str:
    """同一份合成分子的"DFT 视图"：刚性旋转+平移 + 0.05 Å 微扰，feats/标签不变。"""
    rng = np.random.default_rng(123)
    dft_dir = _scratch_dir("demol_coupled_dft_")
    dft_records = []
    for rec in records:
        A = rng.normal(size=(3, 3))
        Q, _ = np.linalg.qr(A)
        pos = rec["pos"] @ Q + rng.normal(size=(1, 3)) + 0.05 * rng.normal(size=rec["pos"].shape)
        dft_records.append({
            "index": rec["index"], "feats": rec["feats"], "targets": rec["targets"],
            "raw": rec["raw"], "edges": rec["edges"],
            "pos": pos.astype(np.float32), "z": rec["z"],
        })
    write_cache(dft_records, dft_dir)
    return dft_dir


def _build_plans(dft_dir: str) -> str:
    env = {**os.environ, "PYTHONPATH": _ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")}
    proc = subprocess.run(
        [sys.executable, os.path.join(_ROOT, "scripts", "data", "build_surgery_plans.py"),
         "--cache", dft_dir],
        env=env, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise SystemExit("[err ] build_surgery_plans 失败")
    return dft_dir.rstrip("/\\") + "_plans"


def check_trainer() -> None:
    set_seed(42)
    rdkit_dir, records = _build_temp_cache(n_mols=16, seed=7)
    dft_dir = _build_dft_cache(records)
    plan_dir = _build_plans(dft_dir)
    run_dir = _scratch_dir("demol_coupled_run_")
    datasets = {}
    try:
        # ---- 3. CoupledDataset 映射 -------------------------------------
        ds = CoupledDataset(rdkit_dir, dft_dir, plan_dir, split_ids=(0,))
        datasets["train"] = ds
        item = ds[0]
        row = int(ds.rows[0])
        drow = int(ds.row_to_dft[row])
        a0 = int(ds.dft_arrays["atom_offsets"][drow])
        a1 = int(ds.dft_arrays["atom_offsets"][drow + 1])
        ref = np.asarray(ds.dft_arrays["pos"][a0:a1], dtype=np.float32)
        check("CoupledDataset pos_dft 与 DFT cache 逐元素一致",
              bool(np.array_equal(item["pos_dft"], ref)))
        check("CoupledDataset 附带 plan 且原子数一致",
              item["plan"]["n"] == item["n"]
              and item["plan"]["quad_atoms"].shape[1] == 4)
        n_rot = int(np.diff(ds.plans["quad_offsets"]).sum())
        print(f"[info] 合成集可旋转键总数={n_rot}", flush=True)

        datasets_all, loaders = build_coupled_loaders(
            rdkit_dir, dft_dir, plan_dir, batch_size=4)
        datasets.update(datasets_all)

        # ---- 4. CoupledTrainer 全链路 -----------------------------------
        model_cfg = DeMolConfig(n_layers=2, d_atom=64, d_bond=64, n_heads=4,
                                n_kernels=16, ffn_mult=1)
        model = DeMol(model_cfg)
        corrector = ConformerCorrector(CorrectorConfig(dim=32, n_layers=2))
        train_cfg = TrainConfig(
            total_steps=4, warmup_steps=1, batch_size=4, lr=1e-3,
            log_every=1, eval_every=2, save_every=2, amp="none",
            ema_decay=0.99, out_dir=run_dir,
        )
        std = fit_standardizer(datasets["train"])
        trainer = CoupledTrainer(
            model, corrector, train_cfg, LossConfig(),
            standardizer=std, n_rounds=2, device="cpu",
        )
        head_w = trainer.corrector_raw.head_dtau[-1].weight.detach()
        check("修正器头 zero-init 起步", float(head_w.abs().max()) == 0.0)

        logs: list[str] = []
        result = trainer.fit(cycling_loader(loaders["train"]), loaders["val"],
                             log_fn=logs.append)
        check("fit 跑满 total_steps", result["steps"] == 4,
              f"steps={result['steps']}")
        check("日志含几何辅助损失", any("geom=" in line for line in logs))
        check("修正器头参数已更新（非零）",
              bool(torch.isfinite(head_w).all()) and float(head_w.abs().max()) > 0.0,
              f"max|w|={float(head_w.abs().max()):.3e}")
        metrics = trainer.evaluate(loaders["val"])
        check("evaluate 返回 mae/loss",
              "mae" in metrics and np.isfinite(metrics["loss"]))

        ckpt = os.path.join(run_dir, "roundtrip.pt")
        trainer.save_checkpoint(ckpt)
        trainer2 = CoupledTrainer(
            DeMol(model_cfg), ConformerCorrector(CorrectorConfig(dim=32, n_layers=2)),
            train_cfg, LossConfig(), standardizer=std, n_rounds=2, device="cpu",
        )
        trainer2.load_checkpoint(ckpt)
        same = all(
            torch.equal(a, b)
            for (ka, a), (kb, b) in zip(
                trainer.corrector_raw.state_dict().items(),
                trainer2.corrector_raw.state_dict().items())
        ) and all(
            torch.equal(a, b)
            for a, b in zip(trainer.raw_model.state_dict().values(),
                            trainer2.raw_model.state_dict().values())
        )
        check("checkpoint 往返（骨干+修正器+EMA）一致",
              same and trainer2.step == trainer.step
              and trainer2.ema_corrector is not None)
    finally:
        _cleanup([rdkit_dir, dft_dir, plan_dir, run_dir], datasets.values())


def main() -> int:
    check_kabsch()
    check_curriculum()
    check_trainer()
    if FAILED:
        print(f"\n[FAIL] {len(FAILED)} 项未过: {FAILED}", flush=True)
        return 1
    print("\n[ok  ] 耦合 Trainer smoke 全部通过", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
