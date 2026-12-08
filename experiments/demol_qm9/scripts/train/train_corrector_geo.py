#!/usr/bin/env python
"""独立修正器几何监督探针（双头 A/B：--head torsion|xyz）。

目的（2026-12-02 与用户讨论定稿）：在耦合 20k 门控点火之前，单独回答
"坐标映射可不可学、哪种参数化好学"——
  头 A（--head xyz）：每原子 Δxyz 回归（Uni-Mol+ 式 / §28 参数化）；
  头 B（--head torsion）：Δτ+Δr/Δθ 经 Rodrigues 重建（耦合主线设计）。
两臂同主干（ConformerCorrector dim=256×14 层 + virtual node，~10.9M，
同 seed 逐参数同初始化）、同数据（rdkit8_full RDKit 构象 -> qm9_m3d_cache
DFT 内坐标标签，位置拉链由 CoupledDataset 校验）、同监督（每轮内坐标
(cosτ,sinτ)/键长/键角cos 掩码 MSE，与 CoupledTrainer._geometry_loss 同式）、
同 T=3 轮共享权重迭代、同 zero-init 起步、同优化配置。唯一变量 = 输出头。

判读基线（已在实验记录中锚定）：
  - 恒等基线：RDKit vs DFT 二面角差 ~39.8°（holdout 手术键集 ~40°）——
    修正器必须显著低于它，否则 = §28 恒等坍缩重演；
  - §26 小模型基线：0.7M 时 Δτ 残差 mean 56.4°（比恒等更差，越修越坏）；
  - 本探针只答"可学性/参数化"，任务级收益由 20k 耦合门控判（off-manifold
    惩罚 §19/§34 决定了冻结骨干评测只能当参考裁判）。

本脚本 = 训练 + val 几何指标（模型选择用）。holdout 终评（几何裁判 +
冻结 DeMol 功能裁判）见 scripts/eval/eval_corrector_geo.py 与
scripts/eval/eval_corrector_functional.py。

用法（repo 根目录，单卡）::

  CUDA_VISIBLE_DEVICES=0 python scripts/train_corrector_geo.py \
      --head torsion --out-dir runs/corrector_geo_torsion
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import asdict

# 直跑（scripts/train/ 下）与符号链接（scripts/ 根）两种布局都兼容
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE),
           os.path.dirname(os.path.dirname(_HERE))):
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

from demol.corrector import (  # noqa: E402
    ConformerCorrector,
    CorrectorConfig,
    batch_internal_coords,
    correct_conformation,
)
from demol.coupled import _masked_mse, build_coupled_loaders, kabsch_align  # noqa: E402
from demol.data import cycling_loader  # noqa: E402
from demol.trainer import EMA, TrainConfig, build_scheduler, set_seed  # noqa: E402
from run_common import describe_environment, make_logger, write_json  # noqa: E402


# --------------------------------------------------------------------------
# 几何损失与指标
# --------------------------------------------------------------------------
def geometry_loss(pos_rounds, pos_dft, plan, torsions_only=False):
    """每轮内坐标掩码 MSE（与 CoupledTrainer._geometry_loss 同式），
    返回 (total, parts)。两臂共用同一监督——这是 A/B 受控的前提。
    torsions_only 时 r/θ 被 Rodrigues 结构性冻结（常数项、无梯度），
    只留 tau 项。"""
    with torch.no_grad():
        lab = batch_internal_coords(pos_dft, plan)
    total = pos_dft.new_zeros((), dtype=pos_rounds[-1].dtype)
    parts = {"tau": 0.0, "blen": 0.0, "angle": 0.0}
    for pr in pos_rounds:
        ic = batch_internal_coords(pr, plan)
        lt = _masked_mse(ic["tau"], lab["tau"], plan["quad_mask"])
        if torsions_only:
            lb = la = torch.zeros((), dtype=lt.dtype, device=lt.device)
        else:
            lb = _masked_mse(ic["blen"], lab["blen"], plan["stretch_mask"])
            la = _masked_mse(ic["angle_cos"], lab["angle_cos"], plan["angle_mask"])
        total = total + lt + lb + la
        parts["tau"] += float(lt.detach())
        parts["blen"] += float(lb.detach())
        parts["angle"] += float(la.detach())
    n = len(pos_rounds)
    return total / n, {k: v / n for k, v in parts.items()}


def _tau_residual_deg(pos_pred, pos_dft, plan):
    """圆形二面角残差 |wrap(τ_pred − τ_dft)|（度），返回有效键上的 1D 张量。"""
    ic_p = batch_internal_coords(pos_pred, plan)["tau"]
    ic_t = batch_internal_coords(pos_dft, plan)["tau"]
    cos_d = (ic_p[..., 0] * ic_t[..., 0] + ic_p[..., 1] * ic_t[..., 1]).clamp(-1, 1)
    sin_d = ic_p[..., 1] * ic_t[..., 0] - ic_p[..., 0] * ic_t[..., 1]
    ang = torch.atan2(sin_d, cos_d).abs() * (180.0 / math.pi)
    return ang[plan["quad_mask"].bool()]


def _kabsch_rmsd(pos_pred, pos_dft, atom_mask):
    """逐分子 Kabsch 对齐后 RMSD（Å），返回 (B,) 张量。fp32（含 SVD）。"""
    aligned = kabsch_align(pos_pred.float(), pos_dft.float(), atom_mask)
    sq = ((aligned - pos_dft.float()).square().sum(-1)) * atom_mask.float()
    return torch.sqrt(sq.sum(1) / atom_mask.float().sum(1).clamp_min(1.0))


# --------------------------------------------------------------------------
# 训练器（轻量独立版：不挂 DeMol 骨干，纯几何监督）
# --------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", required=True, choices=("torsion", "xyz"),
                    help="输出头参数化（A/B 唯一变量）")
    ap.add_argument("--cache", default="data/qm9_m3d_rdkit8_full")
    ap.add_argument("--dft-cache", default="data/qm9_m3d_cache")
    ap.add_argument("--plans", default="data/qm9_m3d_cache_plans")
    ap.add_argument("--out-dir", default=None,
                    help="默认 runs/corrector_geo_<head>")
    # 训练配置（红线：全部显式，禁止依赖默认值）
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--total-steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--min-lr-ratio", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--amp", default="bf16", choices=("none", "bf16"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--corrector-dim", type=int, default=256)
    ap.add_argument("--corrector-layers", type=int, default=14)
    ap.add_argument("--torsions-only", action="store_true",
                    help="只修二面角（砍 Δr/Δθ 头与重建 op；r/θ 项从损失剔除）")
    ap.add_argument("--max-dxyz", type=float, default=0.5,
                    help="xyz 臂每轮每原子限幅（Å）")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-batches", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None, help="watchdog 续训（last.pt）")
    ap.add_argument("--max-steps-smoke", type=int, default=0,
                    help=">0 时只跑这么多步（smoke 用）")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir or f"runs/corrector_geo_{args.head}"
    total_steps = args.max_steps_smoke or args.total_steps

    set_seed(args.seed)
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    log, handle = make_logger(out_dir, enabled=True)

    cfg = CorrectorConfig(
        dim=args.corrector_dim, n_layers=args.corrector_layers,
        head_type=args.head, max_dxyz=args.max_dxyz,
        torsions_only=args.torsions_only)
    tcfg = TrainConfig(
        lr=args.lr, weight_decay=args.weight_decay,
        total_steps=total_steps, warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio, batch_size=args.batch_size,
        grad_clip=args.grad_clip, ema_decay=args.ema_decay,
        seed=args.seed, out_dir=out_dir)

    try:
        env = describe_environment(device)
        log(f"[info] 独立修正器几何探针 head={args.head} out={out_dir}")
        log(f"[info] env: {env}")
        log(f"[info] 修正器: dim={cfg.dim} layers={cfg.n_layers} "
            f"head={cfg.head_type} max_dxyz={cfg.max_dxyz} rounds={args.rounds}")
        log(f"[info] train: lr={tcfg.lr:g} wd={tcfg.weight_decay} "
            f"batch={tcfg.batch_size} total={tcfg.total_steps} "
            f"warmup={tcfg.warmup_steps} clip={tcfg.grad_clip} "
            f"ema={tcfg.ema_decay} amp={args.amp} seed={tcfg.seed}")
        log(f"[info] data: cache={args.cache} dft={args.dft_cache} "
            f"plans={args.plans} workers={args.num_workers}")
        write_json(os.path.join(out_dir, "config.json"), {
            "stage": "corrector_geo_probe",
            "args": vars(args),
            "corrector": asdict(cfg),
            "train": tcfg.to_dict(),
            "environment": env,
            "data": {"cache": os.path.abspath(args.cache),
                     "dft_cache": os.path.abspath(args.dft_cache),
                     "plans": os.path.abspath(args.plans)},
            "baselines": {"identity_dihedral_deg": 39.8,
                          "torsion_gnn_v2_0.7M_deg": 56.4},
        })

        datasets, loaders = build_coupled_loaders(
            args.cache, args.dft_cache, args.plans,
            batch_size=args.batch_size, num_workers=args.num_workers,
            seed=args.seed)
        log(f"[info] split sizes: train={len(datasets['train'])} "
            f"val={len(datasets['val'])} test={len(datasets['test'])}")

        model = ConformerCorrector(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        log(f"[info] 修正器参数 {n_params / 1e6:.2f} M（head={args.head}）")

        decay, no_decay = [], []
        for _, p in model.named_parameters():
            (no_decay if p.ndim <= 1 else decay).append(p)
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": tcfg.weight_decay},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=tcfg.lr, betas=tuple(tcfg.betas), eps=tcfg.eps)
        sched = build_scheduler(opt, tcfg)
        ema = EMA(model, tcfg.ema_decay) if tcfg.ema_decay > 0 else None

        start_step, best = 0, float("inf")
        if args.resume:
            payload = torch.load(args.resume, map_location="cpu",
                                 weights_only=False)
            model.load_state_dict(payload["model"])
            opt.load_state_dict(payload["optimizer"])
            sched.load_state_dict(payload["scheduler"])
            if ema is not None and payload.get("ema") is not None:
                ema.load_state_dict(payload["ema"])
                ema.shadow = {k: v.to(device) for k, v in ema.shadow.items()}
            start_step = int(payload["step"])
            best = float(payload.get("best", float("inf")))
            log(f"[info] 从 {args.resume} 恢复：step={start_step} "
                f"best={best:.4g}")

        def to_device(batch):
            out = {}
            for k, v in batch.items():
                if isinstance(v, dict):
                    out[k] = {kk: vv.to(device, non_blocking=True)
                              for kk, vv in v.items()}
                else:
                    out[k] = v.to(device, non_blocking=True)
            return out

        def save_ckpt(path):
            payload = {
                "model": model.state_dict(),
                "ema": ema.state_dict() if ema is not None else None,
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "step": step + 1,
                "best": best,
                "head": args.head,
                "corrector_config": asdict(cfg),
                "n_rounds": args.rounds,
            }
            tmp = path + ".tmp"
            torch.save(payload, tmp)
            os.replace(tmp, path)

        @torch.no_grad()
        def evaluate():
            """val 几何指标（EMA 权重）。best 判据 = tau_mean_deg（修正后）。"""
            if ema is not None:
                ema.copy_to(model)
            try:
                model.eval()
                loss_sum, n_b = 0.0, 0
                tau_all, id_tau_all = [], []
                rmsd_all, id_rmsd_all = [], []
                it = iter(loaders["val"])
                for _ in range(args.eval_batches):
                    try:
                        batch = next(it)
                    except StopIteration:
                        break
                    batch = to_device(batch)
                    plan = batch.pop("plan")
                    pos_dft = batch.pop("pos_dft").float()
                    atom_mask = batch["atom_mask"].bool()
                    pos0 = batch["pos"].float()
                    amp = (args.amp == "bf16" and device.startswith("cuda"))
                    with torch.autocast(device.split(":")[0],
                                        dtype=torch.bfloat16, enabled=amp):
                        pos_t, pos_rounds, _ = correct_conformation(
                            model, pos0, batch["atom_class"], atom_mask,
                            batch["bond_idx"], batch["bond_mask"],
                            batch["bond_class"], plan, n_rounds=args.rounds)
                        loss, _ = geometry_loss(pos_rounds, pos_dft, plan,
                                                torsions_only=args.torsions_only)
                    loss_sum += float(loss) * pos0.shape[0]
                    n_b += pos0.shape[0]
                    tau_all.append(_tau_residual_deg(
                        pos_t.float(), pos_dft, plan).cpu())
                    id_tau_all.append(_tau_residual_deg(
                        pos0, pos_dft, plan).cpu())
                    rmsd_all.append(_kabsch_rmsd(
                        pos_t, pos_dft, atom_mask).cpu())
                    id_rmsd_all.append(_kabsch_rmsd(
                        pos0, pos_dft, atom_mask).cpu())
            finally:
                model.train()
                if ema is not None:
                    ema.restore(model)
            tau = torch.cat(tau_all).numpy()
            id_tau = torch.cat(id_tau_all).numpy()
            rmsd = torch.cat(rmsd_all).numpy()
            id_rmsd = torch.cat(id_rmsd_all).numpy()
            return {
                "loss": loss_sum / max(1, n_b),
                "tau_mean_deg": float(tau.mean()),
                "tau_median_deg": float(np.median(tau)),
                "rmsd_mean": float(rmsd.mean()),
                "rmsd_median": float(np.median(rmsd)),
                "id_tau_mean_deg": float(id_tau.mean()),
                "id_tau_median_deg": float(np.median(id_tau)),
                "id_rmsd_mean": float(id_rmsd.mean()),
                "n": n_b,
            }

        # ---- 训练主循环 ----------------------------------------------------
        model.train()
        train_it = cycling_loader(loaders["train"])
        t0 = time.time()
        nan_streak = 0
        amp = (args.amp == "bf16" and device.startswith("cuda"))
        log(f"[info] 开始训练 step {start_step} -> {total_steps}")
        for step in range(start_step, total_steps):
            batch = to_device(next(train_it))
            plan = batch.pop("plan")
            pos_dft = batch.pop("pos_dft").float()
            atom_mask = batch["atom_mask"].bool()
            pos0 = batch["pos"].float()  # 探针输入 = 原始 RDKit（推理协议）

            with torch.autocast(device.split(":")[0], dtype=torch.bfloat16,
                                enabled=amp):
                pos_t, pos_rounds, _ = correct_conformation(
                    model, pos0, batch["atom_class"], atom_mask,
                    batch["bond_idx"], batch["bond_mask"],
                    batch["bond_class"], plan, n_rounds=args.rounds)
                loss, parts = geometry_loss(pos_rounds, pos_dft, plan,
                                            torsions_only=args.torsions_only)

            if not torch.isfinite(loss):
                nan_streak += 1
                log(f"[warn] step {step}: loss 非有限（{float(loss)}），"
                    f"跳过更新（连续 {nan_streak} 次）")
                opt.zero_grad(set_to_none=True)
                if nan_streak > 20:
                    raise RuntimeError("连续 20 步非有限 loss，中止")
                continue
            nan_streak = 0

            loss.backward()
            if tcfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               tcfg.grad_clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)

            if (step + 1) % args.log_every == 0:
                ips = (step + 1 - start_step) / max(1e-9, time.time() - t0)
                log(f"[step {step + 1}] loss={float(loss):.5f} "
                    f"tau={parts['tau']:.5f} blen={parts['blen']:.5f} "
                    f"angle={parts['angle']:.5f} "
                    f"lr={sched.get_last_lr()[0]:.3g} {ips:.1f} it/s")

            if (step + 1) % args.save_every == 0:
                save_ckpt(os.path.join(out_dir, "last.pt"))

            if (step + 1) % args.eval_every == 0 or (step + 1) == total_steps:
                m = evaluate()
                tag = ""
                if m["tau_mean_deg"] < best:
                    best = m["tau_mean_deg"]
                    save_ckpt(os.path.join(out_dir, "best.pt"))
                    tag = " *best"
                log(f"[eval {step + 1}] loss={m['loss']:.5f} "
                    f"tau={m['tau_mean_deg']:.2f}/{m['tau_median_deg']:.2f}° "
                    f"(id {m['id_tau_mean_deg']:.2f}/{m['id_tau_median_deg']:.2f}°) "
                    f"rmsd={m['rmsd_mean']:.3f}/{m['rmsd_median']:.3f} Å "
                    f"(id {m['id_rmsd_mean']:.3f} Å) n={m['n']}{tag}")
                save_ckpt(os.path.join(out_dir, "last.pt"))

        write_json(os.path.join(out_dir, "final_metrics.json"), {
            "head": args.head,
            "steps": total_steps,
            "best_val_tau_mean_deg": best,
            "final_val": m if total_steps > start_step else None,
            "wall_time_s": time.time() - t0,
        })
        log(f"[done] best val tau_mean={best:.3f}° "
            f"（恒等基线见 eval 日志 id 列；§26 基线 56.4°）")
    finally:
        handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
