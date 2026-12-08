#!/usr/bin/env python
"""TauNet（τ 网）机制探针训练脚本（2026-12-03）。

用法（服务器，4 卡 DDP）：
    torchrun --nproc_per_node=4 --master_port=29580 scripts/train/run_taunet.py \
        --cache data/pcq_cache_pairs132k \
        --dftpos data/pcq/pairs132k_dftpos.npz \
        --plans data/pcq_cache_pairs132k_plans \
        --out-dir runs/taunet_probe \
        --steps 20000 --batch-size 128 --lr 1e-3 ...

训练 = 两项 loss（|Δgap| + λ|Δτ_cum − 真值|），R 轮闭环（默认 R=1），
lr 线性 warmup + 线性衰减到 0，bf16 autocast，EMA(0.999) 随 ckpt 保存。
评测 = 四臂机制判决矩阵（A/B/C/D + Δτ 留出精度 + 税回收率），
eval_every 步触发（rank0，raw 权重）；训练结束额外做 EMA 双读数 +
rounds 0..3 扫描，写 final_metrics.json（chain 完成哨兵）。

显式配置声明（红线 §35）：全部超参由本脚本 CLI 传入并 dump 进
out_dir/config.json；预设只此一份，不存在别处默认值。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
import sys

# 直跑（scripts/train/ 下）与符号链接（scripts/ 根）两种布局都兼容。
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE),
           os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.distributed as dist

from demol.taunet import (
    TauNet,
    TauNetConfig,
    TauPairDataset,
    angle_wrap,
    eval_arms,
    taunet_collate,
    taunet_loss,
)
from demol.corrector import batch_torsion_cossin


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TauNet probe trainer")
    # 数据（PCQ pairs132k 原子对齐配对）
    p.add_argument("--cache", required=True)
    p.add_argument("--dftpos", required=True)
    p.add_argument("--plans", required=True)
    p.add_argument("--plane-plans", default="",
                   help="面计划目录（build_plane_plans.py 产物）。给了则进"
                        "面间角臂：状态=有向 θ（可加），特征=[cos2θ,|sin2θ|,"
                        "面描述符]+同面注意力偏置，loss=轨道 |α(θ)−α(θ_tgt)|；"
                        "纯表示臂配 --rounds 0 --lambda-tau 0，修正臂配 "
                        "--rounds 3 --lambda-tau 20")
    p.add_argument("--val-mod", type=int, default=50)
    p.add_argument("--subset", type=int, default=0,
                   help="训练集子集行数（0=train carve 全量）")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    # 模型（显式，逐项）
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ffn-mult", type=int, default=2)
    p.add_argument("--rbf", type=int, default=16)
    p.add_argument("--th-fourier", type=int, default=4)
    p.add_argument("--spd-cap", type=int, default=8)
    p.add_argument("--max-dtau-deg", type=float, default=60.0)
    p.add_argument("--plane-dir-dft", action="store_true",
                   help="学长方案'DFT 定方向'（仅 plane-plans 臂）：修正方向"
                        "固定 = DFT 系统偏好 −sign(wrap_p180 θ)（§53 全平面型"
                        "更共面），模型只学步长幅度 sigmoid(head)×限幅；"
                        "配 --dtau-cap-end-deg 余弦退火 = 先大修后小修")
    p.add_argument("--dtau-cap-end-deg", type=float, default=0.0,
                   help="0=关；>0 = 每轮限幅从 --max-dtau-deg 余弦退火到该值"
                        "（随训练步数，先大修后小修）；eval/终判用终态限幅"
                        "（ckpt cfg 记录保存时刻值）")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.0)
    # 优化
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--lambda-tau", type=float, default=20.0)
    p.add_argument("--lambda-gap", type=float, default=1.0,
                   help="gap 损失权重；0=纯 Δτ 修正器（gap 头不学习，"
                        "模型只负责把输入几何的 τ 修向 DFT）")
    p.add_argument("--vm-k", type=int, default=0,
                   help=">0 = Δτ 头改 von Mises 混合分布（K 分量），τ loss 换"
                        " NLL（lambda-tau 变 NLL 权重），eval 加 E 臂（高置信"
                        "选择性修正）+ 后验锐度诊断")
    p.add_argument("--detach-dtau-gap", action="store_true",
                   help="gap loss 不回传修正头（修正只背 Δτ 监督的锅）")
    p.add_argument("--mix-dft-prob", type=float, default=0.0,
                   help="训练期输入混合：每个样本以该概率改用 DFT 几何输入"
                        "（坐标+τ 全换 DFT，gap 标签不变；0=纯 RDKit 输入）")
    p.add_argument("--input-curriculum", choices=["", "uni811"], default="",
                   help="uni811 = Uni-Mol+ 式输入课程 0.8 DFT+noise(1.0A) / "
                        "0.1 插值(0.4~0.6, Kabsch 对齐) / 0.1 RDKit"
                        "（coupled.sample_curriculum 现成实现；与 "
                        "--mix-dft-prob 互斥）。τ 与输入几何现场重算保持一致，"
                        "Δτ 监督目标逐样本改为 wrap(τ_DFT − τ_输入)")
    p.add_argument("--atom-feat", action="store_true",
                   help="键节点加端点原子类型嵌入（A1，Whitney 充分构造；"
                        "纯表示增强，参数仅 +4K）")
    p.add_argument("--atom-graph", action="store_true",
                   help="双图：加原子通道 + 原子/键 cross-attn（DeMol 式拓扑，"
                        "几何仍走内坐标特征；通常与 --atom-feat 同开）")
    p.add_argument("--eucl-feat", action="store_true",
                   help="原子图 self-attn 加欧氏距离 RBF 偏置（穿空间三维上下文，"
                        "补拓扑 SPD 看不到的非键信息；需 --atom-graph；§56 ②）")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--amp", choices=["bf16", "off"], default="bf16")
    # 节奏
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--val-max-batches", type=int, default=0, help="0=val 全量")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--resume", default="")
    p.add_argument("--smoke", action="store_true",
                   help="小步数自测（覆盖 steps/eval/save 节奏）")
    return p.parse_args()


def lr_mult(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    return max(0.0, 1.0 - (step - warmup) / max(total - warmup, 1))


def main() -> None:
    args = parse_args()
    if args.input_curriculum and args.mix_dft_prob > 0.0:
        raise ValueError("--input-curriculum 与 --mix-dft-prob 互斥")
    if args.plane_plans and args.input_curriculum:
        raise ValueError("--plane-plans 暂不支持 --input-curriculum"
                         "（课程几何上面间角需重算，未实现）")
    if args.plane_dir_dft and not args.plane_plans:
        raise ValueError("--plane-dir-dft 仅支持面间角臂（需 --plane-plans）")
    if args.dtau_cap_end_deg > 0 and args.dtau_cap_end_deg >= args.max_dtau_deg:
        raise ValueError("--dtau-cap-end-deg 必须小于 --max-dtau-deg（退火向下）")
    if args.smoke:
        args.steps = min(args.steps, 60)
        args.eval_every = min(args.eval_every, 30)
        args.save_every = min(args.save_every, 30)
        args.warmup = min(args.warmup, 10)
        if not args.subset:
            args.subset = 1024

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world > 1
    if distributed:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    is_main = rank == 0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if is_main:
        os.makedirs(args.out_dir, exist_ok=True)

    # ---- 数据 ----
    t0 = time.time()
    train_ds = TauPairDataset(args.cache, args.dftpos, args.plans,
                              split_ids=(0,), carve="train",
                              val_mod=args.val_mod, subset=args.subset,
                              plane_plan_dir=args.plane_plans or None)
    val_ds = TauPairDataset(args.cache, args.dftpos, args.plans,
                            split_ids=(0,), carve="val", val_mod=args.val_mod,
                            plane_plan_dir=args.plane_plans or None)
    gap_all = np.asarray(
        train_ds.arrays["targets"][train_ds.rows], dtype=np.float64
    ).reshape(-1)
    gap_mean = float(gap_all.mean() * 1000.0)   # meV
    gap_std = float(max(gap_all.std() * 1000.0, 1.0))
    if is_main:
        print(f"[data] train={len(train_ds)} val={len(val_ds)} "
              f"gap_mean={gap_mean:.1f}meV gap_std={gap_std:.1f}meV "
              f"({time.time() - t0:.1f}s)", flush=True)

    sampler = None
    generator = None
    if distributed:
        from torch.utils.data.distributed import DistributedSampler

        sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank,
                                     shuffle=True, seed=args.seed,
                                     drop_last=True)
    else:
        generator = torch.Generator().manual_seed(args.seed)
    common = dict(collate_fn=taunet_collate, num_workers=args.num_workers,
                  persistent_workers=args.num_workers > 0,
                  pin_memory=True)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=sampler is None,
        sampler=sampler, drop_last=True, generator=generator, **common)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=256, shuffle=False, **common)

    # ---- 模型 ----
    cfg = TauNetConfig(
        dim=args.dim, n_layers=args.layers, n_heads=args.heads,
        ffn_mult=args.ffn_mult, n_rbf=args.rbf,
        n_th_fourier=args.th_fourier, spd_cap=args.spd_cap,
        max_dtau_deg=args.max_dtau_deg, lambda_tau=args.lambda_tau,
        lambda_gap=args.lambda_gap,
        vm_k=args.vm_k,
        rounds=args.rounds, dropout=args.dropout,
        detach_dtau_gap=args.detach_dtau_gap,
        atom_feat=args.atom_feat,
        atom_graph=args.atom_graph,
        eucl_feat=args.eucl_feat,
        plane_tau=bool(args.plane_plans),
        plane_dir_dft=args.plane_dir_dft,
    )
    model = TauNet(cfg).to(device)
    model.gap_mean.fill_(gap_mean)
    model.gap_std.fill_(gap_std)
    n_params = sum(p.numel() for p in model.parameters())
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], broadcast_buffers=True,
            find_unused_parameters=(args.rounds == 0 or args.atom_graph))
            # rounds=0 = 纯表示臂，Δτ 头不进 loss（unused params 合法）
    if is_main:
        cfg.save(os.path.join(args.out_dir, "config.json"))
        with open(os.path.join(args.out_dir, "config.json"), "a",
                  encoding="utf-8") as f:
            json.dump({"args": vars(args), "n_params": n_params,
                       "gap_mean_meV": gap_mean, "gap_std_meV": gap_std,
                       "n_train": len(train_ds), "n_val": len(val_ds)},
                      f, ensure_ascii=False, indent=2)
        print(f"[model] params={n_params / 1e6:.2f}M cfg -> config.json",
              flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    raw = model.module if distributed else model
    ema = {k: v.detach().clone().float()
           for k, v in raw.state_dict().items()
           if v.dtype.is_floating_point}

    step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu")
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        ema.update({k: v.clone() for k, v in ck["ema"].items()})
        step = int(ck["step"])
        if is_main:
            print(f"[resume] {args.resume} step={step}", flush=True)

    def save_ckpt(tag: str) -> None:
        if not is_main:
            return
        torch.save({
            "model": raw.state_dict(),
            "ema": ema,
            "opt": opt.state_dict(),
            "step": step,
            "cfg": vars(cfg) if not isinstance(vars(cfg), dict) else vars(cfg),
            "args": vars(args),
        }, os.path.join(args.out_dir, f"{tag}.pt"))

    amp_enabled = args.amp == "bf16"
    model.train()
    t_train = time.time()
    running = {"loss": 0.0, "l_gap": 0.0, "l_tau": 0.0, "n": 0}

    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(step)
        for batch in train_loader:
            if step >= args.steps:
                break
            batch = {k: v.to(device, non_blocking=True)
                     for k, v in batch.items()}
            geom_pos, tau0 = None, None
            if args.mix_dft_prob > 0.0:
                # 学长假设判决臂：C 臂惩罚可能是"只见过 RDKit 输入"的专业化
                # 伪影。混合输入训练后重读 C−A / D−A / A 三数即判。
                sw = (torch.rand(batch["pos"].shape[0], device=device)
                      < args.mix_dft_prob)
                geom_pos = torch.where(sw.view(-1, 1, 1),
                                       batch["pos_dft"], batch["pos"])
                if args.plane_plans:
                    # 面臂：状态 = 有向 θ；DFT 输入样本初态换 θ_tgt
                    # （= DFT 几何的面间角，与输入坐标一致；mix 的 Δτ 失配
                    # 瑕疵在 plane 模式天然消失）
                    tau0 = torch.where(sw.view(-1, 1),
                                       batch["theta_tgt"], batch["theta_in"])
                    # §53 零和修复：轨道 loss 只监督 RDKit 输入样本
                    #（DFT 输入样本目标≡输入，任何移动都被罚，与 RDKit 半边
                    # 的收益精确抵消 -> 修正器塌零）。gap loss 不动（mix50
                    # 的分布覆盖收益保留）。
                    batch["tau_sup_mask"] = ((~sw).float().view(-1, 1)
                                             * batch["theta_tgt_mask"].float())
                else:
                    tau0 = torch.where(sw.view(-1, 1, 1),
                                       batch["tau_cs_dft"], batch["tau_cs"])
                    # §53 零和修复（quad-τ 版，12-08 双图臂）：Δτ loss 只
                    # 监督 RDKit 输入样本（DFT 输入样本 dtau_target 失配，
                    # 任何移动都被罚 -> 塌零）；gap loss 不动保留 mix50。
                    batch["tau_sup_mask"] = ((~sw).float().view(-1, 1)
                                             * batch["quad_mask"].float())
            elif args.input_curriculum == "uni811":
                # Uni-Mol+ 式输入课程（8:1:1）：输入几何现场采样，τ 与 Δτ
                # 监督目标跟随输入几何重算（逐样本语义正确；mix50 臂的
                # dtau_target 对 DFT 输入样本是失配的，这里修掉）。
                # 注意：sample_curriculum 内部有 SVD，必须在 autocast 外。
                from demol.coupled import CurriculumConfig, sample_curriculum
                geom_pos = sample_curriculum(
                    batch["pos"].float(), batch["pos_dft"].float(),
                    batch["atom_mask"], CurriculumConfig())
                tau0 = torch.stack(
                    batch_torsion_cossin(geom_pos, batch["quads"]), -1)
                tau0 = tau0 * batch["quad_mask"].unsqueeze(-1).float()
                batch = {**batch, "dtau_target": angle_wrap(
                    torch.atan2(batch["tau_cs_dft"][..., 1],
                                batch["tau_cs_dft"][..., 0])
                    - torch.atan2(tau0[..., 1], tau0[..., 0]))
                    * batch["quad_mask"].float()}
            m = lr_mult(step, args.warmup, args.steps)
            for g in opt.param_groups:
                g["lr"] = args.lr * m
            if args.dtau_cap_end_deg > 0.0:
                # 学长方案：步长限幅余弦退火（先大修一下，再慢慢变小）。
                # cap(t) = end + (start−end)·(1+cos(π t/T))/2；直接改
                # raw.cfg（dtau_head/_dtau_plane_dir 每步现读），ckpt 的
                # cfg 记录保存时刻值，终态 last.pt 即终态限幅（eval 一致）。
                frac = 0.5 * (1.0 + math.cos(math.pi * step / args.steps))
                raw.cfg.max_dtau_deg = (
                    args.dtau_cap_end_deg
                    + (args.max_dtau_deg - args.dtau_cap_end_deg) * frac)
            with torch.autocast("cuda", torch.bfloat16, enabled=amp_enabled):
                out = model(batch, rounds=cfg.rounds,
                            geom_pos=geom_pos, tau0=tau0)
                loss, parts = taunet_loss(out, batch, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               args.grad_clip)
            opt.step()
            with torch.no_grad():
                sd = raw.state_dict()
                for k, v in ema.items():
                    v.mul_(args.ema_decay).add_(
                        sd[k].float(), alpha=1.0 - args.ema_decay)
            running["loss"] += (cfg.lambda_gap * parts["l_gap"]
                                + cfg.lambda_tau * parts["l_tau"])
            running["l_gap"] += parts["l_gap"]
            running["l_tau"] += parts["l_tau"]
            running["n"] += 1
            step += 1

            if is_main and step % args.log_every == 0:
                n = running["n"]
                sps = n / max(time.time() - t_train, 1e-6)
                print(f"[train] step={step} loss={running['loss'] / n:.1f} "
                      f"l_gap={running['l_gap'] / n:.1f} "
                      f"l_tau={running['l_tau'] / n:.4f} lr={args.lr * m:.2e} "
                      f"{sps:.1f} it/s"
                      + (f" cap={raw.cfg.max_dtau_deg:.1f}deg"
                         if args.dtau_cap_end_deg > 0 else ""), flush=True)
                running = {k: 0.0 for k in ("loss", "l_gap", "l_tau")}
                running["n"] = 0
                t_train = time.time()

            if step % args.save_every == 0:
                save_ckpt("last")

            if step % args.eval_every == 0 and is_main:
                res = eval_arms(raw, val_loader, device, rounds=cfg.rounds,
                                max_batches=args.val_max_batches,
                                amp=amp_enabled)
                msg = ("[eval] step={} A={arm_A_mae:.1f} B={arm_B_mae:.1f} "
                       "C={arm_C_mae:.1f} D={arm_D_mae:.1f} "
                       "dtau_err={dtau_err_deg:.1f}deg "
                       "dtau_abs={dtau_abs_deg:.1f}deg "
                       "tax_recovery={tax_recovery:.3f}").format(step, **res)
                if "vm_nll" in res:
                    msg += (" nll={vm_nll:.3f}(floor={vm_nll_floor:.3f}) "
                            "wmax={vm_wmax:.2f} kappa={vm_kappa_dom:.1f} "
                            "conf={vm_frac_conf:.2f} "
                            "E={arm_E_mae:.1f}").format(**res)
                print(msg, flush=True)
                model.train()

    save_ckpt("last")

    # ---- 终判：last + EMA 双读数，rounds 0..3 扫描，写 final_metrics.json ----
    if is_main:
        final: dict[str, dict] = {}
        for tag in ("last", "ema"):
            if tag == "ema":
                backup = copy.deepcopy(raw.state_dict())
                sd = raw.state_dict()
                for k, v in ema.items():
                    sd[k].copy_(v.to(sd[k].dtype))
            for r in range(4):
                res = eval_arms(raw, val_loader, device, rounds=r,
                                max_batches=args.val_max_batches,
                                amp=amp_enabled)
                final[f"{tag}_rounds{r}"] = res
                print(f"[final] {tag} rounds={r} " +
                      " ".join(f"{k}={v:.3f}" for k, v in res.items()),
                      flush=True)
            if tag == "ema":
                raw.load_state_dict(backup)
        with open(os.path.join(args.out_dir, "final_metrics.json"), "w",
                  encoding="utf-8") as f:
            json.dump(final, f, ensure_ascii=False, indent=2)
        print("[final] done -> final_metrics.json", flush=True)

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
