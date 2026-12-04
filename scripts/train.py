#!/usr/bin/env python
"""τ 网训练（DDP + EMA + resume + 四臂评测 + 终判 rounds 扫描）。

全部超参由 CLI 显式传入并 dump 进 out_dir/config.json（唯一权威）。

用法（4 卡，全量默认配置）：
    torchrun --nproc_per_node=4 scripts/train.py \
        --cache data/pcq_cache_full \
        --out runs/full_dual12 --steps 100000 \
        --input-curriculum uni811
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from taunet.config import TauNetConfig  # noqa: E402
from taunet.data import TauDataset, tau_collate  # noqa: E402
from taunet.geom import (  # noqa: E402
    CurriculumConfig, angle_wrap, sample_curriculum, torsion_cossin,
)
from taunet.loss import eval_arms, tau_loss  # noqa: E402
from taunet.model import TauNet  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TauNet trainer")
    # 数据
    p.add_argument("--cache", required=True)
    p.add_argument("--dftpos", default="", help="旧格式 sidecar npz")
    p.add_argument("--plans", default="", help="旧格式 plans 目录")
    p.add_argument("--val-mod", type=int, default=50)
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    # 模型（显式逐项；默认 = 全量双图档 d768×12L×8头 ffn×1）
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ffn-mult", type=int, default=1)
    p.add_argument("--rbf", type=int, default=16)
    p.add_argument("--th-fourier", type=int, default=4)
    p.add_argument("--spd-cap", type=int, default=8)
    p.add_argument("--max-dtau-deg", type=float, default=60.0)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.0)
    # 优化
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--lambda-tau", type=float, default=20.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--amp", choices=["bf16", "off"], default="bf16")
    # 输入配方（互斥）
    p.add_argument("--mix-dft-prob", type=float, default=0.0)
    p.add_argument("--input-curriculum", choices=["", "uni811"], default="")
    p.add_argument("--detach-dtau-gap", action="store_true")
    # 节奏
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--val-max-batches", type=int, default=0, help="0=val 全量")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--resume", default="")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def lr_mult(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    return max(0.0, 1.0 - (step - warmup) / max(total - warmup, 1))


def main() -> None:
    args = parse_args()
    if args.input_curriculum and args.mix_dft_prob > 0.0:
        raise ValueError("--input-curriculum 与 --mix-dft-prob 互斥")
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
    device = (torch.device("cuda", local_rank) if torch.cuda.is_available()
              else torch.device("cpu"))
    is_main = rank == 0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if is_main:
        os.makedirs(args.out_dir, exist_ok=True)

    # ---- 数据 ----
    t0 = time.time()
    train_ds = TauDataset(args.cache, dftpos=args.dftpos, plans=args.plans,
                          carve="train", val_mod=args.val_mod, subset=args.subset)
    val_ds = TauDataset(args.cache, dftpos=args.dftpos, plans=args.plans,
                        carve="val", val_mod=args.val_mod)
    gap_all = np.asarray(
        train_ds.arrays["targets"][train_ds.rows], dtype=np.float64).reshape(-1)
    gap_mean = float(gap_all.mean() * 1000.0)      # meV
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
                                     shuffle=True, seed=args.seed, drop_last=True)
    else:
        generator = torch.Generator().manual_seed(args.seed)
    common = dict(collate_fn=tau_collate, num_workers=args.num_workers,
                  persistent_workers=args.num_workers > 0, pin_memory=True)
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
        rounds=args.rounds, dropout=args.dropout,
        detach_dtau_gap=args.detach_dtau_gap,
    )
    model = TauNet(cfg).to(device)
    model.gap_mean.fill_(gap_mean)
    model.gap_std.fill_(gap_std)
    n_params = sum(p.numel() for p in model.parameters())
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], broadcast_buffers=True)
    raw = model.module if distributed else model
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
    ema = {k: v.detach().clone().float()
           for k, v in raw.state_dict().items() if v.dtype.is_floating_point}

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
            "cfg": vars(cfg),
            "args": vars(args),
        }, os.path.join(args.out_dir, f"{tag}.pt"))

    amp_enabled = args.amp == "bf16" and device.type == "cuda"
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
                sw = (torch.rand(batch["pos"].shape[0], device=device)
                      < args.mix_dft_prob)
                geom_pos = torch.where(sw.view(-1, 1, 1),
                                       batch["pos_dft"], batch["pos"])
                tau0 = torch.where(sw.view(-1, 1, 1),
                                   batch["tau_cs_dft"], batch["tau_cs"])
            elif args.input_curriculum == "uni811":
                # 输入几何现场采样；τ 与 Δτ 监督目标跟随输入重算（逐样本语义正确）
                geom_pos = sample_curriculum(
                    batch["pos"].float(), batch["pos_dft"].float(),
                    batch["atom_mask"], CurriculumConfig())
                tau0 = torch.stack(torsion_cossin(geom_pos, batch["quads"]), -1)
                tau0 = tau0 * batch["quad_mask"].unsqueeze(-1).float()
                batch = {**batch, "dtau_target": angle_wrap(
                    torch.atan2(batch["tau_cs_dft"][..., 1],
                                batch["tau_cs_dft"][..., 0])
                    - torch.atan2(tau0[..., 1], tau0[..., 0]))
                    * batch["quad_mask"].float()}
            m = lr_mult(step, args.warmup, args.steps)
            for g in opt.param_groups:
                g["lr"] = args.lr * m
            with torch.autocast("cuda", torch.bfloat16, enabled=amp_enabled):
                out = model(batch, rounds=cfg.rounds,
                            geom_pos=geom_pos, tau0=tau0)
                loss, parts = tau_loss(out, batch, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               args.grad_clip)
            opt.step()
            with torch.no_grad():
                sd = raw.state_dict()
                for k, v in ema.items():
                    v.mul_(args.ema_decay).add_(sd[k].float(),
                                                alpha=1.0 - args.ema_decay)
            running["loss"] += parts["l_gap"] + cfg.lambda_tau * parts["l_tau"]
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
                      f"{sps:.1f} it/s", flush=True)
                running = {k: 0.0 for k in ("loss", "l_gap", "l_tau")}
                running["n"] = 0
                t_train = time.time()

            if step % args.save_every == 0:
                save_ckpt("last")

            if step % args.eval_every == 0 and is_main:
                res = eval_arms(raw, val_loader, device, rounds=cfg.rounds,
                                max_batches=args.val_max_batches,
                                amp=amp_enabled)
                print("[eval] step={} A={arm_A_mae:.1f} B={arm_B_mae:.1f} "
                      "C={arm_C_mae:.1f} D={arm_D_mae:.1f} "
                      "dtau_err={dtau_err_deg:.1f}deg "
                      "tax_recovery={tax_recovery:.3f}".format(step, **res),
                      flush=True)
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
        save_ckpt("last")
        torch.save({"model": {k: v.to(raw.state_dict()[k].dtype)
                              for k, v in ema.items()},
                    "cfg": vars(cfg)}, os.path.join(args.out_dir, "ema.pt"))
        with open(os.path.join(args.out_dir, "final_metrics.json"), "w",
                  encoding="utf-8") as f:
            json.dump(final, f, ensure_ascii=False, indent=2)
        print("[final] done -> final_metrics.json", flush=True)

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
