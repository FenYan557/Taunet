#!/usr/bin/env python
"""耦合修正器预训练入口（设计见 `耦合修正器设计.md` v2，12-02 定稿）。

与 ``run_pretrain.py`` 的差异：
  - 数据：``CoupledDataset``（rdkit8 多构象 cache + DFT 坐标 + 手术计划）；
  - 训练器：``CoupledTrainer``（Uni-Mol+ 构象课程 -> 修正器 T 轮 ->
    aa_mask 按 pos_T 现算 -> 骨干四损失 + 每轮几何辅助损失）；
  - 骨干：model/loss 配置一律从 ``--backbone-run/config.json`` 读
    （红线：config.json 是唯一权威），权重从 ``--backbone-ema`` warm start
    （zero-init 修正器起步 = 恒等，不破坏骨干）。

红线提醒：启动时必须用 ``--set-train`` 把关键训练配置全部显式写出
（lr/batch/accum/total_steps/warmup/eval/save/amp/workers/patience），
禁止依赖默认值——chain 脚本里有完整范例。

用法（4 卡 DDP，20k 门控跑）::

    torchrun --nproc_per_node=4 --master_port=29571 \
      scripts/run_coupled_pretrain.py \
      --cache data/qm9_m3d_rdkit8_full --dft-cache data/qm9_m3d_cache \
      --plans data/qm9_m3d_cache_plans \
      --backbone-run runs/pretrain_rdkit8_gaponly_L8 \
      --out-dir runs/coupled_rdkit8_L8_gate20k \
      --set-train total_steps=20000 --set-train warmup_steps=2000 ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# 直跑（scripts/train/ 下）与符号链接（scripts/ 根）两种布局都兼容：
# 把脚本目录及其上两级都加进 path（repo 根 = 含 demol/ 的那一级）。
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

import torch  # noqa: E402

from demol.corrector import ConformerCorrector, CorrectorConfig  # noqa: E402
from demol.coupled import (  # noqa: E402
    CoupledTrainer,
    CurriculumConfig,
    build_coupled_loaders,
)
from demol.data import cycling_loader  # noqa: E402
from demol.losses import LossConfig, TargetStandardizer  # noqa: E402
from demol.model import DeMol, DeMolConfig  # noqa: E402
from demol.qm9 import TARGET_NAMES  # noqa: E402
from demol.trainer import TrainConfig, set_seed  # noqa: E402
from run_common import (  # noqa: E402
    describe_environment,
    ddp_cleanup,
    make_logger,
    parse_kv,
    print_param_summary,
    save_run_config,
    write_json,
)
from demol.configs import apply_overrides  # noqa: E402


def _load_backbone_run(run_dir: str) -> tuple[DeMolConfig, TrainConfig, LossConfig]:
    """骨干 run 的 config.json -> 三个配置（唯一权威，红线）。"""
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    model_cfg = DeMolConfig.from_dict(cfg["model"])
    train_cfg = TrainConfig.from_dict(cfg["train"])
    loss_cfg = LossConfig(
        w_prop=cfg["loss"]["w_prop"], w_mask=cfg["loss"]["w_mask"],
        w_coord=cfg["loss"]["w_coord"], w_bond=cfg["loss"]["w_bond"],
        prop_mode=cfg["loss"]["prop_mode"],
        target_indices=tuple(cfg["loss"]["target_indices"]),
        target_weights=tuple(cfg["loss"]["target_weights"]),
        coord_mode=cfg["loss"]["coord_mode"],
    )
    return model_cfg, train_cfg, loss_cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="data/qm9_m3d_rdkit8_full",
                    help="rdkit8 多构象 cache（训练输入分布）")
    ap.add_argument("--dft-cache", default="data/qm9_m3d_cache",
                    help="DFT cache（1 行/分子，几何监督标签 + 课程 DFT 支）")
    ap.add_argument("--plans", default="data/qm9_m3d_cache_plans",
                    help="建在 DFT cache 上的手术计划（build_surgery_plans.py）")
    ap.add_argument("--backbone-run", default="runs/pretrain_rdkit8_gaponly_L8",
                    help="骨干对照 run 目录（config.json + standardizer.json）")
    ap.add_argument("--backbone-ema", default=None,
                    help="warm start 权重（默认 <backbone-run>/ema_best40k.pt）")
    ap.add_argument("--out-dir", default="runs/coupled_rdkit8_L8_gate20k")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-workers", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    # 修正器 / 课程 / 几何损失
    ap.add_argument("--corrector-dim", type=int, default=256)
    ap.add_argument("--corrector-layers", type=int, default=14)
    ap.add_argument("--torsions-only", action="store_true",
                    help="只修二面角（砍 Δr/Δθ 头；r/θ 几何监督随之剔除）")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--geom-w0", type=float, default=1.0)
    ap.add_argument("--geom-w1", type=float, default=0.2)
    ap.add_argument("--label-prob", type=float, default=0.8)
    ap.add_argument("--mid-prob", type=float, default=0.1)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--set-train", action="append", default=[], metavar="KEY=VALUE",
                    help="覆盖 TrainConfig 字段（在骨干 run 配置之上）")
    ap.add_argument("--resume", default=None, help="watchdog 续训（last.pt）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    model_cfg, train_cfg, loss_cfg = _load_backbone_run(args.backbone_run)
    train_cfg = apply_overrides(train_cfg, parse_kv(args.set_train))
    train_cfg.out_dir = args.out_dir
    train_cfg.num_workers = args.num_workers
    train_cfg.seed = args.seed
    if train_cfg.pair_distill_w > 0:
        raise SystemExit("[err ] 耦合管线要求 pair_distill_w=0（红线见 CoupledTrainer）")

    corrector_cfg = CorrectorConfig(
        dim=args.corrector_dim, n_layers=args.corrector_layers,
        torsions_only=args.torsions_only)
    curriculum = CurriculumConfig(
        label_prob=args.label_prob, mid_prob=args.mid_prob, noise=args.noise)

    # ---- DDP 初始化（与 run_common.build_run 同协议）----------------------
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    ddp = world_size > 1
    if ddp:
        import torch.distributed as dist
        from datetime import timedelta

        nccl_ok = torch.cuda.is_available() and dist.is_nccl_available()
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl" if nccl_ok else "gloo",
                timeout=timedelta(minutes=30))
        if nccl_ok:
            torch.cuda.set_device(local_rank)
    set_seed(train_cfg.seed)
    device = f"cuda:{local_rank}" if (ddp and torch.cuda.is_available()) else (
        "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    is_main = rank == 0

    log, handle = make_logger(args.out_dir, enabled=is_main)
    try:
        env = describe_environment(device)
        log(f"[info] 耦合预训练 out={args.out_dir}")
        log(f"[info] env: {env}")
        log(f"[info] 骨干配置 <- {args.backbone_run}/config.json: "
            f"n_layers={model_cfg.n_layers} d={model_cfg.d_atom} "
            f"ffn_mult={model_cfg.ffn_mult} n_kernels={model_cfg.n_kernels}")
        log(f"[info] loss: prop_mode={loss_cfg.prop_mode} "
            f"target_indices={loss_cfg.target_indices} "
            f"w=({loss_cfg.w_prop},{loss_cfg.w_mask},{loss_cfg.w_coord},{loss_cfg.w_bond})")
        log(f"[info] train: lr={train_cfg.lr:g} batch={train_cfg.batch_size}"
            f"x{train_cfg.accum_steps}x{world_size} "
            f"total={train_cfg.total_steps} warmup={train_cfg.warmup_steps} "
            f"amp={train_cfg.amp} ema={train_cfg.ema_decay} "
            f"mask={train_cfg.mask_ratio} noise={train_cfg.coord_noise} "
            f"patience={train_cfg.early_stop_patience} "
            f"eval={train_cfg.eval_every} save={train_cfg.save_every}")
        log(f"[info] 修正器: dim={corrector_cfg.dim} layers={corrector_cfg.n_layers} "
            f"rounds={args.rounds} geom_w={args.geom_w0}->{args.geom_w1}")
        log(f"[info] 课程: label={curriculum.label_prob} mid={curriculum.mid_prob} "
            f"noise={curriculum.noise} q~U({curriculum.mid_lower},{curriculum.mid_upper})")

        if args.dry_run:
            model = DeMol(model_cfg)
            print_param_summary(model, "backbone")
            n_co = sum(p.numel() for p in
                       ConformerCorrector(corrector_cfg).parameters())
            log(f"[info] 修正器参数 {n_co / 1e6:.2f} M")
            save_run_config(args.out_dir, model_cfg, train_cfg, loss_cfg, extra={
                "stage": "coupled_pretrain", "dry_run": True,
                "corrector": corrector_cfg.__dict__,
                "curriculum": curriculum.__dict__,
                "n_rounds": args.rounds,
                "geom_w0": args.geom_w0, "geom_w1": args.geom_w1,
                "backbone_run": os.path.abspath(args.backbone_run),
            })
            log("[dry ] 未加载数据、未执行任何前向/反向")
            return 0

        datasets, loaders = build_coupled_loaders(
            args.cache, args.dft_cache, args.plans,
            batch_size=train_cfg.batch_size,
            num_workers=train_cfg.num_workers,
            seed=train_cfg.seed, rank=rank, world_size=world_size,
        )
        log(f"[info] split sizes: train={len(datasets['train'])} "
            f"val={len(datasets['val'])} test={len(datasets['test'])}")

        # standardizer 复用骨干 run 的（同数据同 targets，保证与对照同口径）
        std_path = os.path.join(args.backbone_run, "standardizer.json")
        standardizer = TargetStandardizer.load(std_path)
        standardizer.save(os.path.join(args.out_dir, "standardizer.json"))

        model = DeMol(model_cfg)
        ema_path = args.backbone_ema or os.path.join(
            args.backbone_run, "ema_best40k.pt")
        missing, unexpected = model.load_pretrained(ema_path, strict=False)
        log(f"[info] 骨干 warm start <- {ema_path} "
            f"(missing={len(missing)} unexpected={len(unexpected)})")
        corrector = ConformerCorrector(corrector_cfg)

        target_names = tuple(TARGET_NAMES[i] for i in loss_cfg.target_indices)
        trainer = CoupledTrainer(
            model, corrector, train_cfg, loss_cfg,
            standardizer=standardizer, target_names=target_names,
            curriculum=curriculum, n_rounds=args.rounds,
            geom_w0=args.geom_w0, geom_w1=args.geom_w1,
            device=device, ddp=ddp, rank=rank,
            local_rank=local_rank, world_size=world_size,
        )
        if is_main:
            print_param_summary(model, "backbone")
            n_co = sum(p.numel() for p in trainer.corrector_raw.parameters())
            log(f"[info] 修正器参数 {n_co / 1e6:.2f} M")
            save_run_config(args.out_dir, model_cfg, train_cfg, loss_cfg, extra={
                "stage": "coupled_pretrain",
                "environment": env,
                "cache": os.path.abspath(args.cache),
                "dft_cache": os.path.abspath(args.dft_cache),
                "plans": os.path.abspath(args.plans),
                "corrector": corrector_cfg.__dict__,
                "curriculum": curriculum.__dict__,
                "n_rounds": args.rounds,
                "geom_w0": args.geom_w0, "geom_w1": args.geom_w1,
                "backbone_run": os.path.abspath(args.backbone_run),
                "backbone_ema": os.path.abspath(ema_path),
            })

        if args.resume:
            payload = trainer.load_checkpoint(args.resume)
            log(f"[info] 从 {args.resume} 恢复，step={payload.get('step')}")

        result = trainer.fit(
            cycling_loader(loaders["train"]), loaders["val"], log_fn=log)

        # 终态评估（val/test，修正器前向），ema_model 导出留给 chain 脚本
        metrics = {}
        for split in ("val", "test"):
            m = trainer.evaluate(loaders[split])
            metrics[split] = m
            mae_str = "  ".join(f"{k}_mae={v:.4g}" for k, v in m["mae"].items())
            log(f"[{split}] n={m['n']} loss={m['loss']:.5g} {mae_str}")
        if is_main:
            write_json(os.path.join(args.out_dir, "final_metrics.json"),
                       {"steps": result["steps"], "splits": metrics,
                        "history": result["history"][-20:]})
    finally:
        ddp_cleanup(world_size)
        handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
