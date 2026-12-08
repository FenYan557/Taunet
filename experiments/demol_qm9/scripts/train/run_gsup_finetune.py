#!/usr/bin/env python
# G + LoRA 耦合微调 v2：DFT 坐标监督版。
#
# 与 v1（run_grefine_finetune.py，纯下游 L1，位移停在 0.002A 判死）的差别：
# 增加稠密坐标监督 —— G 的输出增量被拉向 "DFT 构象(Kabsch 对齐到 RDKit 构象)
# - RDKit 构象"，解决下游损失对坐标梯度过弱的问题。
#
# 数据：pcq_cache_pairs132k（build_pair_jsonl.py 产物预处理）+ sidecar DFT 坐标
# 损失：L1(gap) + lambda_coord * mean(|delta - target_delta|)
# 评测：pcq_cache_v2 val（RDKit 构象过 G），基线 133.0 meV

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from demol.qm9 import QM9Dataset, qm9_collate
from demol.refine import RefineGNN
from eval_pcq_lora import load_finetuned


def kabsch_align_target(pos_dft: torch.Tensor, pos_rdkit: torch.Tensor,
                        atom_mask: torch.Tensor) -> torch.Tensor:
    """把 DFT 构象刚体对齐到 RDKit 构象，返回对齐后的 DFT 坐标（无梯度）。"""
    m = atom_mask.unsqueeze(-1).float()
    cnt = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    c_r = (pos_rdkit * m).sum(1, keepdim=True) / cnt
    c_d = (pos_dft * m).sum(1, keepdim=True) / cnt
    a = (pos_dft - c_d) * m          # 待对齐: DFT
    b = (pos_rdkit - c_r) * m        # 参照: RDKit
    H = a.transpose(1, 2) @ b
    U, _, Vt = torch.linalg.svd(H.double())
    d = torch.sign(torch.linalg.det(U @ Vt))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], dim=-1))
    R = (U @ D @ Vt).float()
    aligned = (pos_dft - c_d) @ R + c_r
    return aligned * m


@torch.no_grad()
def evaluate(model, g, loader, standardizer, device, limit=None):
    model.eval(); g.eval()
    errs, seen = [], 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        pos, _ = g(batch["pos"], batch["atom_class"], batch["atom_mask"],
                   batch["bond_idx"], batch["bond_mask"])
        batch["pos"] = pos
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(batch, mask_ratio=0.0, coord_noise=0.0)
        pred = out["prop"][:, 0].float() * standardizer.std[0] + standardizer.mean[0]
        errs.append((pred.cpu() - batch["targets"][:, 0].float().cpu()).abs().numpy())
        seen += len(pred)
        if limit and seen >= limit:
            break
    return float(np.concatenate(errs).mean()) * 1000.0


class PairDataset(torch.utils.data.Dataset):
    """QM9Dataset + sidecar DFT 坐标（行序与 cache 一致）。"""

    def __init__(self, cache_dir, sidecar_npz):
        self.ds = QM9Dataset(cache_dir, split_ids=(0,))
        side = np.load(sidecar_npz)
        self.pos_dft = side["pos_dft"]
        self.n_atoms = side["n_atoms"]
        offsets = np.concatenate([[0], np.cumsum(self.n_atoms)])
        # 与 cache 的 atom_offsets 对齐校验
        cache_off = self.ds.arrays["atom_offsets"]
        assert len(offsets) == len(cache_off), (len(offsets), len(cache_off))
        assert (offsets == cache_off).all(), "sidecar 与 cache 原子偏移不一致"
        self.offsets = offsets

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        it = self.ds[i]
        row = self.ds.rows[i]
        lo, hi = self.offsets[row], self.offsets[row + 1]
        it["pos_dft"] = self.pos_dft[lo:hi]
        return it


def collate_with_dft(batch):
    out = qm9_collate(batch)
    b = len(batch)
    n_max = out["pos"].shape[1]
    pos_dft = np.zeros((b, n_max, 3), dtype=np.float32)
    for k, it in enumerate(batch):
        n = it["n"]
        pos_dft[k, :n] = it["pos_dft"]
    out["pos_dft"] = torch.from_numpy(pos_dft)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="runs/pcq_lora_mix_m3d/best.pt")
    ap.add_argument("--cache-dir", default="data/pcq_cache_pairs132k")
    ap.add_argument("--sidecar", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--val-cache-dir", default="data/pcq_cache_v2")
    ap.add_argument("--out-dir", default="runs/gsup_lora")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr-g", type=float, default=1e-3)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lambda-coord", type=float, default=1.0,
                    help="DFT 坐标监督权重（相对 eV 的 L1）")
    ap.add_argument("--g-dim", type=int, default=64)
    ap.add_argument("--g-layers", type=int, default=2)
    ap.add_argument("--scratch-lora", action="store_true",
                    help="加载骨干+预测头后把 LoRA 参数重置为随机初始化，"
                         "模拟 LoRA 未训练、与 G 从头耦合")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-limit", type=int, default=20000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train_log.txt")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    model, standardizer = load_finetuned(args.ckpt, None, None)
    model.to(device)
    if args.scratch_lora:
        n_reset = 0
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_A" in name:
                    nn_init = torch.nn.init.kaiming_uniform_(p, a=5 ** 0.5)
                    n_reset += 1
                elif "lora_B" in name:
                    torch.nn.init.zeros_(p)
                    n_reset += 1
        log(f"scratch-lora: reset {n_reset} LoRA tensors (A=kaiming, B=zero)")
    for name, p in model.named_parameters():
        p.requires_grad = "lora_" in name

    g = RefineGNN(dim=args.g_dim, n_layers=args.g_layers).to(device)
    log(f"RefineGNN params: {sum(p.numel() for p in g.parameters())/1e3:.1f}k")

    std_mean = torch.tensor(standardizer.mean, dtype=torch.float32, device=device)
    std_std = torch.tensor(standardizer.std, dtype=torch.float32, device=device)

    ds = PairDataset(args.cache_dir, args.sidecar)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_with_dft, num_workers=8, drop_last=True)
    val_ds = QM9Dataset(args.val_cache_dir, split_ids=(1,))
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=512, shuffle=False, collate_fn=qm9_collate, num_workers=4)
    log(f"train={len(ds)}  val={len(val_ds)}")

    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr_lora},
        {"params": g.parameters(), "lr": args.lr_g},
    ], weight_decay=1e-4)

    # 基线: 不过 G
    g_dummy = RefineGNN(dim=args.g_dim, n_layers=args.g_layers).to(device)
    base_mae = evaluate(model, g_dummy, val_loader, standardizer, device,
                        limit=args.eval_limit)
    del g_dummy
    log(f"[eval] step=0  LoRA 原样 val MAE = {base_mae:.1f} meV")
    best = base_mae

    step = 0
    done = False
    while not done:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            model.train(); g.train()
            pos_rdkit = batch["pos"]
            pos_dft = batch["pos_dft"]
            mask = batch["atom_mask"]
            pos, delta = g(pos_rdkit, batch["atom_class"], mask,
                           batch["bond_idx"], batch["bond_mask"])
            batch["pos"] = pos
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(batch, mask_ratio=0.0, coord_noise=0.0)
            pred = out["prop"][:, 0].float() * std_std[0] + std_mean[0]
            l1 = (pred - batch["targets"][:, 0].float()).abs().mean()
            with torch.no_grad():
                target = kabsch_align_target(pos_dft.float(), pos_rdkit.float(), mask)
                target_delta = target - pos_rdkit
            l_coord = ((delta - target_delta).norm(dim=-1)
                       * mask.float()).sum() / mask.float().sum().clamp(min=1.0)
            loss = l1 + args.lambda_coord * l_coord
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad] + list(g.parameters()), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                log(f"step={step} l1={l1.item()*1000:.1f}meV "
                    f"coord={l_coord.item():.4f}A disp={delta.norm(dim=-1).mean().item():.4f}A")
            if step % args.eval_every == 0:
                mae_g = evaluate(model, g, val_loader, standardizer, device,
                                 limit=args.eval_limit)
                log(f"[eval] step={step}  G+LoRA val MAE = {mae_g:.1f} meV (best={best:.1f})")
                if mae_g < best:
                    best = mae_g
                    torch.save({"model": model.state_dict(), "g": g.state_dict(),
                                "args": vars(args)}, os.path.join(args.out_dir, "best.pt"))
                    log(f"[save] best -> {args.out_dir}/best.pt")
            if step >= args.steps:
                done = True
                break

    torch.save({"model": model.state_dict(), "g": g.state_dict(),
                "args": vars(args)}, os.path.join(args.out_dir, "last.pt"))
    with open(os.path.join(args.out_dir, "final_metrics.json"), "w") as fh:
        json.dump({"baseline_mae_meV": base_mae, "best_val_mae_meV": best}, fh, indent=2)
    log(f"done. baseline={base_mae:.1f}  best G+LoRA={best:.1f} meV")


if __name__ == "__main__":
    main()
