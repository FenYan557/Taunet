#!/usr/bin/env python
# Coordinate pre-adaptation: teach the QM9+M3D DeMol backbone to read an
# RDKit conformer as its DFT counterpart -- representation-level fix for the
# ~90 meV conformation tax, INSTEAD of an external refiner (G routes failed).
#
# Task: input = RDKit conformer + Gaussian noise (anti-identity shortcut);
# coord head target = DFT coordinates (Kabsch-aligned per molecule, detached
# transform) + pairwise-distance L1 (rot/trans invariant signal).
# No property loss; prop head rides along (stage 2 = mix LoRA finetune).
#
# Data: pcq_cache_pairs132k (input, RDKit pos) + pairs132k_dftpos.npz
# (target, DFT pos) -- row alignment verified.
#
# Output: runs/coord_preadapt/best.pt in ema_model.pt format
# ({"model","step","model_config"}) so run_pcq_finetune.py --pretrained can
# load it directly.

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from demol.configs import model_config
from demol.model import DeMol, DeMolConfig
from demol.qm9 import QM9Dataset, qm9_collate
from run_finetune import load_pretrained_weights


class CoordDataset(torch.utils.data.Dataset):
    def __init__(self, cache_dir, dftpos_npz, rows):
        self.ds = QM9Dataset(cache_dir, split_ids=(0,))
        z2 = np.load(dftpos_npz)
        self.dft = z2["pos_dft"]
        self.doff = np.concatenate([[0], np.cumsum(z2["n_atoms"])])
        self.rows = np.asarray(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = int(self.rows[i])
        it = self.ds[r]
        it["dft_pos"] = self.dft[self.doff[r]:self.doff[r + 1]]
        return it


def coord_collate(batch):
    dfts = [it["dft_pos"] for it in batch]
    stripped = [{k: v for k, v in it.items() if k != "dft_pos"} for it in batch]
    out = qm9_collate(stripped)
    b, n_max = out["pos"].shape[0], out["pos"].shape[1]
    dft = np.zeros((b, n_max, 3), dtype=np.float32)
    for k, d in enumerate(dfts):
        dft[k, :len(d)] = d
    out["dft_pos"] = torch.from_numpy(dft)
    return out


def kabsch_transform(p, q, mask):
    with torch.no_grad():
        w = mask.unsqueeze(-1).float()
        mp = (p * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1.0)
        mq = (q * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1.0)
        P = (p - mp) * w
        Q = (q - mq) * w
        H = P.transpose(1, 2) @ Q
        U, _, Vh = torch.linalg.svd(H)
        V = Vh.transpose(1, 2)
        d = torch.sign(torch.linalg.det(V @ U.transpose(1, 2)))
        Dm = torch.diag_embed(torch.stack(
            [torch.ones_like(d), torch.ones_like(d), d], dim=-1))
        R = V @ Dm @ U.transpose(1, 2)
    return R, mp, mq


def aligned_pred(p, q, mask):
    """Kabsch-align p onto q with detached transform; grad flows through p."""
    R, mp, mq = kabsch_transform(p, q, mask)
    return (p - mp) @ R.transpose(1, 2) + mq


def dist_l1(p, q, mask):
    """Pairwise distance L1 (rot/trans invariant). p,q (B,N,3)."""
    w = (mask.unsqueeze(1) & mask.unsqueeze(2)).float()
    dp = torch.cdist(p, p)
    dq = torch.cdist(q, q)
    return ((dp - dq).abs() * w).sum() / w.sum().clamp(min=1.0)


@torch.no_grad()
def run_eval(model, loader, device, amp):
    model.eval()
    r_pred, r_id = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        mask = batch["atom_mask"].bool()
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=amp and device.type == "cuda"):
            out = model(batch, mask_ratio=0.0, coord_noise=0.0)
        pred = out["coord_pred"].float()
        a_pred = aligned_pred(pred, batch["dft_pos"], mask)
        a_id = aligned_pred(batch["pos"], batch["dft_pos"], mask)
        se_p = (a_pred - batch["dft_pos"]).square().sum(-1) * mask.float()
        se_i = (a_id - batch["dft_pos"]).square().sum(-1) * mask.float()
        denom = mask.float().sum(1).clamp(min=1.0)
        r_pred.append((se_p.sum(1) / denom).sqrt().cpu().numpy())
        r_id.append((se_i.sum(1) / denom).sqrt().cpu().numpy())
    return float(np.concatenate(r_pred).mean()), float(np.concatenate(r_id).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--pretrained", default="runs/pretrain_qm9_m3d/ema_model.pt")
    ap.add_argument("--out-dir", default="runs/coord_preadapt")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--noise", type=float, default=0.2,
                    help="Gaussian std (A) added to input coords")
    ap.add_argument("--w-dist", type=float, default=0.3)
    ap.add_argument("--val-rows", type=int, default=5000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train_log.txt")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    payload = torch.load(args.pretrained, map_location="cpu",
                         weights_only=False)
    raw_cfg = payload.get("model_config") if isinstance(payload, dict) else None
    if isinstance(raw_cfg, dict):
        import dataclasses
        valid = {f.name for f in dataclasses.fields(DeMolConfig)}
        model_cfg = DeMolConfig(**{k: v for k, v in raw_cfg.items()
                                   if k in valid})
    elif raw_cfg is not None:
        model_cfg = raw_cfg
    else:
        model_cfg = model_config("paper", n_targets=1)
    model = DeMol(model_cfg)
    load_pretrained_weights(model, args.pretrained)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"coord preadapt from {args.pretrained} params={n_params/1e6:.1f}M "
        f"noise={args.noise}A")

    n_total = len(QM9Dataset(args.cache_dir, split_ids=(0,)))
    rows = np.arange(n_total)
    train_ds = CoordDataset(args.cache_dir, args.dftpos, rows[:-args.val_rows])
    val_ds = CoordDataset(args.cache_dir, args.dftpos, rows[-args.val_rows:])
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=coord_collate, num_workers=args.num_workers, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=256, shuffle=False, collate_fn=coord_collate,
        num_workers=4)
    log(f"train={len(train_ds)} val={len(val_ds)}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * s / max(1, args.warmup)
        t = (s - args.warmup) / max(1, args.steps - args.warmup)
        return 1e-6 + 0.5 * (args.lr - 1e-6) * (1 + math.cos(math.pi * t))

    best, step, done = float("inf"), 0, False
    while not done:
        for batch in train_loader:
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step)
            batch = {k: v.to(device) for k, v in batch.items()}
            mask = batch["atom_mask"].bool()
            model.train()
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                out = model(batch, mask_ratio=0.0, coord_noise=args.noise)
            pred = out["coord_pred"].float()
            a_pred = aligned_pred(pred, batch["dft_pos"], mask)
            w = mask.unsqueeze(-1).float()
            l_coord = ((a_pred - batch["dft_pos"]).square().sum(-1)
                       * mask.float()).sum() / mask.float().sum().clamp(min=1.0)
            l_dist = dist_l1(pred, batch["dft_pos"], mask)
            loss = l_coord + args.w_dist * l_dist
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                log(f"step={step} coord_mse={l_coord.item():.4f} "
                    f"dist_l1={l_dist.item():.4f} "
                    f"lr={opt.param_groups[0]['lr']:.2e}")
            if step % args.eval_every == 0:
                r_pred, r_id = run_eval(model, val_loader, device,
                                        device.type == "cuda")
                log(f"[eval] step={step} val coord RMSD pred={r_pred:.3f}A "
                    f"identity_floor={r_id:.3f}A (best={best:.4f})")
                if r_pred < best:
                    best = r_pred
                    torch.save({"model": model.state_dict(), "step": step,
                                "model_config": model_cfg},
                               os.path.join(args.out_dir, "best.pt"))
                    log(f"[save] best -> {args.out_dir}/best.pt")
            if step >= args.steps:
                done = True
                break

    torch.save({"model": model.state_dict(), "step": step,
                "model_config": model_cfg},
               os.path.join(args.out_dir, "last.pt"))
    with open(os.path.join(args.out_dir, "final_metrics.json"), "w") as fh:
        json.dump({"best_val_coord_rmsd": best, "steps_run": step}, fh,
                  indent=2)
    log(f"done. best_val_coord_rmsd={best:.3f}A steps={step}")


if __name__ == "__main__":
    main()
