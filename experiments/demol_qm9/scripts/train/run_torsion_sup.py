#!/usr/bin/env python
# Stage 1: supervised training of TorsionGNN on DFT-vs-RDKit torsion labels.
#
# Per user decision: do NOT overtrain here -- early stop as soon as the val
# torsion loss plateaus, leaving capacity for the coupled stage 2.
#
# Data: pcq_cache_pairs132k + pairs132k_torsion.npz (row-aligned).
# Val split: last --val-rows rows of the 132k.

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from demol.qm9 import QM9Dataset, qm9_collate
from demol.torsion import TorsionGNN


class TorsionDataset(torch.utils.data.Dataset):
    def __init__(self, cache_dir, labels_npz, rows):
        self.ds = QM9Dataset(cache_dir, split_ids=(0,))
        lab = np.load(labels_npz)
        self.qoff = lab["quad_offsets"]
        self.quads = lab["quads"]
        self.tgt = lab["tgt"]
        self.rows = np.asarray(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = int(self.rows[i])
        it = self.ds[r]
        lo, hi = self.qoff[r], self.qoff[r + 1]
        it["quads"] = self.quads[lo:hi]
        it["quad_tgt"] = self.tgt[lo:hi]
        return it


def torsion_collate(batch):
    out = qm9_collate(batch)
    b = len(batch)
    q_max = max(1, max(len(it["quads"]) for it in batch))
    quads = np.zeros((b, q_max, 4), dtype=np.int64)
    tgt = np.zeros((b, q_max, 2), dtype=np.float32)
    qmask = np.zeros((b, q_max), dtype=bool)
    for k, it in enumerate(batch):
        q = len(it["quads"])
        if q:
            quads[k, :q] = it["quads"]
            tgt[k, :q] = it["quad_tgt"]
            qmask[k, :q] = True
    out["quads"] = torch.from_numpy(quads)
    out["quad_tgt"] = torch.from_numpy(tgt)
    out["quad_mask"] = torch.from_numpy(qmask)
    return out


def run_eval(g, loader, device):
    g.eval()
    losses, errs = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            pred = g(batch["pos"], batch["atom_class"], batch["atom_mask"],
                     batch["bond_idx"], batch["bond_mask"],
                     batch["quads"], batch["quad_mask"])
            m = batch["quad_mask"].unsqueeze(-1).float()
            loss = ((pred - batch["quad_tgt"]).square() * m).sum() / m.sum().clamp(min=1.0)
            losses.append(loss.item())
            d_pred = torch.atan2(pred[..., 1], pred[..., 0])
            d_tgt = torch.atan2(batch["quad_tgt"][..., 1], batch["quad_tgt"][..., 0])
            err = (d_pred - d_tgt + np.pi) % (2 * np.pi) - np.pi
            errs.append(err.abs()[batch["quad_mask"]].cpu().numpy())
    errs = np.concatenate(errs)
    return float(np.mean(losses)), float(np.degrees(np.mean(errs))), \
        float(np.degrees(np.median(errs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="data/pcq_cache_pairs132k")
    ap.add_argument("--labels", default="data/pcq/pairs132k_torsion.npz")
    ap.add_argument("--out-dir", default="runs/torsion_sup")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--val-rows", type=int, default=5000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=4,
                    help="early stop after this many evals without val improvement")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train_log.txt")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    n_total = len(QM9Dataset(args.cache_dir, split_ids=(0,)))
    rows = np.arange(n_total)
    train_ds = TorsionDataset(args.cache_dir, args.labels, rows[:-args.val_rows])
    val_ds = TorsionDataset(args.cache_dir, args.labels, rows[-args.val_rows:])
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=torsion_collate, num_workers=8, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=512, shuffle=False, collate_fn=torsion_collate,
        num_workers=4)
    log(f"train={len(train_ds)} val={len(val_ds)}")

    g = TorsionGNN(dim=args.dim, n_layers=args.layers).to(device)
    log(f"TorsionGNN params: {sum(p.numel() for p in g.parameters())/1e3:.1f}k")
    opt = torch.optim.AdamW(g.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val, best_deg, bad = float("inf"), None, 0
    step = 0
    done = False
    while not done:
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            g.train()
            pred = g(batch["pos"], batch["atom_class"], batch["atom_mask"],
                     batch["bond_idx"], batch["bond_mask"],
                     batch["quads"], batch["quad_mask"])
            m = batch["quad_mask"].unsqueeze(-1).float()
            loss = ((pred - batch["quad_tgt"]).square() * m).sum() / m.sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                log(f"step={step} torsion_loss={loss.item():.4f}")
            if step % args.eval_every == 0:
                vl, deg_mean, deg_med = run_eval(g, val_loader, device)
                log(f"[eval] step={step} val_loss={vl:.4f} |dTau err| mean={deg_mean:.1f}deg "
                    f"median={deg_med:.1f}deg (best={best_val:.4f})")
                if vl < best_val - 1e-4:
                    best_val, best_deg, bad = vl, (deg_mean, deg_med), 0
                    torch.save({"g": g.state_dict(), "args": vars(args)},
                               os.path.join(args.out_dir, "best.pt"))
                    log(f"[save] best -> {args.out_dir}/best.pt")
                else:
                    bad += 1
                    if bad >= args.patience:
                        log(f"[early-stop] no val improvement for {bad} evals; "
                            f"keeping capacity for coupling stage")
                        done = True
                        break
            if step >= args.steps:
                done = True
                break

    with open(os.path.join(args.out_dir, "final_metrics.json"), "w") as fh:
        json.dump({"best_val_loss": best_val,
                   "val_abs_err_deg_mean": best_deg[0] if best_deg else None,
                   "val_abs_err_deg_median": best_deg[1] if best_deg else None,
                   "steps_run": step}, fh, indent=2)
    log(f"done. best_val_loss={best_val:.4f} steps={step}")


if __name__ == "__main__":
    main()
