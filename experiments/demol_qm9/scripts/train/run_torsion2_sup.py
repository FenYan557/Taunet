#!/usr/bin/env python
# Standalone supervised training of TorsionGNN v2 (NO coupling with LoRA).
#
# Upgrades vs v1 (run_torsion_sup.py):
#   - TorsionGNN2: dim 128, 6 RBF-message layers (~700k params)
#   - 2 iterative refinement rounds with shared weights; round-r target is
#     the residual torsion after rounds < r (measured analytically)
#   - auxiliary coordinate loss: Kabsch-aligned L1 vs DFT coordinates
#   - full training with cosine LR (no capacity-preserving early stop)
#   - val metrics: torsion err (deg) + Kabsch RMSD before/after (vs DFT)
#
# Data: pcq_cache_pairs132k + pairs132k_torsion.npz + pairs132k_dftpos.npz
# (all row-aligned, verified).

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

from demol.qm9 import QM9Dataset
from demol.torsion import apply_torsions
from demol.torsion2 import TorsionGNN2, batch_torsion_cossin
from run_torsion_sup import torsion_collate


def _frag_with_sign(n, bonds, a, b):
    """Smaller-side fragment mask + sign.

    Matches build_torsion_labels.py's sanity convention: rotating the SMALLER
    side; if we flip from b-side to a-side the applied angle must be negated
    (sign=-1). run_torsion_couple.frag_collate always rotated the b-side,
    which moved the large fragment for ~half the bonds and wrecked global
    geometry (RMSD got worse while tau improved).
    """
    adj = [[] for _ in range(n)]
    for x, y in bonds:
        x, y = int(x), int(y)
        if (x == a and y == b) or (x == b and y == a):
            continue
        adj[x].append(y)
        adj[y].append(x)
    seen = np.zeros(n, dtype=bool)
    stack = [int(b)]
    seen[int(b)] = True
    while stack:
        u = stack.pop()
        for w in adj[u]:
            if not seen[w]:
                seen[w] = True
                stack.append(w)
    sign = 1.0
    if seen.sum() > n // 2:      # b-side too big: rotate a-side instead
        seen = ~seen
        seen[int(a)] = False
        sign = -1.0
    return seen, sign


def apply_torsions_signed(pos, quads, pred, frag_mask, atom_mask, quad_mask,
                          frag_sign):
    """apply_torsions with per-quad sign folded into the angle."""
    signed = torch.stack([pred[..., 0], frag_sign * pred[..., 1]], dim=-1)
    return apply_torsions(pos, quads, signed, frag_mask, atom_mask, quad_mask)


class Torsion2Dataset(torch.utils.data.Dataset):
    def __init__(self, cache_dir, labels_npz, dftpos_npz, rows):
        self.ds = QM9Dataset(cache_dir, split_ids=(0,))
        lab = np.load(labels_npz)
        self.qoff = lab["quad_offsets"]
        self.quads = lab["quads"]
        self.tgt = lab["tgt"]
        z2 = np.load(dftpos_npz)
        self.dft = z2["pos_dft"]
        self.doff = np.concatenate([[0], np.cumsum(z2["n_atoms"])])
        self.rows = np.asarray(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = int(self.rows[i])
        it = self.ds[r]
        lo, hi = self.qoff[r], self.qoff[r + 1]
        it["quads"] = self.quads[lo:hi]
        it["quad_tgt"] = self.tgt[lo:hi]
        it["dft_pos"] = self.dft[self.doff[r]:self.doff[r + 1]]
        return it


def torsion2_collate(batch):
    dfts = [it["dft_pos"] for it in batch]
    stripped = [{k: v for k, v in it.items() if k != "dft_pos"} for it in batch]
    out = torsion_collate(stripped)
    b, n_max = out["pos"].shape[0], out["pos"].shape[1]
    dft = np.zeros((b, n_max, 3), dtype=np.float32)
    for k, d in enumerate(dfts):
        dft[k, :len(d)] = d
    out["dft_pos"] = torch.from_numpy(dft)
    q_max = out["quads"].shape[1]
    frag = np.zeros((b, q_max, n_max), dtype=bool)
    sign = np.ones((b, q_max), dtype=np.float32)
    for k, it in enumerate(stripped):
        n = it["n"]
        bonds = it["bond_pairs"]
        for q in range(len(it["quads"])):
            _, a, bb, _ = it["quads"][q]
            fm, sg = _frag_with_sign(n, bonds, int(a), int(bb))
            frag[k, q, :n] = fm
            sign[k, q] = sg
    out["frag_mask"] = torch.from_numpy(frag)
    out["frag_sign"] = torch.from_numpy(sign)
    return out


def kabsch_transform(p, q, mask):
    """R, mp, mq aligning p onto q (detached). p,q (B,N,3); mask (B,N)."""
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


def coord_l1(p, q, mask):
    R, mp, mq = kabsch_transform(p, q, mask)
    aligned = (p - mp) @ R.transpose(1, 2) + mq
    return ((aligned - q).abs().sum(-1) * mask.float()).sum() \
        / mask.float().sum().clamp(min=1.0)


def kabsch_rmsd_rows(p, q, mask):
    R, mp, mq = kabsch_transform(p, q, mask)
    aligned = (p - mp) @ R.transpose(1, 2) + mq
    se = (aligned - q).square().sum(-1) * mask.float()
    return (se.sum(1) / mask.float().sum(1).clamp(min=1.0)).sqrt()  # (B,)


def residual_target(pos_cur, quads, quad_tgt):
    cos_c, sin_c = batch_torsion_cossin(pos_cur.detach(), quads)
    ang_t = torch.atan2(quad_tgt[..., 1], quad_tgt[..., 0])
    ang_c = torch.atan2(sin_c, cos_c)
    res = ang_t - ang_c
    return torch.stack([torch.cos(res), torch.sin(res)], dim=-1)


@torch.no_grad()
def run_eval(g, loader, device, rounds):
    g.eval()
    l2s, errs, r0s, r1s = [], [], [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        mask = batch["atom_mask"].bool()
        r0s.append(kabsch_rmsd_rows(batch["pos"], batch["dft_pos"], mask)
                   .cpu().numpy())
        pos = batch["pos"]
        pos_prev = pos
        pred = None
        for _ in range(rounds):
            pred = g(pos, batch["atom_class"], batch["atom_mask"],
                     batch["bond_idx"], batch["bond_mask"],
                     batch["quads"], batch["quad_mask"])
            pos_prev = pos
            pos = apply_torsions_signed(pos, batch["quads"], pred,
                                        batch["frag_mask"], batch["atom_mask"],
                                        batch["quad_mask"], batch["frag_sign"])
        tgt = residual_target(pos_prev, batch["quads"], batch["quad_tgt"])
        m = batch["quad_mask"].unsqueeze(-1).float()
        l2 = ((pred - tgt).square() * m).sum() / m.sum().clamp(min=1.0)
        l2s.append(l2.item())
        d_pred = torch.atan2(pred[..., 1], pred[..., 0])
        d_tgt = torch.atan2(tgt[..., 1], tgt[..., 0])
        err = (d_pred - d_tgt + np.pi) % (2 * np.pi) - np.pi
        errs.append(err.abs()[batch["quad_mask"]].cpu().numpy())
        r1s.append(kabsch_rmsd_rows(pos, batch["dft_pos"], mask).cpu().numpy())
    errs = np.concatenate(errs)
    return (float(np.mean(l2s)), float(np.degrees(np.mean(errs))),
            float(np.degrees(np.median(errs))),
            float(np.concatenate(r0s).mean()), float(np.concatenate(r1s).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="data/pcq_cache_pairs132k")
    ap.add_argument("--labels", default="data/pcq/pairs132k_torsion.npz")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--out-dir", default="runs/torsion2_sup")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--lambda-coord", type=float, default=0.05)
    ap.add_argument("--w-early-round", type=float, default=0.3)
    ap.add_argument("--val-rows", type=int, default=5000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=8)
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
    train_ds = Torsion2Dataset(args.cache_dir, args.labels, args.dftpos,
                               rows[:-args.val_rows])
    val_ds = Torsion2Dataset(args.cache_dir, args.labels, args.dftpos,
                             rows[-args.val_rows:])
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=torsion2_collate, num_workers=8, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=512, shuffle=False, collate_fn=torsion2_collate,
        num_workers=4)
    log(f"train={len(train_ds)} val={len(val_ds)} rounds={args.rounds} "
        f"lambda_coord={args.lambda_coord}")

    g = TorsionGNN2(dim=args.dim, n_layers=args.layers).to(device)
    n_params = sum(p.numel() for p in g.parameters())
    log(f"TorsionGNN2 params: {n_params/1e3:.1f}k")
    opt = torch.optim.AdamW(g.parameters(), lr=args.lr, weight_decay=1e-4)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * s / max(1, args.warmup)
        t = (s - args.warmup) / max(1, args.steps - args.warmup)
        return 1e-5 + 0.5 * (args.lr - 1e-5) * (1 + math.cos(math.pi * t))

    best_val, best_deg, bad = float("inf"), None, 0
    step = 0
    done = False
    while not done:
        for batch in train_loader:
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step)
            batch = {k: v.to(device) for k, v in batch.items()}
            g.train()

            # unrolled rounds; round-r target = residual after rounds < r
            pos = batch["pos"]
            preds = []
            for _ in range(args.rounds):
                pred = g(pos, batch["atom_class"], batch["atom_mask"],
                         batch["bond_idx"], batch["bond_mask"],
                         batch["quads"], batch["quad_mask"])
                pos = apply_torsions_signed(
                    pos, batch["quads"], pred, batch["frag_mask"],
                    batch["atom_mask"], batch["quad_mask"], batch["frag_sign"])
                preds.append(pred)

            m = batch["quad_mask"].unsqueeze(-1).float()
            denom = m.sum().clamp(min=1.0)
            l_tau = 0.0
            pos_tgt = batch["pos"]
            for r, pred in enumerate(preds):
                tgt_r = residual_target(pos_tgt, batch["quads"],
                                        batch["quad_tgt"])
                w = args.w_early_round if r < len(preds) - 1 else 1.0
                l_tau = l_tau + w * (((pred - tgt_r).square() * m).sum() / denom)
                if r < len(preds) - 1:
                    pos_tgt = apply_torsions_signed(
                        pos_tgt, batch["quads"], pred.detach(),
                        batch["frag_mask"], batch["atom_mask"],
                        batch["quad_mask"], batch["frag_sign"])
            l_coord = coord_l1(pos, batch["dft_pos"],
                               batch["atom_mask"].bool())
            loss = l_tau + args.lambda_coord * l_coord

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                log(f"step={step} tau={l_tau.item():.4f} "
                    f"coord={l_coord.item():.3f}A "
                    f"lr={opt.param_groups[0]['lr']:.2e}")
            if step % args.eval_every == 0:
                vl, deg_mean, deg_med, rmsd0, rmsd1 = run_eval(
                    g, val_loader, device, args.rounds)
                log(f"[eval] step={step} val_tau={vl:.4f} |dTau err| "
                    f"mean={deg_mean:.1f}deg median={deg_med:.1f}deg "
                    f"RMSD {rmsd0:.3f} -> {rmsd1:.3f} A (best={best_val:.4f})")
                if vl < best_val - 1e-4:
                    best_val, best_deg, bad = vl, (deg_mean, deg_med), 0
                    torch.save({"g": g.state_dict(), "args": vars(args)},
                               os.path.join(args.out_dir, "best.pt"))
                    log(f"[save] best -> {args.out_dir}/best.pt")
                else:
                    bad += 1
                    if bad >= args.patience:
                        log(f"[early-stop] no val improvement for {bad} evals")
                        done = True
                        break
            if step >= args.steps:
                done = True
                break

    with open(os.path.join(args.out_dir, "final_metrics.json"), "w") as fh:
        json.dump({"best_val_tau": best_val,
                   "val_abs_err_deg_mean": best_deg[0] if best_deg else None,
                   "val_abs_err_deg_median": best_deg[1] if best_deg else None,
                   "steps_run": step}, fh, indent=2)
    log(f"done. best_val_tau={best_val:.4f} steps={step}")


if __name__ == "__main__":
    main()
