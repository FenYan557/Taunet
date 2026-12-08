#!/usr/bin/env python
# Stage 2: couple the pretrained TorsionGNN with DeMol(+LoRA).
#
# TorsionGNN predicts dTau per rotatable bond; apply_torsions rotates
# fragments analytically; the corrected conformer is fed to DeMol.
# Loss = L1(gap) + lambda_tau * torsion supervision (small weight as
# regularizer, so the gap loss cannot push geometry into collapse).
#
# Default backbone ckpt: the scratch LoRA+G run (LoRA trained from zero),
# falling back to pcq_lora_mix_m3d via --ckpt.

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
from demol.torsion import TorsionGNN, apply_torsions
from run_torsion_sup import TorsionDataset, torsion_collate
from eval_pcq_lora import load_finetuned


def frag_collate(batch):
    """torsion_collate + per-quad fragment masks (atoms rotated, b-side or
    smaller side with sign folded into target at build time)."""
    out = torsion_collate(batch)
    b = len(batch)
    n_max = out["pos"].shape[1]
    q_max = out["quads"].shape[1]
    frag = np.zeros((b, q_max, n_max), dtype=bool)
    for k, it in enumerate(batch):
        n = it["n"]
        bonds = it["bond_pairs"]
        for q in range(len(it["quads"])):
            _, a, bb, _ = it["quads"][q]
            adj = [[] for _ in range(n)]
            for x, y in bonds:
                x, y = int(x), int(y)
                if (x == a and y == bb) or (x == bb and y == a):
                    continue
                adj[x].append(y)
                adj[y].append(x)
            seen = np.zeros(n, dtype=bool)
            stack = [int(bb)]
            seen[int(bb)] = True
            while stack:
                u = stack.pop()
                for w in adj[u]:
                    if not seen[w]:
                        seen[w] = True
                        stack.append(w)
            frag[k, q, :n] = seen
    out["frag_mask"] = torch.from_numpy(frag)
    return out


@torch.no_grad()
def evaluate(model, g, loader, standardizer, device, limit=None):
    model.eval(); g.eval()
    errs, seen = [], 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        pred_t = g(batch["pos"], batch["atom_class"], batch["atom_mask"],
                   batch["bond_idx"], batch["bond_mask"],
                   batch["quads"], batch["quad_mask"])
        batch["pos"] = apply_torsions(batch["pos"], batch["quads"], pred_t,
                                      batch["frag_mask"], batch["atom_mask"],
                                      batch["quad_mask"])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(batch, mask_ratio=0.0, coord_noise=0.0)
        pred = out["prop"][:, 0].float() * standardizer.std[0] + standardizer.mean[0]
        errs.append((pred.cpu() - batch["targets"][:, 0].float().cpu()).abs().numpy())
        seen += len(pred)
        if limit and seen >= limit:
            break
    return float(np.concatenate(errs).mean()) * 1000.0


class ValTorsionDataset(torch.utils.data.Dataset):
    """val cache (pcq_cache_v2) + rotatable-bond quads computed on the fly
    from the bond graph is not possible (no bond orders), so val uses the
    same rotatable-bond heuristic on cache bonds: single unknown -> we instead
    reuse quads from the labels file only for train rows; for val we need
    quads too. Simplest: compute quads on the fly with RDKit from SMILES is
    unavailable in cache -> approximate with graph-based rotatable detection.
    """
    pass


def graph_rotatable_quads(n, bonds):
    """Fallback quad detection from the bond graph alone (no bond orders):
    bond (a,b) rotatable-ish if removing it disconnects the graph and both
    sides have >=2 atoms (non-terminal), and neither a nor b is in a ring
    (ring check via cycle basis on the bond graph)."""
    adj = [[] for _ in range(n)]
    for x, y in bonds:
        adj[int(x)].append(int(y))
        adj[int(y)].append(int(x))
    # ring atoms: atoms in any cycle -> use DFS based cycle detection per bond
    quads = []
    for a, b in [(int(x), int(y)) for x, y in bonds]:
        # check bridge: BFS from b without edge a-b reaches a?
        seen = {b}
        stack = [b]
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if (u == a and w == b) or (u == b and w == a):
                    continue
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        if a in seen:
            continue  # ring bond
        na = [x for x in adj[a] if x != b]
        nb = [x for x in adj[b] if x != a]
        if not na or not nb:
            continue
        quads.append((na[0], a, b, nb[0]))
    return quads


class ValDataset(torch.utils.data.Dataset):
    def __init__(self, cache_dir):
        self.ds = QM9Dataset(cache_dir, split_ids=(1,))

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        it = self.ds[i]
        q = graph_rotatable_quads(it["n"], it["bond_pairs"])
        it["quads"] = np.asarray(q, dtype=np.int32).reshape(-1, 4)
        it["quad_tgt"] = np.zeros((len(q), 2), dtype=np.float32)
        return it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/gsup_lora_scratch/best.pt")
    ap.add_argument("--torsion-init", default="runs/torsion_sup/best.pt")
    ap.add_argument("--cache-dir", default="data/pcq_cache_pairs132k")
    ap.add_argument("--labels", default="data/pcq/pairs132k_torsion.npz")
    ap.add_argument("--val-cache-dir", default="data/pcq_cache_v2")
    ap.add_argument("--out-dir", default="runs/torsion_couple")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr-g", type=float, default=3e-4)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lambda-tau", type=float, default=0.1)
    ap.add_argument("--freeze-lora", action="store_true")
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
    for name, p in model.named_parameters():
        p.requires_grad = ("lora_" in name) and not args.freeze_lora
    log(f"backbone={args.ckpt} freeze_lora={args.freeze_lora}")

    g = TorsionGNN().to(device)
    if os.path.exists(args.torsion_init):
        sd = torch.load(args.torsion_init, map_location="cpu")
        g.load_state_dict(sd["g"] if "g" in sd else sd)
        log(f"torsion init <- {args.torsion_init}")
    else:
        log(f"[warn] torsion init missing: {args.torsion_init} (random init)")

    std_mean = torch.tensor(standardizer.mean, dtype=torch.float32, device=device)
    std_std = torch.tensor(standardizer.std, dtype=torch.float32, device=device)

    n_total = len(QM9Dataset(args.cache_dir, split_ids=(0,)))
    train_ds = TorsionDataset(args.cache_dir, args.labels, np.arange(n_total))
    loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=frag_collate, num_workers=8, drop_last=True)
    val_ds = ValDataset(args.val_cache_dir)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=512, shuffle=False, collate_fn=frag_collate,
        num_workers=4)
    log(f"train={len(train_ds)} val={len(val_ds)}")

    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad],
         "lr": args.lr_lora},
        {"params": g.parameters(), "lr": args.lr_g},
    ], weight_decay=1e-4)

    g_dummy = TorsionGNN().to(device)
    for p_ in g_dummy.parameters():
        p_.requires_grad = False
    with torch.no_grad():
        for p_ in g_dummy.head[-1:]:
            pass
    # baseline: identity torsion (pred=(1,0)) == no rotation; emulate by
    # zeroing head output norm -- simpler: evaluate model without G
    base_errs = []
    model.eval()
    with torch.no_grad():
        seen = 0
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(batch, mask_ratio=0.0, coord_noise=0.0)
            pred = out["prop"][:, 0].float() * std_std[0] + std_mean[0]
            base_errs.append((pred.cpu() - batch["targets"][:, 0].float().cpu()).abs().numpy())
            seen += len(pred)
            if seen >= args.eval_limit:
                break
    base_mae = float(np.concatenate(base_errs).mean()) * 1000.0
    del g_dummy
    log(f"[eval] step=0 backbone-only val MAE = {base_mae:.1f} meV")
    best = base_mae

    step = 0
    done = False
    while not done:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            model.train(); g.train()
            pred_t = g(batch["pos"], batch["atom_class"], batch["atom_mask"],
                       batch["bond_idx"], batch["bond_mask"],
                       batch["quads"], batch["quad_mask"])
            batch["pos"] = apply_torsions(batch["pos"], batch["quads"], pred_t,
                                          batch["frag_mask"], batch["atom_mask"],
                                          batch["quad_mask"])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(batch, mask_ratio=0.0, coord_noise=0.0)
            pred = out["prop"][:, 0].float() * std_std[0] + std_mean[0]
            l1 = (pred - batch["targets"][:, 0].float()).abs().mean()
            m = batch["quad_mask"].unsqueeze(-1).float()
            l_tau = ((pred_t - batch["quad_tgt"]).square() * m).sum() \
                / m.sum().clamp(min=1.0)
            loss = l1 + args.lambda_tau * l_tau
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad]
                + list(g.parameters()), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                log(f"step={step} l1={l1.item()*1000:.1f}meV tau={l_tau.item():.4f}")
            if step % args.eval_every == 0:
                mae_g = evaluate(model, g, val_loader, standardizer, device,
                                 limit=args.eval_limit)
                log(f"[eval] step={step} Torsion+LoRA val MAE = {mae_g:.1f} meV "
                    f"(best={best:.1f})")
                if mae_g < best:
                    best = mae_g
                    torch.save({"model": model.state_dict(), "g": g.state_dict(),
                                "args": vars(args)},
                               os.path.join(args.out_dir, "best.pt"))
                    log(f"[save] best -> {args.out_dir}/best.pt")
            if step >= args.steps:
                done = True
                break

    torch.save({"model": model.state_dict(), "g": g.state_dict(),
                "args": vars(args)}, os.path.join(args.out_dir, "last.pt"))
    with open(os.path.join(args.out_dir, "final_metrics.json"), "w") as fh:
        json.dump({"baseline_mae_meV": base_mae, "best_val_mae_meV": best},
                  fh, indent=2)
    log(f"done. baseline={base_mae:.1f} best Torsion+LoRA={best:.1f} meV")


if __name__ == "__main__":
    main()
