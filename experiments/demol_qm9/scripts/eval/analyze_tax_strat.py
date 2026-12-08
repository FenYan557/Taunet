"""Stratified conformation-tax analysis for a finetuned DeMol."""
import argparse
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from eval_pcq_lora import load_finetuned  # noqa: E402
from demol.qm9 import QM9Dataset, qm9_collate  # noqa: E402
from run_common import resolve_device  # noqa: E402


def predict_all(model, std, cache_dir, split, device, batch_size=256):
    ds = QM9Dataset(cache_dir, split_ids=(0, 1, 2))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size,
                                         shuffle=False, collate_fn=qm9_collate)
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device, dtype=torch.bfloat16):
                out = model({**batch, "targets": batch["targets"]},
                            mask_ratio=0.0, coord_noise=0.0)
            p = out["prop"][:, 0].float().cpu().numpy()
            t = batch["targets"][:, 0].float().cpu().numpy()
            preds.append(p * std.std[0] + std.mean[0])
            trues.append(t)
    return np.concatenate(preds), np.concatenate(trues)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rdkit-cache", default="data/pcq_cache_holdout_rdkit")
    ap.add_argument("--dft-cache", default="data/pcq_cache_holdout_dft")
    ap.add_argument("--jsonl", default="data/pcq/holdout_rdkit_common.jsonl.gz")
    ap.add_argument("--split", default="train")
    args = ap.parse_args()

    device = resolve_device("auto")
    model, std = load_finetuned(args.ckpt, None, None)
    model = model.to(device).eval()

    pr, tr = predict_all(model, std, args.rdkit_cache, args.split, device)
    pd2, td = predict_all(model, std, args.dft_cache, args.split, device)
    assert np.allclose(tr, td, atol=1e-4), "labels mismatch between caches"
    err_r = np.abs(pr - tr)
    err_d = np.abs(pd2 - td)
    print(f"[info] n={len(tr)}  overall: RDKit {err_r.mean() * 1000:.1f} / "
          f"DFT {err_d.mean() * 1000:.1f} / tax {(err_r - err_d).mean() * 1000:.1f} meV")

    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    rotb, natoms = [], []
    with gzip.open(args.jsonl, "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            lab = rec.get("labels") or {}
            if isinstance(lab, str):
                lab = json.loads(lab)
            smi = (lab.get("object") or {}).get("SMILES") or rec.get("smiles") or rec.get("smi")
            m = Chem.MolFromSmiles(smi) if smi else None
            rotb.append(rdMolDescriptors.CalcNumRotatableBonds(m) if m else -1)
            natoms.append(m.GetNumHeavyAtoms() if m else -1)
    rotb = np.asarray(rotb)
    natoms = np.asarray(natoms)
    assert len(rotb) == len(tr), f"jsonl rows {len(rotb)} != cache rows {len(tr)}"

    def report(name, values, bins):
        print(f"=== by {name} ===")
        print(f"{'bin':>10} {'n':>6} {'RDKit':>8} {'DFT':>8} {'tax':>8}")
        for lo, hi in bins:
            m = (values >= lo) & (values <= hi)
            if m.sum() < 30:
                continue
            tag = f"{lo}-{hi}"
            print(f"{tag:>10} {m.sum():>6} {err_r[m].mean() * 1000:>8.1f} "
                  f"{err_d[m].mean() * 1000:>8.1f} "
                  f"{(err_r - err_d)[m].mean() * 1000:>8.1f}")

    report("rotatable bonds", rotb, [(0, 1), (2, 3), (4, 6), (7, 99)])
    report("heavy atoms", natoms, [(3, 12), (13, 18), (19, 24), (25, 60)])


if __name__ == "__main__":
    main()
