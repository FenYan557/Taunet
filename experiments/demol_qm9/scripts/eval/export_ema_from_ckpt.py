"""Export an EMA-merged fine-tune-ready checkpoint from a training checkpoint.

Usage:
    python scripts/export_ema_from_ckpt.py --ckpt runs/pretrain_qm9_m3d/last.pt \
        --out runs/pretrain_qm9_m3d/ema_last.pt [--live]

Output format matches scripts.run_common.export_ema_checkpoint():
    {"model": state_dict, "step": int, "model_config": dict}
so that run_finetune.py --pretrained can consume it directly.
"""
from __future__ import annotations

import argparse
import os

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="training checkpoint (last.pt / step_*.pt)")
    ap.add_argument("--out", required=True, help="destination .pt path")
    ap.add_argument("--live", action="store_true",
                    help="export the live weights instead of the EMA shadow")
    args = ap.parse_args()

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = {k: v.detach().clone() for k, v in payload["model"].items()}

    ema = payload.get("ema")
    if not args.live and ema:
        shadow = ema.get("shadow", ema) if isinstance(ema, dict) else ema
        n = 0
        for k, v in shadow.items():
            if k in state and torch.is_tensor(v) and v.dtype.is_floating_point:
                state[k] = v.to(state[k].dtype)
                n += 1
        print(f"[export] merged {n} EMA tensors over live state")
    else:
        print("[export] no EMA found (or --live): exporting live weights")

    out = {
        "model": state,
        "step": int(payload.get("step", 0)),
        "model_config": payload.get("model_config"),
    }
    if payload.get("standardizer") is not None:
        out["standardizer"] = payload["standardizer"]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    torch.save(out, tmp)
    os.replace(tmp, args.out)
    print(f"[export] step={out['step']} -> {args.out} "
          f"({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
