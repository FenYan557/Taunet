#!/usr/bin/env python
"""官方口径零样本评测：valid split 全量、RDKit 现场构象输入、gap MAE meV。

不需要 DFT 坐标（评测侧本来就没有）：只跑 RDKit 输入 + rounds 扫描。
评测集 = cache 中 split==1 的行（如 demol 仓库 pcq_cache_v2 的 73,257 条
valid），或任意 cache + --split-value。

用法：
    python scripts/eval_pcq.py \
        --cache data/pcq_cache_valid --ckpt runs/full_dual12/ema.pt \
        --rounds 0 1 --batch-size 256
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

from taunet.config import TauNetConfig  # noqa: E402
from taunet.data import TauDataset, tau_collate  # noqa: E402
from taunet.model import TauNet  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TauNet official zero-shot eval")
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpt", required=True, help="train.py 产出的 last.pt/ema.pt")
    p.add_argument("--plans", default="", help="旧格式 plans 目录")
    p.add_argument("--split-value", type=int, default=1)
    p.add_argument("--rounds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--out", default="", help="结果写 json（可选）")
    return p.parse_args()


@torch.no_grad()
def gap_mae(model, loader, device, rounds: int, amp: bool) -> float:
    tot, cnt = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            out = model(batch, rounds=rounds)
        y = batch["gap"].float()
        tot += (out["gap"].float() - y).abs().sum().item()
        cnt += y.numel()
    return tot / max(cnt, 1)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = TauNetConfig(**{k: v for k, v in ck["cfg"].items()
                          if k in TauNetConfig.__dataclass_fields__})
    model = TauNet(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    ds = TauDataset(args.cache, plans=args.plans, carve="all",
                    split_value=args.split_value)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=tau_collate, num_workers=8, pin_memory=True)
    print(f"[eval] n={len(ds)} device={device} amp={amp}", flush=True)

    res: dict[str, float] = {}
    for r in args.rounds:
        mae = gap_mae(model, loader, device, rounds=r, amp=amp)
        res[f"rounds{r}_mae_meV"] = mae
        print(f"[eval] rounds={r} gap MAE = {mae:.1f} meV", flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"ckpt": args.ckpt, "cache": args.cache,
                       "n": len(ds), **res}, f, ensure_ascii=False, indent=2)
        print(f"[eval] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
