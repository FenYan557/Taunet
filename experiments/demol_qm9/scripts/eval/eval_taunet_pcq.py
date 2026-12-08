#!/usr/bin/env python
"""TauNet 官方口径补测：PCQ valid 全量（RDKit 现场构象，gap MAE meV）。

评估集与 ``eval_pcq_zeroshot_unified.py`` 完全同口径（pcq_cache_v2 split=1 +
pcq_cache_v2_plans，73,257 条），差异仅在模型本身：TauNet 直接输出 meV
（训练目标即 meV），标签 = cache targets[:,0](eV) x1000，不经 standardizer。

valid 无 DFT 几何 -> 只出双读数：A 臂 rounds=0（T0）与 B 臂 rounds=R
（修正头启用）；C/D 臂不适用（C 需 DFT 坐标、D 的 shuffle 诊断在
pairs132k val 切片上做过了）。pos_dft 置零占位（collate 形状对齐用，
不参与任何计算）。

用法::

    python scripts/eval/eval_taunet_pcq.py \
        --ckpt runs/taunet_probe/last.pt \
        --cache data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
        --rounds 0 1 --batch-size 512
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

# 直跑（scripts/eval/ 下）与符号链接（scripts/ 根）两种布局都兼容。
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE),
           os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from demol.qm9 import QM9Dataset
from demol.taunet import TauNet, TauNetConfig, taunet_collate


class TauOfficialValid(QM9Dataset):
    """PCQ valid（官方评估分布）：RDKit 构象 + quads；无 DFT 几何、无配对。

    plane_plan_dir 非空 = 面间角臂：getitem 改带面计划（面间角特征由
    collate 从 RDKit 现场构象计算；pos_dft 为零占位 -> oracle 通道自动
    置零，不参与 A/B 臂）。
    """

    def __init__(self, cache_dir: str, plan_dir: str,
                 plane_plan_dir: str | None = None,
                 split_ids: tuple = (1,)):
        super().__init__(cache_dir, split_ids=split_ids)
        from demol.corrector import load_plan_arrays

        n_cache = len(self.arrays["index"])
        self.plans = load_plan_arrays(plan_dir)
        if int(self.rows[-1]) >= len(self.plans["n_atoms"]):
            raise ValueError(
                f"{plan_dir} 只覆盖 {len(self.plans['n_atoms'])} 行，"
                f"valid 需要到行 {int(self.rows[-1])}")
        self.quad_atoms = self.plans["quad_atoms"]
        self.quad_offsets = self.plans["quad_offsets"]
        self.ppl = None
        if plane_plan_dir:
            self.ppl = {
                k: np.load(os.path.join(plane_plan_dir, f"{k}.npy"),
                           mmap_mode="r")
                for k in ("frag_atoms", "frag_ptr", "frag_mol_offsets",
                          "ipb_atoms", "ipb_frags", "ipb_offsets", "n_atoms",
                          "frag_meta")
            }
            if int(self.rows[-1]) >= len(self.ppl["n_atoms"]):
                raise ValueError(
                    f"{plane_plan_dir} 只覆盖 {len(self.ppl['n_atoms'])} 行，"
                    f"valid 需要到行 {int(self.rows[-1])}")

    def __getitem__(self, k: int) -> dict:
        item = super().__getitem__(k)
        row = int(self.rows[k])
        q0 = int(self.quad_offsets[row])
        q1 = int(self.quad_offsets[row + 1])
        quads = np.asarray(self.quad_atoms[q0:q1], dtype=np.int64).reshape(-1, 4)
        out = {
            "n": item["n"],
            "m": item["m"],
            "pos": item["pos"],
            "pos_dft": np.zeros((item["n"], 3), dtype=np.float32),
            "atom_class": np.asarray(item["atom_class"], dtype=np.int64),
            "bond_pairs": item["bond_pairs"],
            "bond_class": item["bond_class"],
            "line_shared": item["line_shared"],
            "spd_line": item["spd_line"],
            "quads": quads,
            "gap_eV": float(item["targets"][0]),
        }
        if self.ppl is not None:
            f0 = int(self.ppl["frag_mol_offsets"][row])
            f1 = int(self.ppl["frag_mol_offsets"][row + 1])
            a0 = int(self.ppl["frag_ptr"][f0])
            a1 = int(self.ppl["frag_ptr"][f1])
            p0 = int(self.ppl["ipb_offsets"][row])
            p1 = int(self.ppl["ipb_offsets"][row + 1])
            out["frag_atoms"] = np.asarray(
                self.ppl["frag_atoms"][a0:a1], dtype=np.int64)
            out["frag_ptr"] = np.asarray(
                self.ppl["frag_ptr"][f0:f1 + 1], dtype=np.int64) - a0
            out["frag_meta"] = np.asarray(
                self.ppl["frag_meta"][f0:f1], dtype=np.int64)
            out["ipb"] = np.concatenate([
                np.asarray(self.ppl["ipb_atoms"][p0:p1], dtype=np.int64),
                np.asarray(self.ppl["ipb_frags"][p0:p1], dtype=np.int64),
            ], axis=1)
        return out


@torch.no_grad()
def run(model, loader, device, rounds: int, amp: bool) -> tuple[float, int]:
    tot, cnt = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            out = model(batch, rounds=rounds)
        y = batch["gap"]                      # collate 已 x1000 -> meV
        tot += (out["gap"].float() - y).abs().sum().item()
        cnt += y.numel()
    return tot / max(cnt, 1), cnt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", default="data/pcq_cache_v2")
    ap.add_argument("--plans", default="data/pcq_cache_v2_plans")
    ap.add_argument("--plane-plans", default="",
                    help="面计划目录（面间角臂；须与训练 ckpt 的 plane_tau 一致）")
    ap.add_argument("--rounds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--ema", action="store_true",
                    help="用 ckpt 里的 EMA 权重（默认 raw last）")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--tag", default="", help="结果 json 后缀（默认用 ckpt 名）")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = TauNetConfig(**{k: v for k, v in ck["cfg"].items()
                          if k in TauNetConfig.__dataclass_fields__})
    model = TauNet(cfg).to(device)
    if args.ema:
        sd = model.state_dict()
        for k in sd:
            if k in ck["ema"]:
                sd[k] = ck["ema"][k].to(sd[k].dtype)
        model.load_state_dict(sd, strict=True)
    else:
        model.load_state_dict(ck["model"], strict=True)

    if bool(args.plane_plans) != bool(ck["cfg"].get("plane_tau", False)):
        print("[eval-pcq] 警告：--plane-plans 与 ckpt 的 plane_tau 标记不一致",
              flush=True)
    ds = TauOfficialValid(args.cache, args.plans,
                          plane_plan_dir=args.plane_plans or None)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=taunet_collate, num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0, pin_memory=True)

    results = {}
    t0 = time.time()
    model.eval()
    for r in args.rounds:
        mae, n = run(model, loader, device, r, amp=device == "cuda")
        results[f"rounds{r}_mae"] = mae
        print(f"[eval-pcq] ckpt={os.path.basename(args.ckpt)} "
              f"n={n} rounds={r} gap_mae={mae:.2f} meV "
              f"({time.time() - t0:.0f}s)", flush=True)
    out = os.path.join(os.path.dirname(args.ckpt) or ".",
                       f"eval_pcq_valid{('_' + args.tag) if args.tag else ''}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"ckpt": os.path.abspath(args.ckpt),
                   "cache": args.cache, "n": n,
                   "gap_mean_meV": float(ds.arrays["targets"]
                                         [ds.rows].mean() * 1000.0),
                   **results}, f, ensure_ascii=False, indent=2)
    print(f"[eval-pcq] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
