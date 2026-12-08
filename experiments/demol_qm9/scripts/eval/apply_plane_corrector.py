#!/usr/bin/env python
"""TauNet 面间角修正器的坐标级应用 + 修正前后对照（12-08，学长方案臂
planecorr_mskanneal 的裁判管线；§50 apply_tau_corrector 的面间角版）。

模型（plane_tau=True，可选 plane_dir_dft）输出逐面间键 δ（rad，θ 空间
可加）；手术 = 绕面间键轴右手系旋转 v 侧子树 +δ（rotate_side，§54 已
验证"绕轴 +φ => θ+φ"约定与子树独立性，自校验 1e-5° 量级）。
bond_pairs 约定与 plane_table_correct 一致：bond_offsets 切片、分子内
局部索引。

两种模式：
  sanity   pairs132k val 切片（有 DFT 配对）：报告修正前后
           ① 轨道残差 |α(θ)−α(θ_tgt)|（α=|wrap_p180 θ|，商空间，§48 终点）
           ② Kabsch RMSD vs DFT（全原子，float64）
           ③ 手术自校验：术后坐标重算 θ vs θ_in+δ（max 误差，deg）
           不写 cache。
  correct  pcq_cache_v2 valid（split=1，73,257 条）：写出修正版 cache
           （复制全部数组、覆写 pos.npy），供 DFT 裁判 eval_pcq_lora.py。

用法（repo 根目录）：
  python scripts/eval/apply_plane_corrector.py --mode sanity \
      --ckpt runs/taunet_planecorr_mskanneal/last.pt --ema
  python scripts/eval/apply_plane_corrector.py --mode correct \
      --ckpt runs/taunet_planecorr_mskanneal/last.pt --ema \
      --cache data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
      --plane-plans data/pcq_cache_v2_pplanes \
      --out data/pcq_cache_v2_planefix_mskanneal
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE),
           os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from demol.taunet import (TauNet, TauNetConfig, TauPairDataset,
                          _batch_plane_feats, taunet_collate)
from plane_table_correct import kabsch_rmsd, load_ppl, mol_plane_item, rotate_side


def wrap_p180(d):
    return np.remainder(d + np.pi / 2, np.pi) - np.pi / 2


def load_model(ckpt: str, ema: bool, device: str) -> TauNet:
    ck = torch.load(ckpt, map_location="cpu")
    cfg = TauNetConfig(**{k: v for k, v in ck["cfg"].items()
                          if k in TauNetConfig.__dataclass_fields__})
    if not cfg.plane_tau:
        raise SystemExit("ckpt 不是面间角臂（plane_tau=False）")
    model = TauNet(cfg).to(device)
    sd = model.state_dict()
    src = ck["ema"] if ema else ck["model"]
    for k in sd:
        if k in src:
            sd[k] = src[k].to(sd[k].dtype)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


@torch.no_grad()
def predict_dtau(model, loader, device, rounds):
    """逐样本收集 dtau_cum（rad）+ theta_in，list[(ndarray, ndarray)]。"""
    out_rows = []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True)
                 for k, v in batch.items()}
        with torch.autocast("cuda", torch.bfloat16, enabled=device == "cuda"):
            out = model(batch, rounds=rounds)
        dtc = out["dtau_cum"].float().cpu()
        th0 = batch["theta_in"].float().cpu()
        qb = batch["quad_bond"].cpu()
        for k in range(dtc.shape[0]):
            # 槽位数 = quad_bond>=0 的个数（ipb 全槽位，含 ok_r=False 的空洞；
            # 不能用 quad_mask.sum()——退化键口罩会造成 δ 与 ipb 错位）。
            # 口罩槽 δ=0，surgery_one 按 |δ|<1e-9 自动跳过。
            nq = int((qb[k] >= 0).sum().item())
            out_rows.append((dtc[k, :nq].numpy().astype(np.float64),
                             th0[k, :nq].numpy().astype(np.float64)))
    return out_rows


def surgery_one(pos, bond_pairs, item, dtau):
    """单分子面间角手术：逐 ipb 键绕轴旋转 δ。返回 (新 pos, n_ok, n_skip)。"""
    p = item["ipb"].shape[0]
    pos_cur = pos.astype(np.float64).copy()
    n_ok = n_skip = 0
    for j in range(min(p, len(dtau))):
        phi = float(dtau[j])
        if abs(phi) < 1e-9:
            n_skip += 1
            continue
        u, v = int(item["ipb"][j, 0]), int(item["ipb"][j, 1])
        pos2, done = rotate_side(pos_cur, u, v, phi, bond_pairs)
        if done:
            pos_cur = pos2
            n_ok += 1
        else:
            n_skip += 1
    return pos_cur, n_ok, n_skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("sanity", "correct"), required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--cache", default="")
    ap.add_argument("--plans", default="")
    ap.add_argument("--plane-plans", default="")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--out", default="", help="correct 模式：修正版 cache 目录")
    ap.add_argument("--split-id", type=int, default=1,
                    help="correct 模式选行 split 值（pcq_cache_v2 valid=1；"
                         "holdout 全 0 用 --split-id 0）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.ckpt, args.ema, device)
    rounds = model.cfg.rounds
    print(f"[apply-plane] ckpt={args.ckpt} ema={args.ema} rounds={rounds} "
          f"plane_dir_dft={model.cfg.plane_dir_dft} "
          f"cap={model.cfg.max_dtau_deg:.2f}deg", flush=True)

    if args.mode == "sanity":
        cache = args.cache or "data/pcq_cache_pairs132k"
        plans_dir = args.plans or "data/pcq_cache_pairs132k_plans"
        ppl_dir = args.plane_plans or "data/pcq_cache_pairs132k_pplanes"
        ds = TauPairDataset(cache, args.dftpos, plans_dir,
                            split_ids=(0,), carve="val", val_mod=50,
                            subset=args.limit, plane_plan_dir=ppl_dir)
    else:
        from eval_taunet_pcq import TauOfficialValid
        cache = args.cache or "data/pcq_cache_v2"
        plans_dir = args.plans or "data/pcq_cache_v2_plans"
        ppl_dir = args.plane_plans or "data/pcq_cache_v2_pplanes"
        if not args.out:
            raise SystemExit("correct 模式必须给 --out")
        ds = TauOfficialValid(cache, plans_dir, plane_plan_dir=ppl_dir,
                              split_ids=(args.split_id,))
        if args.limit:
            ds.rows = ds.rows[:args.limit]

    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=taunet_collate, num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0, pin_memory=True)

    t0 = time.time()
    pred_rows = predict_dtau(model, loader, device, rounds)
    rows = [int(r) for r in ds.rows]
    assert len(pred_rows) == len(rows)
    all_dt = np.concatenate([d for d, _ in pred_rows if len(d)]) \
        if any(len(d) for d, _ in pred_rows) else np.zeros(0)
    print(f"[apply-plane] predicted {len(rows)} rows "
          f"mean|delta|={np.degrees(np.abs(all_dt).mean()):.2f}deg "
          f"p90={np.degrees(np.percentile(np.abs(all_dt), 90)):.1f}deg "
          f"({time.time() - t0:.0f}s)", flush=True)

    if args.mode == "sanity":
        # 轨道残差（τ 空间精确）+ RMSD + 手术自校验（数据取 ds[k]，
        # 与 plane_table_correct sanity 同约定：item 自带 pos/pos_dft/bond_pairs）
        orb_b, orb_a, rmsd_b, rmsd_a, selfchk = [], [], [], [], []
        n_ok_all = n_skip_all = 0
        for k, (row, (dtau, th0)) in enumerate(zip(rows, pred_rows)):
            it = ds[k]
            item = {"n": it["n"], "frag_atoms": it["frag_atoms"],
                    "frag_ptr": it["frag_ptr"], "frag_meta": it["frag_meta"],
                    "ipb": it["ipb"]}
            p = item["ipb"].shape[0]
            if p == 0:
                continue
            pos_r = np.asarray(it["pos"], dtype=np.float64)
            pos_d = np.asarray(it["pos_dft"], dtype=np.float64)
            _fr, th_r, ok_r = _batch_plane_feats(
                pos_r.astype(np.float32)[None], [item], p)
            _fd, th_d, ok_d = _batch_plane_feats(
                pos_d.astype(np.float32)[None], [item], p)
            th_r = np.asarray(th_r[0], dtype=np.float64)
            th_d = np.asarray(th_d[0], dtype=np.float64)
            m = np.asarray(ok_r[0] & ok_d[0], dtype=bool)
            if m.any():
                orb_b.append(np.abs(np.abs(wrap_p180(th_r[m]))
                                    - np.abs(wrap_p180(th_d[m]))))
                th_f = th_r + np.concatenate(
                    [dtau, np.zeros(p - len(dtau))])
                orb_a.append(np.abs(np.abs(wrap_p180(th_f[m]))
                                    - np.abs(wrap_p180(th_d[m]))))
            pos_f, n_ok, n_skip = surgery_one(pos_r, it["bond_pairs"],
                                              item, dtau)
            n_ok_all += n_ok
            n_skip_all += n_skip
            rmsd_b.append(kabsch_rmsd(pos_r, pos_d))
            rmsd_a.append(kabsch_rmsd(pos_f, pos_d))
            if n_ok:
                _ff, th_chk, ok_f = _batch_plane_feats(
                    pos_f.astype(np.float32)[None], [item], p)
                th_chk = np.asarray(th_chk[0], dtype=np.float64)
                th_f = th_r + np.concatenate(
                    [dtau, np.zeros(p - len(dtau))])
                dd = np.remainder(th_chk - th_f + np.pi, 2 * np.pi) - np.pi
                mf = np.asarray(ok_f[0] & ok_r[0], dtype=bool)
                if mf.any():
                    selfchk.append(np.abs(dd[mf]))
            if (k + 1) % 500 == 0:
                print(f"[apply-plane] sanity {k + 1}/{len(rows)} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        rb = np.degrees(np.concatenate(orb_b)) if orb_b else np.zeros(1)
        ra = np.degrees(np.concatenate(orb_a)) if orb_a else np.zeros(1)
        sc = np.degrees(np.concatenate(selfchk)) if selfchk else np.zeros(1)
        report = {
            "ckpt": os.path.abspath(args.ckpt), "ema": args.ema,
            "rounds": rounds, "plane_dir_dft": model.cfg.plane_dir_dft,
            "cap_deg": model.cfg.max_dtau_deg,
            "n_mol": len(rows), "n_applied": n_ok_all,
            "n_skipped": n_skip_all,
            "orbit_resid_deg_before": {"mean": float(rb.mean()),
                                       "p50": float(np.median(rb))},
            "orbit_resid_deg_after": {"mean": float(ra.mean()),
                                      "p50": float(np.median(ra))},
            "rmsd_before": {"mean": float(np.mean(rmsd_b)),
                            "p50": float(np.median(rmsd_b))},
            "rmsd_after": {"mean": float(np.mean(rmsd_a)),
                           "p50": float(np.median(rmsd_a))},
            "surgery_selfcheck_max_deg": float(sc.max()),
        }
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        out_json = os.path.join(os.path.dirname(os.path.abspath(args.ckpt)),
                                "plane_corrector_sanity.json")
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print(f"[done] -> {out_json}", flush=True)
        return

    # ---- correct：写修正版 cache -------------------------------------------
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} 已存在，拒绝覆盖（先手动删）")
    shutil.copytree(cache, args.out)
    arr = {k: np.load(os.path.join(cache, f"{k}.npy"), mmap_mode="r")
           for k in ("pos", "atom_offsets", "bond_offsets", "bond_pairs")}
    atom_off, bond_off = arr["atom_offsets"], arr["bond_offsets"]
    pos_all = np.asarray(arr["pos"]).copy()
    ppl = load_ppl(ppl_dir)
    n_ok_all = n_skip_all = 0
    for i, (row, (dtau, _th0)) in enumerate(zip(rows, pred_rows)):
        a0, a1 = int(atom_off[row]), int(atom_off[row + 1])
        b0, b1 = int(bond_off[row]), int(bond_off[row + 1])
        bp = np.asarray(arr["bond_pairs"][b0:b1], dtype=np.int64)
        item = mol_plane_item(ppl, row, a1 - a0)
        pos_f, n_ok, n_skip = surgery_one(
            np.asarray(pos_all[a0:a1]), bp, item, dtau)
        pos_all[a0:a1] = pos_f
        n_ok_all += n_ok
        n_skip_all += n_skip
        if (i + 1) % 5000 == 0:
            print(f"[apply-plane] surgery {i + 1}/{len(rows)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    np.save(os.path.join(args.out, "pos.npy"), pos_all.astype(np.float32))
    meta = {"src_cache": os.path.abspath(cache),
            "ckpt": os.path.abspath(args.ckpt), "ema": args.ema,
            "rounds": rounds, "plane_dir_dft": model.cfg.plane_dir_dft,
            "cap_deg": model.cfg.max_dtau_deg,
            "n_corrected_rows": len(rows),
            "n_applied": n_ok_all, "n_skipped": n_skip_all}
    with open(os.path.join(args.out, "planefix_meta.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(f"[done] corrected cache -> {args.out} "
          f"applied={n_ok_all} skipped={n_skip_all} "
          f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()