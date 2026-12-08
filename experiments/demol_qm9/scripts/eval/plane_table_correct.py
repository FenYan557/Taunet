#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""查表式面修正器（plane table corrector）—— 2026-12-08 用户拍板"试试看"。

零训练：plane_pref.py 全量统计显示 DFT 系统性更共面（α 系统性位移
-4 ~ -11.5 度按面型，§53）。本脚本把系统性偏好兑现成坐标：
  fit     从 data/pcq/plane_pref.npz（pairs132k 全量扫描）拟合查表：
          per 面型 x α_in 10 度 bin -> median(α_t)（L1 一致）；bin 内
          样本 <20 回退到面型中位。
  sanity  pairs132k val 切片：手术前后对比 ① 轨道残差 |α-α_t|
          （期望 14.9 -> ~13，系统性成分兑现）② Kabsch RMSD vs DFT
          ③ 手术自校验（旋转后实测 wrap_p180(θ) == 目标 α_pred，验证
          符号约定与子树独立性）。
  correct pcq_cache_v2 valid 全量 73,257：写修正版 cache（复制数组 +
          覆写 pos.npy），供 eval_pcq_lora.py 裁判（基线 134.42，§50）。

手术 = 面间键轴 (u->v) 子树旋转（Rodrigues，BFS 取 v 侧；轴必须是树边，
环边跳过并计数）。旋转 v 侧 +φ（右手系）=> θ_new = θ + φ（§53 推导）。
目标 φ = sign(wrap_p180(θ_in)) x (α_pred − α_in)。不同轴的旋转互不影响
各自的 θ（刚性侧整体转），顺序无关。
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

from demol.taunet import _batch_plane_feats  # noqa: E402  θ 与训练特征同定义

NAME2K = {"sp2": 0, "arom": 1, "carbonyl": 2}


def cat_name(ka: int, kb: int) -> str:
    a, b = sorted((int(ka), int(kb)))
    return f"{a}-{b}"


def wrap_p180(d):
    return np.mod(d + np.pi / 2, np.pi) - np.pi / 2


# --------------------------------------------------------------- fit
def fit_table(npz_path: str, out: str) -> None:
    z = np.load(npz_path, allow_pickle=True)
    ar = np.degrees(z["alpha_r"])            # α_in（RDKit 侧）
    ad = np.degrees(z["alpha_d"])            # α_t（DFT 侧）
    cats = z["cats"].astype(str)
    ncats = np.array([cat_name(*[NAME2K[x] for x in c.split("-")])
                      for c in cats])
    table = {}
    for c in sorted(set(ncats.tolist())):
        m = ncats == c
        r, d = ar[m], ad[m]
        bin_med, bcnt = [], []
        for lo in range(0, 90, 10):
            mb = (r >= lo) & (r < lo + 10)
            nb = int(np.count_nonzero(mb))
            bcnt.append(nb)
            bin_med.append(float(np.median(d[mb])) if nb >= 20 else None)
        table[c] = {"bin_medians": bin_med, "bin_counts": bcnt,
                    "median": float(np.median(d)), "n": int(len(d))}
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"bins_deg": list(range(0, 100, 10)), "fallback_min_n": 20,
                   "src": os.path.abspath(npz_path), "table": table},
                  f, ensure_ascii=False, indent=2)
    print(f"[fit] -> {out}")
    for c, v in sorted(table.items()):
        bm = ["%.1f" % x if x is not None else "-" for x in v["bin_medians"]]
        print(f"  cat {c} n={v['n']} med={v['median']:.1f} bins={bm}")


class TableLookup:
    def __init__(self, table_path: str):
        with open(table_path, encoding="utf-8") as f:
            self.t = json.load(f)["table"]

    def predict(self, cat: str, alpha_in_deg: float) -> float:
        v = self.t.get(cat)
        if v is None:
            return alpha_in_deg
        b = int(min(max(alpha_in_deg, 0.0), 89.999) // 10)
        m = v["bin_medians"][b]
        return float(m) if m is not None else float(v["median"])


# --------------------------------------------------------------- 手术
def rotate_side(pos, u, v, phi, bond_pairs):
    """绕轴 (u->v) 右手系旋转 v 侧子树 +phi（Rodrigues，float64）。
    返回 (新 pos, 是否成功)；轴非树边（环边）或退化返回 (原 pos, False)。"""
    n = pos.shape[0]
    adj = [[] for _ in range(n)]
    for a, b in bond_pairs:
        a, b = int(a), int(b)
        adj[a].append(b)
        adj[b].append(a)
    seen = np.zeros(n, dtype=bool)
    stack = [v]
    seen[v] = True
    while stack:
        x = stack.pop()
        for w in adj[x]:
            if w == u or seen[w]:
                continue
            seen[w] = True
            stack.append(w)
    side = np.flatnonzero(seen)
    if len(side) == 0 or len(side) == n:
        return pos, False
    e = pos[v] - pos[u]
    le = float(np.linalg.norm(e))
    if le < 1e-8:
        return pos, False
    e = e / le
    c, s = float(np.cos(phi)), float(np.sin(phi))
    p = pos[side] - pos[u]
    pr = p * c + np.cross(e, p) * s + e * (p @ e)[:, None] * (1.0 - c)
    out = pos.copy()
    out[side] = pos[u] + pr
    return out, True


def correct_one(pos, bond_pairs, item, tbl: TableLookup, deadband_deg=0.5):
    """单分子查表修正。返回 (新 pos float64, n_applied, n_skipped, targets)。"""
    ipb = item["ipb"]
    if ipb.shape[0] == 0:
        return pos.astype(np.float64), 0, 0, []
    p = ipb.shape[0]
    _, th, ok = _batch_plane_feats(pos.astype(np.float32)[None], [item], p)
    pos_cur = pos.astype(np.float64).copy()
    n_ok = n_skip = 0
    targets = []                       # (j, sign, α_pred) 供自校验
    for j in range(p):
        if not ok[0, j]:
            n_skip += 1
            continue
        ka = int(item["frag_meta"][ipb[j, 2], 2])
        kb = int(item["frag_meta"][ipb[j, 3], 2])
        w = float(wrap_p180(float(th[0, j])))
        a_in = abs(np.degrees(w))
        if a_in < 1e-9:
            n_skip += 1
            continue
        a_pred = tbl.predict(cat_name(ka, kb), a_in)
        phi = float(np.radians(np.sign(w) * (a_pred - a_in)))
        if abs(np.degrees(phi)) < deadband_deg:
            n_skip += 1
            continue
        u, v = int(ipb[j, 0]), int(ipb[j, 1])
        pos2, done = rotate_side(pos_cur, u, v, phi, bond_pairs)
        if done:
            pos_cur = pos2
            n_ok += 1
            targets.append((j, float(np.sign(w)), float(a_pred)))
        else:
            n_skip += 1
    return pos_cur, n_ok, n_skip, targets


def kabsch_rmsd(mobile, ref):
    cm = mobile.mean(0)
    cr = ref.mean(0)
    h = (mobile - cm).T @ (ref - cr)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    al = (mobile - cm) @ rot + cr
    return float(np.sqrt(((al - ref) ** 2).sum(-1).mean()))


def load_ppl(d):
    return {k: np.load(os.path.join(d, f"{k}.npy"), mmap_mode="r")
            for k in ("frag_atoms", "frag_ptr", "frag_mol_offsets",
                      "ipb_atoms", "ipb_frags", "ipb_offsets", "frag_meta")}


def mol_plane_item(ppl, row, n):
    f0 = int(ppl["frag_mol_offsets"][row])
    f1 = int(ppl["frag_mol_offsets"][row + 1])
    a0 = int(ppl["frag_ptr"][f0])
    a1 = int(ppl["frag_ptr"][f1])
    p0 = int(ppl["ipb_offsets"][row])
    p1 = int(ppl["ipb_offsets"][row + 1])
    ipb = np.concatenate(
        [np.asarray(ppl["ipb_atoms"][p0:p1], dtype=np.int64),
         np.asarray(ppl["ipb_frags"][p0:p1], dtype=np.int64)], axis=1)
    return {"n": n,
            "frag_atoms": np.asarray(ppl["frag_atoms"][a0:a1], dtype=np.int64),
            "frag_ptr": np.asarray(ppl["frag_ptr"][f0:f1 + 1], dtype=np.int64) - a0,
            "frag_meta": np.asarray(ppl["frag_meta"][f0:f1], dtype=np.int64),
            "ipb": ipb}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("fit", "sanity", "correct"), required=True)
    ap.add_argument("--npz", default="data/pcq/plane_pref.npz")
    ap.add_argument("--table", default="data/pcq/plane_pref_table.json")
    ap.add_argument("--cache", default="data/pcq_cache_v2")
    ap.add_argument("--plane-plans", default="data/pcq_cache_v2_pplanes")
    ap.add_argument("--pairs-cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--pairs-plans", default="data/pcq_cache_pairs132k_plans")
    ap.add_argument("--pairs-planes", default="data/pcq_cache_pairs132k_pplanes")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--out", default="data/pcq_cache_v2_planefix")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "fit":
        fit_table(args.npz, args.table)
        return

    tbl = TableLookup(args.table)
    t0 = time.time()

    if args.mode == "sanity":
        from demol.taunet import TauPairDataset
        ds = TauPairDataset(args.pairs_cache, args.dftpos, args.pairs_plans,
                            split_ids=(0,), carve="val", val_mod=50,
                            plane_plan_dir=args.pairs_planes)
        n_rows = len(ds) if not args.limit else min(args.limit, len(ds))
        rb_, ra_, xb_, xa_, viol = [], [], [], [], []
        n_ipb_ok = n_ipb_skip = 0
        for k in range(n_rows):
            it = ds[k]
            item = {"n": it["n"], "frag_atoms": it["frag_atoms"],
                    "frag_ptr": it["frag_ptr"], "frag_meta": it["frag_meta"],
                    "ipb": it["ipb"]}
            if it["ipb"].shape[0] == 0:
                continue
            pos_r = np.asarray(it["pos"], dtype=np.float64)
            pos_d = np.asarray(it["pos_dft"], dtype=np.float64)
            pos_f, n_ok, n_skip, targets = correct_one(
                pos_r, it["bond_pairs"], item, tbl)
            n_ipb_ok += n_ok
            n_ipb_skip += n_skip
            p = it["ipb"].shape[0]
            _, th_r, ok_r = _batch_plane_feats(
                pos_r.astype(np.float32)[None], [item], p)
            _, th_d, ok_d = _batch_plane_feats(
                pos_d.astype(np.float32)[None], [item], p)
            _, th_f, ok_f = _batch_plane_feats(
                pos_f.astype(np.float32)[None], [item], p)
            m = ok_r[0] & ok_d[0]
            if m.any():
                ar = np.abs(np.degrees(wrap_p180(th_r[0, m])))
                ad = np.abs(np.degrees(wrap_p180(th_d[0, m])))
                rb_.append(np.abs(ar - ad))
            mf = ok_f[0] & ok_d[0]
            if mf.any():
                af = np.abs(np.degrees(wrap_p180(th_f[0, mf])))
                ad2 = np.abs(np.degrees(wrap_p180(th_d[0, mf])))
                ra_.append(np.abs(af - ad2))
            xb_.append(kabsch_rmsd(pos_r, pos_d))
            xa_.append(kabsch_rmsd(pos_f, pos_d))
            # 手术自校验：被修的键实测 wrap 后应等于 sign*α_pred
            for j, sgn, a_pred in targets:
                if ok_f[0, j]:
                    got = float(np.degrees(wrap_p180(float(th_f[0, j]))))
                    viol.append(abs(got - sgn * a_pred))
            if (k + 1) % 500 == 0:
                print(f"[sanity] {k + 1}/{n_rows} ({time.time() - t0:.0f}s)",
                      flush=True)
        rb = np.concatenate(rb_) if rb_ else np.zeros(1)
        ra = np.concatenate(ra_) if ra_ else np.zeros(1)
        report = {
            "n_mol_with_ipb": len(xb_),
            "n_ipb_applied": n_ipb_ok, "n_ipb_skipped": n_ipb_skip,
            "orbit_resid_deg": {"before_mean": float(rb.mean()),
                                "before_p50": float(np.median(rb)),
                                "after_mean": float(ra.mean()),
                                "after_p50": float(np.median(ra))},
            "kabsch_rmsd_A": {"before_mean": float(np.mean(xb_)),
                              "before_p50": float(np.median(xb_)),
                              "after_mean": float(np.mean(xa_)),
                              "after_p50": float(np.median(xa_))},
            "surgery_selfcheck_deg": {"max": float(np.max(viol)) if viol else None,
                                      "p99": float(np.percentile(viol, 99)) if viol else None},
        }
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        with open("data/pcq/plane_table_sanity.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        return

    # ---- correct：pcq_cache_v2 valid -> 修正版 cache ----
    from demol.qm9 import QM9Dataset
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} 已存在，拒绝覆盖（先手动删）")
    ds = QM9Dataset(args.cache, split_ids=(1,))
    rows = [int(r) for r in ds.rows]
    if args.limit:
        rows = rows[:args.limit]
    ppl = load_ppl(args.plane_plans)
    atom_off = ds.arrays["atom_offsets"]
    bond_off = ds.arrays["bond_offsets"]
    shutil.copytree(args.cache, args.out)
    pos_all = np.asarray(ds.arrays["pos"], dtype=np.float32).copy()
    n_ok = n_skip = 0
    for i, row in enumerate(rows):
        a0, a1 = int(atom_off[row]), int(atom_off[row + 1])
        b0, b1 = int(bond_off[row]), int(bond_off[row + 1])
        pos = pos_all[a0:a1].astype(np.float64)
        bp = np.asarray(ds.arrays["bond_pairs"][b0:b1], dtype=np.int64)
        item = mol_plane_item(ppl, row, a1 - a0)
        new_pos, a_, s_, _ = correct_one(pos, bp, item, tbl)
        pos_all[a0:a1] = new_pos.astype(np.float32)
        n_ok += a_
        n_skip += s_
        if (i + 1) % 5000 == 0:
            print(f"[correct] {i + 1}/{len(rows)} applied={n_ok} skipped={n_skip}"
                  f" ({time.time() - t0:.0f}s)", flush=True)
    ds.close()
    np.save(os.path.join(args.out, "pos.npy"), pos_all)
    with open(os.path.join(args.out, "planefix_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump({"src_cache": os.path.abspath(args.cache),
                   "table": os.path.abspath(args.table),
                   "n_rows": len(rows), "n_ipb_applied": n_ok,
                   "n_ipb_skipped": n_skip}, f, ensure_ascii=False, indent=2)
    print(f"[done] corrected cache -> {args.out} applied={n_ok} "
          f"skipped={n_skip} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
