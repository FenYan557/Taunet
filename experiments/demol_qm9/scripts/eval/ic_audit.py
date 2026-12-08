#!/usr/bin/env python
"""内坐标目标分层残差审计（RDKit cache 构象 vs DFT 配对构象，12-08 拍板）。

三层修正目标的信号量一次性量清（分层 = 学长方案：sp 修键长 / sp3 修键角 /
sp2/芳香修面间角）：

  键长 |Δr|（Å）   按 键型 x 端点杂化对 x 是否环上 分组；
  键角 |Δ∠|（°）    按 中心杂化 x 邻居组成(HH/HX/XX) x 是否环角 分组——
                    键角 ∈[0,180°]，无周期/手性/锚点病理，天然良态；
  面间角（°）       拓扑划面（plane_audit 口径 + 两域质量门 + 弱面门），
                    报 p180 与镜像盲残差，**并落盘每个面的成员原子**：
                    npz（全量 ragged）+ json（抽样人读版，逐面列出
                    原子序号/元素/是否核心/杂化/芳香，以及保留/剔除原因）。

用法（repo 根目录）：
  python scripts/eval/ic_audit.py --limit 2000          # smoke
  python scripts/eval/ic_audit.py                       # 全量 132k
输出：data/pcq/ic_audit.{json,npz} + data/pcq/ic_audit_planes_sample.json
"""
import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE),
           os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from plane_audit import (  # 面定义唯一权威
    B_RING, B_TYPE, F_AROMATIC, F_HYBRID, HYBRID_SP, HYBRID_SP2, HYBRID_SP3,
    SINGLE, DOUBLE, TRIPLE, AROMATIC,
    find_plane_fragments, fit_plane, interplane_theta, wrap180, wrap_p180,
)

INPLANE_MIN, OFFPLANE_MAX = 0.15, 0.25
HYBRID_NAME = {HYBRID_SP: "sp", HYBRID_SP2: "sp2", HYBRID_SP3: "sp3"}
BOND_NAME = {SINGLE: "s", DOUBLE: "d", TRIPLE: "t", AROMATIC: "ar"}
ELEM = {1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S",
        17: "Cl", 35: "Br", 53: "I"}


def hybrid_of(af_row, aromatic):
    if aromatic:
        return "arom"
    return HYBRID_NAME.get(int(af_row[F_HYBRID]), "oth")


class GroupStats:
    def __init__(self):
        self.d = {}

    def add(self, key, val):
        self.d.setdefault(key, []).append(val)

    def summary(self, unit_scale=1.0):
        out = {}
        for k, v in sorted(self.d.items()):
            a = np.asarray(v) * unit_scale
            out[k] = {"n": len(a), "mean": float(a.mean()),
                      "p50": float(np.median(a)),
                      "p90": float(np.percentile(a, 90))}
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sample-planes", type=int, default=300,
                    help="人读版平面 dump 的分子数上限")
    ap.add_argument("--out", default="data/pcq/ic_audit.npz")
    args = ap.parse_args()

    need = ["z", "atom_fields", "bond_pairs", "bond_fields", "pos",
            "atom_offsets", "bond_offsets"]
    arr = {k: np.load(os.path.join(args.cache, f"{k}.npy"), mmap_mode="r")
           for k in need}
    side = np.load(args.dftpos)
    pos_dft_all = side["pos_dft"]
    n_atoms_side = side["n_atoms"]
    atom_off, bond_off = arr["atom_offsets"], arr["bond_offsets"]
    n_rows = len(atom_off) - 1
    assert len(n_atoms_side) == n_rows
    if args.limit:
        n_rows = min(n_rows, args.limit)
    d_off = np.concatenate([[0], np.cumsum(n_atoms_side)]).astype(np.int64)

    g_len, g_ang = GroupStats(), GroupStats()
    # 面间角残差（p180 / 镜像盲），按面型分组
    th_p180, th_mirror = GroupStats(), GroupStats()
    # 平面落盘（全量 ragged）
    pl_atoms, pl_ptr, pl_mol_off = [], [0], [0]
    pl_core, pl_keep, pl_kind = [], [], []
    sample = []                     # 人读版
    n_frag = n_frag_kept = n_ipb = 0

    for row in range(n_rows):
        a0, a1 = int(atom_off[row]), int(atom_off[row + 1])
        b0, b1 = int(bond_off[row]), int(bond_off[row + 1])
        z = np.asarray(arr["z"][a0:a1])
        af = np.asarray(arr["atom_fields"][a0:a1])
        bp = np.asarray(arr["bond_pairs"][b0:b1])
        bf = np.asarray(arr["bond_fields"][b0:b1])
        pr = np.asarray(arr["pos"][a0:a1], dtype=np.float64)
        pd = np.asarray(pos_dft_all[d_off[row]:d_off[row + 1]],
                        dtype=np.float64)
        arom = af[:, F_AROMATIC] == 2

        # ---- 键长 ---------------------------------------------------------
        for k, (a, b) in enumerate(bp):
            a, b = int(a), int(b)
            dr = abs(float(np.linalg.norm(pd[a] - pd[b])
                         - np.linalg.norm(pr[a] - pr[b])))
            ha = hybrid_of(af[a], arom[a])
            hb = hybrid_of(af[b], arom[b])
            pair = "-".join(sorted((ha, hb)))
            ring = "ring" if int(bf[k, B_RING]) == 2 else "open"
            g_len.add(f"{BOND_NAME.get(int(bf[k, B_TYPE]), '?')}|{pair}|{ring}",
                      dr)

        # ---- 键角（中心 j，无向邻居对 i<k） --------------------------------
        adj = [[] for _ in range(len(z))]
        for k, (a, b) in enumerate(bp):
            adj[int(a)].append((int(b), k))
            adj[int(b)].append((int(a), k))
        for j in range(len(z)):
            nb = adj[j]
            if len(nb) < 2:
                continue
            hj = hybrid_of(af[j], arom[j])
            for x in range(len(nb)):
                for y in range(x + 1, len(nb)):
                    i, ki = nb[x]
                    kk, kj = nb[y]
                    ui, uk = pr[i] - pr[j], pr[kk] - pr[j]
                    vi, vk = pd[i] - pd[j], pd[kk] - pd[j]
                    def ang(u1, u2):
                        c = float(u1 @ u2) / max(
                            float(np.linalg.norm(u1) * np.linalg.norm(u2)),
                            1e-12)
                        return np.degrees(np.arccos(np.clip(c, -1, 1)))
                    da = abs(ang(ui, uk) - ang(vi, vk))
                    comp = ("HH" if z[i] == 1 and z[kk] == 1 else
                            "HX" if z[i] == 1 or z[kk] == 1 else "XX")
                    ring = ("ring" if int(bf[ki, B_RING]) == 2
                            and int(bf[kj, B_RING]) == 2 else "open")
                    g_ang.add(f"{hj}|{comp}|{ring}", da)

        # ---- 面 + 面间角 ---------------------------------------------------
        frags, cores, _sp2, carbonyl, _adj2 = find_plane_fragments(
            z, af, bp, bf)
        fid_of_atom = {}
        planes_r, planes_d, keep = [], [], []
        for fid, atoms in enumerate(frags):
            for a in cores[fid]:
                fid_of_atom[a] = fid
            n_r, rms_r, ip_r = fit_plane(pr, atoms)
            n_d, rms_d, ip_d = fit_plane(pd, atoms)
            ok = (len(atoms) >= 4 and min(ip_r, ip_d) >= INPLANE_MIN
                  and max(rms_r, rms_d) <= OFFPLANE_MAX)
            keep.append(ok)
            planes_r.append(n_r)
            planes_d.append(n_d)
            # 落盘：成员（核心在前）、keep、kind
            core_set = set(cores[fid])
            ordered = sorted(cores[fid]) + sorted(set(atoms) - core_set)
            pl_atoms.extend(ordered)
            pl_ptr.append(pl_ptr[-1] + len(ordered))
            pl_core.append(len(cores[fid]))       # 前 pl_core 个是核心
            pl_keep.append(bool(ok))
            kind = ("arom" if all(bool(arom[c]) for c in cores[fid])
                    else "carbonyl" if any(carbonyl[c] for c in cores[fid])
                    else "sp2")
            pl_kind.append(kind)
            n_frag += 1
            n_frag_kept += int(ok)
            if len(sample) < args.sample_planes:
                sample.append({
                    "row": row, "fid": fid, "keep": bool(ok), "kind": kind,
                    "rms_off": [round(rms_r, 3), round(rms_d, 3)],
                    "atoms": [
                        {"i": int(a2), "el": ELEM.get(int(z[a2]), "?"),
                         "core": a2 in core_set,
                         "hyb": hybrid_of(af[a2], arom[a2])}
                        for a2 in ordered],
                })
        pl_mol_off.append(pl_mol_off[-1] + len(frags))

        for k, (a, b) in enumerate(bp):
            a, b = int(a), int(b)
            if int(bf[k, B_TYPE]) != SINGLE or int(bf[k, B_RING]) == 2:
                continue
            fa, fb = fid_of_atom.get(a), fid_of_atom.get(b)
            if fa is None or fb is None or fa == fb:
                continue
            if not (keep[fa] and keep[fb]):
                continue
            if min(frags[fa]) < min(frags[fb]):
                fa_, fb_, u, v = fa, fb, a, b
            else:
                fa_, fb_, u, v = fb, fa, b, a
            th_r = interplane_theta(pr, u, v, planes_r[fa_], planes_r[fb_],
                                    frags[fa_], frags[fb_])
            th_d = interplane_theta(pd, u, v, planes_d[fa_], planes_d[fb_],
                                    frags[fa_], frags[fb_])
            if th_r is None or th_d is None:
                continue
            d360 = wrap180(th_d - th_r)
            ka, kb = pl_kind[pl_mol_off[-2] + fa], pl_kind[pl_mol_off[-2] + fb]
            kk = f"{ka}-{kb}" if ka <= kb else f"{kb}-{ka}"
            th_p180.add(kk, abs(wrap_p180(d360)))
            th_mirror.add(kk, abs(abs(d360) if abs(d360) <= 90
                                  else 180 - abs(d360)))
            n_ipb += 1
        if (row + 1) % 20000 == 0:
            print(f"[ic-audit] {row + 1}/{n_rows}", flush=True)

    summary = {
        "rows": int(n_rows),
        "bond_len_abs_dA": g_len.summary(),
        "bond_angle_abs_ddeg": g_ang.summary(),
        "interplane_p180_deg": th_p180.summary(),
        "interplane_mirror_deg": th_mirror.summary(),
        "planes": {"total": n_frag, "kept": n_frag_kept,
                   "ipb": n_ipb},
    }
    out_json = args.out.replace(".npz", ".json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    np.savez_compressed(
        args.out,
        plane_atoms=np.asarray(pl_atoms, dtype=np.int16),
        plane_ptr=np.asarray(pl_ptr, dtype=np.int64),
        plane_mol_offsets=np.asarray(pl_mol_off, dtype=np.int64),
        plane_core_len=np.asarray(pl_core, dtype=np.int16),
        plane_keep=np.asarray(pl_keep, dtype=bool),
        plane_kind=np.asarray(pl_kind),
    )
    sample_path = args.out.replace(".npz", "_planes_sample.json")
    with open(sample_path, "w", encoding="utf-8") as fh:
        json.dump(sample, fh, ensure_ascii=False, indent=1)
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    print(f"[done] {args.out} / {out_json} / {sample_path}", flush=True)


if __name__ == "__main__":
    main()
