#!/usr/bin/env python
"""手性审计：pairs132k 的 RDKit/DFT 配对里有没有手性层面的问题。

三把尺子：
  1. 点手性：sp3 四配位中心（含 3 重原子+H）的符号体积两域是否翻号。
     翻号 = 构型反转（SMILES 没标立体化学时 ETKDG 随机选构型所致），
     这种配对的构象修正目标永远不可达 = 标签噪声。
  2. 轴手性：面间键的**有向** θ 两域符号相反且 |θ| 都 >20°（穿过共面
     过渡态的手性翻转；配对数据是 basin 配对的，应稀少）。
  3. 全局镜像检验：重原子 proper Kabsch（限 det=+1）vs improper（允许
     反射）。improper 明显更好 = 两构象镜像相关（柔性分子的宽松证据）。

用法：python scripts/chirality_audit.py [--limit N]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from plane_audit import (find_plane_fragments, fit_plane,
                         interplane_theta, B_TYPE, B_RING, SINGLE,
                         F_HYBRID, HYBRID_SP3)


def kabsch_rmsd(p, q, proper=True):
    pc, qc = p.mean(0), q.mean(0)
    H = (q - qc).T @ (p - pc)
    u, _, vt = np.linalg.svd(H)
    if proper:
        d = np.sign(np.linalg.det(u @ vt))
        R = u @ np.diag([1.0, 1.0, d]) @ vt
    else:
        R = u @ vt
    return float(np.sqrt(np.mean(np.sum(((q - qc) @ R + pc - p) ** 2, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    need = ["z", "atom_fields", "bond_pairs", "bond_fields", "pos",
            "atom_offsets", "bond_offsets"]
    arr = {k: np.load(os.path.join(args.cache, f"{k}.npy"), mmap_mode="r")
           for k in need}
    side = np.load(args.dftpos)
    pos_dft_all, n_side = side["pos_dft"], side["n_atoms"]
    atom_off, bond_off = arr["atom_offsets"], arr["bond_offsets"]
    n_rows = min(args.limit or len(atom_off) - 1, len(atom_off) - 1)
    d_off = np.concatenate([[0], np.cumsum(n_side)]).astype(np.int64)

    n_centers = n_flip = 0
    flip_rows = []
    n_axial = n_axial_flip = 0
    n_mirrorish = 0
    proper_all, improper_all = [], []

    for row in range(n_rows):
        a0, a1 = int(atom_off[row]), int(atom_off[row + 1])
        b0, b1 = int(bond_off[row]), int(bond_off[row + 1])
        z = np.asarray(arr["z"][a0:a1])
        af = np.asarray(arr["atom_fields"][a0:a1])
        bp = np.asarray(arr["bond_pairs"][b0:b1])
        bf = np.asarray(arr["bond_fields"][b0:b1])
        pos_r = np.asarray(arr["pos"][a0:a1], dtype=np.float64)
        pos_d = np.asarray(pos_dft_all[d_off[row]:d_off[row + 1]],
                           dtype=np.float64)

        # ---- 1. 点手性：sp3 四配位中心的符号体积
        adj = [[] for _ in range(len(z))]
        for a, b in bp:
            adj[int(a)].append(int(b))
            adj[int(b)].append(int(a))
        row_flip = False
        for c in range(len(z)):
            if af[c, F_HYBRID] != HYBRID_SP3 or z[c] not in (6, 7, 15, 16):
                continue
            nb = sorted(adj[c])
            if len(nb) != 4:
                continue
            # 符号体积：以第 4 个邻居为原点，其余三个的有向体积
            # 近简并（对称中心）跳过：体积太小符号无意义
            def svol(pos):
                o = pos[nb[3]]
                return np.linalg.det(np.stack([pos[nb[0]] - o,
                                               pos[nb[1]] - o,
                                               pos[nb[2]] - o]))
            v_r, v_d = svol(pos_r), svol(pos_d)
            if min(abs(v_r), abs(v_d)) < 0.3:      # Å^3，近平面/对称
                continue
            n_centers += 1
            if np.sign(v_r) != np.sign(v_d):
                n_flip += 1
                row_flip = True
        if row_flip:
            flip_rows.append(row)

        # ---- 2. 轴手性：有向 θ 符号翻转（两域都离共面足够远）
        frags, cores, sp2, carbonyl, _ = find_plane_fragments(z, af, bp, bf)
        fid_of_atom = {}
        planes_r, planes_d, keep = [], [], []
        for fid, atoms in enumerate(frags):
            for a in cores[fid]:
                fid_of_atom[a] = fid
            n_r, rms_r, ip_r = fit_plane(pos_r, atoms)
            n_d, rms_d, ip_d = fit_plane(pos_d, atoms)
            keep.append(min(ip_r, ip_d) >= 0.15
                        and max(rms_r, rms_d) <= 0.25 and len(atoms) != 3)
            planes_r.append(n_r)
            planes_d.append(n_d)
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
                (fa_, fb_, u, v) = (fa, fb, a, b)
            else:
                (fa_, fb_, u, v) = (fb, fa, b, a)
            th_r = interplane_theta(pos_r, u, v, planes_r[fa_],
                                    planes_r[fb_], frags[fa_], frags[fb_])
            th_d = interplane_theta(pos_d, u, v, planes_d[fa_],
                                    planes_d[fb_], frags[fa_], frags[fb_])
            if th_r is None or th_d is None:
                continue
            if min(abs(th_r), abs(th_d)) > 20.0:
                n_axial += 1
                if np.sign(th_r) != np.sign(th_d):
                    n_axial_flip += 1

        # ---- 3. 全局镜像检验
        heavy = z > 1
        rp = kabsch_rmsd(pos_r[heavy], pos_d[heavy], proper=True)
        ri = kabsch_rmsd(pos_r[heavy], pos_d[heavy], proper=False)
        proper_all.append(rp)
        improper_all.append(ri)
        if rp - ri > 0.2:
            n_mirrorish += 1

        if (row + 1) % 20000 == 0:
            print(f"[chirality] {row + 1}/{n_rows}", flush=True)

    proper_all = np.asarray(proper_all)
    improper_all = np.asarray(improper_all)
    summary = {
        "rows": int(n_rows),
        "stereo_centers_checked": int(n_centers),
        "center_config_flips": int(n_flip),
        "flip_rows_head": flip_rows[:20],
        "axial_bonds_checked(|th|>20 both)": int(n_axial),
        "axial_sign_flips": int(n_axial_flip),
        "proper_rmsd_mean": float(proper_all.mean()),
        "improper_rmsd_mean": float(improper_all.mean()),
        "mirrorish_rows(improper 好 >0.2A)": int(n_mirrorish),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
