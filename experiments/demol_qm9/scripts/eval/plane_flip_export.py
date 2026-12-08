#!/usr/bin/env python
"""导出 |Δθ| 最大的 flip 案例的双构象坐标（供本地渲染核对）。

产出 JSON：每案例含 row / 面间键 (u,v) / θ_r / θ_d / |Δθ| / 两侧片段原子 /
全分子元素、键表、RDKit 与 DFT 坐标（原子对齐，直接可比）。

用法：python scripts/plane_flip_export.py --limit 3000 --top 10
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from plane_audit import (find_plane_fragments, fit_plane,
                         interplane_theta, wrap180, wrap_p180,
                         axis_symmetric, B_TYPE, B_RING, SINGLE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--limit", type=int, default=3000)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-dth", type=float, default=45.0,
                    help="只收 p180 |Δθ| 大于此值的案例")
    ap.add_argument("--out", default="data/pcq/plane_flip_cases.json")
    args = ap.parse_args()

    need = ["z", "atom_fields", "bond_pairs", "bond_fields", "pos",
            "atom_offsets", "bond_offsets"]
    arr = {k: np.load(os.path.join(args.cache, f"{k}.npy"), mmap_mode="r")
           for k in need}
    side = np.load(args.dftpos)
    pos_dft_all, n_side = side["pos_dft"], side["n_atoms"]
    atom_off, bond_off = arr["atom_offsets"], arr["bond_offsets"]
    n_rows = min(args.limit, len(atom_off) - 1)
    d_off = np.concatenate([[0], np.cumsum(n_side)]).astype(np.int64)

    cases = []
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

        frags, cores, sp2, carbonyl, adj = find_plane_fragments(z, af, bp, bf)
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
            th_r = interplane_theta(pos_r, u, v, planes_r[fa_], planes_r[fb_],
                                    frags[fa_], frags[fb_])
            th_d = interplane_theta(pos_d, u, v, planes_d[fa_], planes_d[fb_],
                                    frags[fa_], frags[fb_])
            if th_r is None or th_d is None:
                continue
            dth = abs(wrap180(th_d - th_r))
            dth_p180 = abs(wrap_p180(th_d - th_r))
            if dth_p180 < args.min_dth:
                continue
            sym = (axis_symmetric(z, adj, frags[fa_], u, v)
                   or axis_symmetric(z, adj, frags[fb_], v, u))
            cases.append(dict(
                row=int(row), u=int(u), v=int(v),
                th_r=float(th_r), th_d=float(th_d), dth=float(dth),
                dth_p180=float(dth_p180),
                sym=bool(sym),
                fragA=[int(x) for x in frags[fa_]],
                fragB=[int(x) for x in frags[fb_]],
                z=[int(x) for x in z],
                bonds=[[int(aa), int(bb)] for aa, bb in bp],
                pos_r=pos_r.round(4).tolist(),
                pos_d=pos_d.round(4).tolist()))

    cases.sort(key=lambda c: -c["dth_p180"])
    cases = cases[:args.top]
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(cases, fh)
    print(f"[export] 扫描 {n_rows} 行，导出 {len(cases)} 案例 -> {args.out}",
          flush=True)
    for c in cases:
        print(f"  row={c['row']:6d} bond=({c['u']},{c['v']}) "
              f"dth={c['dth']:6.1f} p180={c['dth_p180']:6.1f} "
              f"th_r={c['th_r']:7.1f} th_d={c['th_d']:7.1f} "
              f"sym={c['sym']} fragB={c['fragB']}", flush=True)


if __name__ == "__main__":
    main()
