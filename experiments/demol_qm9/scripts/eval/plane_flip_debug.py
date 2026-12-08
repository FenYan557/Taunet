#!/usr/bin/env python
"""plane_audit 的 flip 判真伪调试器。

对 |Δθ|>170° 的面间键，检验"翻转"是真实几何还是法向签名伪影：
全分子重原子 Kabsch 对齐后，若片段真绕轴翻了 180°，其离轴原子位移
应约 2x 离轴距离（2-4 Å 量级）；伪影则应只有 0.1-0.3 Å。

用法：python scripts/plane_flip_debug.py --limit 500 --top 15
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from plane_audit import (find_plane_fragments, fit_plane,
                         interplane_theta, wrap180,
                         B_TYPE, B_RING, SINGLE)


def kabsch_transform(p, q):
    """由对应点集 p/q 求刚体变换，返回 (R, qc, pc)：q' = (q-qc)@R+pc。"""
    pc, qc = p.mean(0), q.mean(0)
    H = (q - qc).T @ (p - pc)
    u, _, vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(u @ vt))
    R = u @ np.diag([1.0, 1.0, d]) @ vt
    return R, qc, pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--top", type=int, default=15)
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

        # Kabsch 用重原子求变换，但位移对**全部原子**测量
        #（12-07 教训：酚/甲酰的 180° 翻转只动 H，只测重原子会误判"没动"）
        heavy = z > 1
        R, qc, pc = kabsch_transform(pos_r[heavy], pos_d[heavy])
        pos_d_al = (pos_d - qc) @ R + pc
        disp = np.linalg.norm(pos_d_al - pos_r, axis=1)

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
            if dth > 170.0:
                fb_atoms = frags[fb_]
                cases.append(dict(
                    row=row, bond=(int(u), int(v)), dth=dth,
                    th_r=th_r, th_d=th_d, fb_atoms=fb_atoms,
                    fb_disp=float(np.mean(disp[fb_atoms])),
                    fb_disp_max=float(np.max(disp[fb_atoms])),
                    mol_disp=float(np.mean(disp[heavy])),
                    elems=[int(z[x]) for x in fb_atoms]))

    cases.sort(key=lambda c: -c["dth"])
    print(f"[flip-debug] rows={n_rows}  |dth|>170 案例数={len(cases)}",
          flush=True)
    for c in cases[:args.top]:
        print(f"row={c['row']:6d} bond={c['bond']} dth={c['dth']:6.1f} "
              f"th_r={c['th_r']:7.1f} th_d={c['th_d']:7.1f} "
              f"fragB={c['fb_atoms']} Z={c['elems']} "
              f"fragB位移 mean={c['fb_disp']:.2f} max={c['fb_disp_max']:.2f}A "
              f"(全分子重原子均 {c['mol_disp']:.2f}A)", flush=True)
    if cases:
        fb = np.array([c["fb_disp"] for c in cases])
        mo = np.array([c["mol_disp"] for c in cases])
        print(f"[flip-debug] flip 案例 fragB 位移 mean={fb.mean():.2f} "
              f"median={np.median(fb):.2f}A；全分子 mean={mo.mean():.2f}A",
              flush=True)


if __name__ == "__main__":
    main()
