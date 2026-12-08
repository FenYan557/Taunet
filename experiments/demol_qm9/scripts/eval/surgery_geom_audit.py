#!/usr/bin/env python
"""Post-surgery 几何审计：手术构象离 DFT 还差多少（RMSD / 全键二面角残差）。

回答：r2d 的残余税（22.7 meV）是"手术没修干净"还是"模型对非扭转自由度敏感"。
对照同一批分子的 rdkit-dft 差异。

用法：python scripts/surgery_geom_audit.py --limit 3000
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from analyze_geom_diff import map_atoms, geom_stats, kabsch_rmsd
from demol.qm9 import load_cache_arrays


def row_geom(arrays, row):
    a0, a1 = arrays["atom_offsets"][row], arrays["atom_offsets"][row + 1]
    b0, b1 = arrays["bond_offsets"][row], arrays["bond_offsets"][row + 1]
    return (np.asarray(arrays["z"][a0:a1]),
            np.asarray(arrays["pos"][a0:a1], dtype=np.float64),
            np.asarray(arrays["bond_pairs"][b0:b1]))


def compare(name_a, arr_a, name_b, arr_b, n):
    rmsd, bl, ang, dih = [], [], [], []
    fails = 0
    for row in range(n):
        za, pa, ba = row_geom(arr_a, row)
        zb, pb, bb = row_geom(arr_b, row)
        h_a, perm_b = map_atoms(za, ba, zb, bb)
        if h_a is None:
            fails += 1
            continue
        pos_a = pa[h_a]
        pos_b = pb[perm_b]
        amap = {g: i for i, g in enumerate(h_a)}
        hb = np.asarray([(amap[int(x)], amap[int(y)]) for x, y in ba
                         if int(x) in amap and int(y) in amap])
        rmsd.append(kabsch_rmsd(pos_a, pos_b))
        _bl, _ang, _dih = geom_stats(pos_a, pos_b, hb)
        bl.append(_bl)
        ang.append(_ang)
        dih.append(_dih)
        if (row + 1) % 1000 == 0:
            print(f"[audit] {name_a} vs {name_b}: {row + 1}/{n}", flush=True)
    print(f"=== {name_a} vs {name_b} (n={len(rmsd)}, iso_fails={fails}) ===")
    print(f"Kabsch RMSD   mean={np.mean(rmsd):.3f} A  median={np.median(rmsd):.3f}")
    print(f"bond len MAE  mean={np.mean(bl) * 1000:.1f} mA")
    print(f"angle MAE     mean={np.mean(ang):.2f} deg")
    print(f"dihedral MAE  mean={np.mean(dih):.2f} deg  median={np.median(dih):.2f}",
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=3000)
    ap.add_argument("--r2d", default="data/pcq_cache_holdout_surgery_r2d")
    ap.add_argument("--rdkit", default="data/pcq_cache_holdout_rdkit")
    ap.add_argument("--dft", default="data/pcq_cache_holdout_dft")
    args = ap.parse_args()

    arr_r2d = load_cache_arrays(args.r2d)
    arr_r = load_cache_arrays(args.rdkit)
    arr_d = load_cache_arrays(args.dft)
    n = min(args.limit, len(arr_d["atom_offsets"]) - 1)
    compare("rdkit", arr_r, "dft", arr_d, n)
    compare("r2d", arr_r2d, "dft", arr_d, n)
    compare("r2d", arr_r2d, "rdkit", arr_r, n)


if __name__ == "__main__":
    main()
