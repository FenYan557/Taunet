# -*- coding: utf-8 -*-
"""渲染 plane_flip_export.py 导出的 flip 案例（本地，matplotlib）。

每案例三联图：
  1) RDKit 构象 3D 侧视（键轴放平）
  2) DFT 构象 Kabsch 对齐到 RDKit（锚侧片段 A 对齐 -> 整体旋转/平移被
     消掉，剩下的就是面间相对运动）
  3) 沿键轴俯视的 2D 叠图（Newman 式）：蓝=RDKit、红=DFT，两侧面的定向
     法向画成箭头，面间角直接可读

用法：
  python m3d/render_plane_flips.py plane_flip_cases.json out.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

REPO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "demol_qm9")
sys.path.insert(0, os.path.join(REPO, "scripts", "eval"))
from plane_audit import fit_plane, interplane_theta, wrap_p180  # noqa: E402

ELEM_COLOR = {1: "#bbbbbb", 6: "#333333", 7: "#3050f8", 8: "#ff0d0d",
              9: "#50a050", 15: "#ff8000", 16: "#e0c000", 17: "#30c030",
              35: "#a02020", 53: "#800080"}
ELEM_SIZE = {1: 20, 6: 55, 7: 60, 8: 60, 9: 55}


def kabsch(p_ref, q):
    pc, qc = p_ref.mean(0), q.mean(0)
    H = (q - qc).T @ (p_ref - pc)
    u, _, vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(u @ vt))
    R = u @ np.diag([1.0, 1.0, d]) @ vt
    return R, qc, pc


def plane_patch(pos, atoms):
    X = pos[atoms]
    c = X.mean(0)
    cov = (X - c).T @ (X - c)
    w, v = np.linalg.eigh(cov)
    v1, v2 = v[:, 2], v[:, 1]
    p1, p2 = (X - c) @ v1, (X - c) @ v2
    s1, s2 = max(abs(p1)) + 0.4, max(abs(p2)) + 0.4
    corners = np.array([c - s1 * v1 - s2 * v2, c + s1 * v1 - s2 * v2,
                        c + s1 * v1 + s2 * v2, c - s1 * v1 + s2 * v2])
    return corners, v[:, 0], c


def draw_mol_3d(ax, pos, z, bonds, fragA, fragB, title):
    setA, setB = set(fragA), set(fragB)
    for a, b in bonds:
        ax.plot(*zip(pos[a], pos[b]), color="#999999", lw=1.2, zorder=1)
    for i in range(len(z)):
        col = ELEM_COLOR.get(z[i], "#777777")
        edge = "none"
        if i in setA:
            edge = "#00aa00"
        elif i in setB:
            edge = "#ff8800"
        ax.scatter(*pos[i], s=ELEM_SIZE.get(z[i], 50), c=col,
                   edgecolors=edge, linewidths=2.0, zorder=2)
    for atoms, color in ((fragA, "#00cc00"), (fragB, "#ff8800")):
        if len(atoms) >= 3:
            corners, n, c = plane_patch(pos, atoms)
            ax.add_collection3d(Poly3DCollection([corners], alpha=0.22,
                                                 facecolor=color,
                                                 edgecolor=color))
            ax.quiver(*c, *n, length=1.6, color=color, lw=2.0)
    ctr = pos.mean(0)
    r = max(np.linalg.norm(pos - ctr, axis=1).max(), 1.0) * 1.15
    ax.set_xlim(ctr[0] - r, ctr[0] + r)
    ax.set_ylim(ctr[1] - r, ctr[1] + r)
    ax.set_zlim(ctr[2] - r, ctr[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_title(title, fontsize=9)


def draw_overlay(ax, pr, pd_al, z, bonds, u, v, fragA, fragB,
                 nr_a, nr_b, nd_a, nd_b):
    """沿键轴俯视：蓝 RDKit / 红 DFT(对齐后)；法向箭头直接读出面间角。"""
    e = pr[v] - pr[u]
    e = e / np.linalg.norm(e)
    tmp = np.array([1.0, 0, 0]) if abs(e[0]) < 0.9 else np.array([0, 1.0, 0])
    b1 = np.cross(e, tmp)
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(e, b1)
    mid = (pr[u] + pr[v]) / 2

    def proj(pos):
        q = pos - mid
        return q @ b1, q @ b2

    for pos, col, mk in ((pr, "tab:blue", "o"), (pd_al, "tab:red", "x")):
        xr, yr = proj(pos)
        for a, b in bonds:
            ax.plot([xr[a], xr[b]], [yr[a], yr[b]], color=col, lw=0.8,
                    alpha=0.5, zorder=1)
        ax.scatter(xr, yr, c=col, marker=mk, s=28, zorder=2)
    for atoms, col in ((fragA, "green"), (fragB, "darkorange")):
        x, y = proj(pr[list(atoms)])
        ax.scatter(x, y, facecolors="none", edgecolors=col, s=90, lw=1.5,
                   zorder=3)
    arrows = ((nr_a, "tab:blue", "-", "A"), (nr_b, "tab:blue", "-", "B"),
              (nd_a, "tab:red", "--", "A'"), (nd_b, "tab:red", "--", "B'"))
    for n, col, ls, tag in arrows:
        nn = n - (n @ e) * e
        L = np.linalg.norm(nn)
        if L < 1e-6:
            continue
        nn = nn / L * 2.2
        ax.arrow(0, 0, nn @ b1, nn @ b2, head_width=0.15, color=col,
                 linestyle=ls, lw=2.0, zorder=4)
        ax.text(nn @ b1 * 1.15, nn @ b2 * 1.15, tag, color=col, fontsize=10,
                ha="center", va="center")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("down-axis overlay (blue=RDKit, red=DFT)", fontsize=9)


def main():
    js_path, out = sys.argv[1], sys.argv[2]
    with open(js_path, encoding="utf-8") as fh:
        cases = json.load(fh)
    n = len(cases)
    fig = plt.figure(figsize=(13, 3.4 * n))
    for ci, c in enumerate(cases):
        z = np.array(c["z"])
        bonds = c["bonds"]
        pr = np.array(c["pos_r"], dtype=np.float64)
        pd_ = np.array(c["pos_d"], dtype=np.float64)
        fragA, fragB = list(c["fragA"]), list(c["fragB"])
        u, v = c["u"], c["v"]

        R, qc, pc = kabsch(pr[fragA], pd_[fragA])
        pd_al = (pd_ - qc) @ R + pc

        nr_a = fit_plane(pr, fragA)[0]
        nr_b = fit_plane(pr, fragB)[0]
        nd_a = fit_plane(pd_al, fragA)[0]
        nd_b = fit_plane(pd_al, fragB)[0]
        # 定向与服务器同规则（三元组定签名，两域一致）
        th_r = interplane_theta(pr, u, v, nr_a, nr_b, fragA, fragB)
        th_d = interplane_theta(pd_al, u, v, nd_a, nd_b, fragA, fragB)
        dth = abs((th_d - th_r + 180) % 360 - 180)
        dth_p180 = abs(wrap_p180(th_d - th_r))

        tit = (f"row {c['row']} bond({u},{v}) sym={c['sym']}  "
               f"thr={th_r:.1f} thd={th_d:.1f} dth={dth:.1f} p180={dth_p180:.1f}")

        ax1 = fig.add_subplot(n, 3, ci * 3 + 1, projection="3d")
        draw_mol_3d(ax1, pr, z, bonds, fragA, fragB,
                    "RDKit  " + tit)
        ax2 = fig.add_subplot(n, 3, ci * 3 + 2, projection="3d")
        draw_mol_3d(ax2, pd_al, z, bonds, fragA, fragB,
                    "DFT (aligned on fragA)")
        ax3 = fig.add_subplot(n, 3, ci * 3 + 3)
        draw_overlay(ax3, pr, pd_al, z, bonds, u, v, fragA, fragB,
                     nr_a, nr_b, nd_a, nd_b)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"saved {out} ({n} cases)")


if __name__ == "__main__":
    main()
