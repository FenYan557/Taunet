"""渲染 τ 网可视化案例（2026-12-04）：RDKit vs DFT vs τ手术 vs 内坐标重建。

输入 = 服务器 export_tau_viz.py 导出的 tau_viz_case*.npz（demol_qm9/ 下）。
输出 = demol_qm9/tau_viz_{clean,chaos}.png（2x2 / 1x2 3D 球棍图）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CPK = {1: "#FFFFFF", 6: "#666666", 7: "#3050F8", 8: "#FF0D0D",
       9: "#90E050", 15: "#FF8000", 16: "#FFFF30", 17: "#1FF01F",
       35: "#A62929", 53: "#940094"}
SIZE = {1: 55, 6: 130, 7: 130, 8: 130, 9: 120, 15: 160, 16: 160, 17: 160}


def draw(ax, pos, z, bonds, quads=None, moved=None, ghost=None, title="",
         ghost_label=""):
    """ghost: 叠加显示的参考构象（浅灰半透明）。"""
    if ghost is not None:
        for i, j in bonds:
            ax.plot([ghost[i, 0], ghost[j, 0]], [ghost[i, 1], ghost[j, 1]],
                    [ghost[i, 2], ghost[j, 2]], color="#BBBBBB", lw=1.0,
                    alpha=0.5, zorder=1)
        ax.scatter(ghost[:, 0], ghost[:, 1], ghost[:, 2], s=50,
                   c="#CCCCCC", alpha=0.45, zorder=2, label=ghost_label)
    rot_bonds = set()
    if quads is not None:
        for a, f, r, d in quads:
            rot_bonds.add((min(f, r), max(f, r)))
    for i, j in bonds:
        hot = (min(i, j), max(i, j)) in rot_bonds
        ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
                [pos[i, 2], pos[j, 2]],
                color="#FF8C00" if hot else "#333333",
                lw=4.0 if hot else 1.6, zorder=3)
    colors = [CPK.get(int(x), "#FF00FF") for x in z]
    sizes = [SIZE.get(int(x), 110) for x in z]
    if moved is not None:
        colors = ["#FF2D55" if moved[k] else c for k, c in enumerate(colors)]
    ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=sizes, c=colors,
               edgecolors="#222222", linewidths=0.5, zorder=4)
    ax.set_title(title, fontsize=11)
    stack = np.vstack([pos] + ([ghost] if ghost is not None else []))
    ranges = np.ptp(stack, axis=0)
    mid = stack.mean(axis=0)
    r = max(ranges.max() / 2, 1.0) * 1.15
    ax.set_xlim(mid[0] - r, mid[0] + r)
    ax.set_ylim(mid[1] - r, mid[1] + r)
    ax.set_zlim(mid[2] - r, mid[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()


def kabsch(mobile, ref):
    cm, cr = mobile.mean(0), ref.mean(0)
    h = (mobile - cm).T @ (ref - cr)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    return (mobile - cm) @ (u @ np.diag([1.0, 1.0, d]) @ vt) + cr


def nerf_rebuild(pos, bonds):
    """只用 (r, θ, τ) 从键图重建 xyz（NeRF）：证明内坐标表示无损。

    引用原子必须动态选"已放置的键连邻居"（p-g-gg 链）：按 BFS 深度取
    parent 链会在支化点翻车——甲基的三个 H 共享同一 parent，深度 1 处
    没有第三个引用原子，全被放到同一位置（初版实测 16/17/18 三 H 重叠）。
    """
    n = len(pos)
    adj = [[] for _ in range(n)]
    for i, j in bonds:
        adj[i].append(j)
        adj[j].append(i)
    out = np.zeros((n, 3))

    def place(c, p, g, gg):
        """c 放在 p 之后：r=|p-c|, θ=∠(g,p,c), τ=dihedral(gg,g,p,c)。"""
        r = float(np.linalg.norm(pos[c] - pos[p]))
        if g < 0:
            out[c] = out[p] + np.array([r, 0.0, 0.0])
            return
        gp = pos[g] - pos[p]
        th = float(np.arccos(np.clip(
            np.dot(pos[c] - pos[p], gp) / (r * np.linalg.norm(gp)), -1, 1)))
        e1 = out[p] - out[g]
        e1 /= np.linalg.norm(e1)
        if gg < 0:
            w = np.array([0.0, 0.0, 1.0])
            if abs(float(np.dot(w, e1))) > 0.9:
                w = np.array([0.0, 1.0, 0.0])
            m = w - np.dot(w, e1) * e1
            m /= np.linalg.norm(m)
            out[c] = out[p] + r * (-np.cos(th) * e1 + np.sin(th) * m)
            return
        # 原构象的 τ（gg,g,p,c），与 batch_torsion_cossin 同一定义
        a, b, cc, dd = pos[gg], pos[g], pos[p], pos[c]
        b0, b1, b2 = a - b, cc - b, dd - cc
        b1n = b1 / np.linalg.norm(b1)
        vv = b0 - np.dot(b0, b1n) * b1n
        ww = b2 - np.dot(b2, b1n) * b1n
        tau = float(np.arctan2(np.dot(np.cross(b1n, vv), ww), np.dot(vv, ww)))
        # 已建链里 g-p 键的法向与面内方向
        nrm = np.cross(out[g] - out[gg], e1)
        nrm /= np.linalg.norm(nrm)
        m = np.cross(nrm, e1)
        m /= np.linalg.norm(m)
        # 绕轴 e1 的旋转必须保轴向分量：dir = −cosθ·e1 + sinθ·R(e1,τ)·m，
        # 不能写成 cosτ·dir0 + sinτ·(e1×dir0)（那会把 e1 分量也转掉）
        dirc = (-np.cos(th) * e1
                + np.sin(th) * (np.cos(tau) * m
                                + np.sin(tau) * np.cross(e1, m)))
        out[c] = out[p] + r * dirc

    # 根 = 直径端点（双 BFS 找最远对），保证前几个原子成链
    def farthest(src):
        dist = {src: 0}
        q = [src]
        for u in q:
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return max(dist, key=dist.get)

    root = farthest(farthest(0))
    placed = {root}
    order = [root]
    remaining = set(range(n)) - {root}
    # 第 2 个原子：根的唯一/任意邻居，沿 x 轴
    c1 = adj[root][0]
    place(c1, root, -1, -1)
    placed.add(c1)
    order.append(c1)
    remaining.discard(c1)
    # 第 3 个原子：有 p-g 链即可，平面放置（τ 自由——轴上原子距离不变）
    for c in list(remaining):
        done = False
        for p in adj[c]:
            if p not in placed:
                continue
            for g in adj[p]:
                if g in placed and g != c:
                    place(c, p, g, -1)
                    placed.add(c)
                    order.append(c)
                    remaining.discard(c)
                    done = True
                    break
            if done:
                break
        if done:
            break
    # 主循环：必须凑齐已放置的 p-g-gg 链，否则推迟（支化点等链长出来）
    progress = True
    while remaining and progress:
        progress = False
        for c in list(remaining):
            done = False
            for p in adj[c]:
                if p not in placed or done:
                    continue
                for g in adj[p]:
                    if g not in placed or g == c or done:
                        continue
                    for gg in adj[g]:
                        if gg in placed and gg != p:
                            place(c, p, g, gg)
                            placed.add(c)
                            order.append(c)
                            remaining.discard(c)
                            done = True
                            progress = True
                            break
            # 一个原子一轮放一个引用链即可
    if remaining:
        raise RuntimeError(f"NeRF 未覆盖原子: {sorted(remaining)}")
    return out, order


def main():
    d = np.load(r"demol_qm9\tau_viz_case.npz")
    pos_r, pos_d, pos_f = d["pos_rdkit"], d["pos_dft"], d["pos_fix"]
    z, bonds, quads = d["z"], d["bonds"], d["quads"]
    moved = d["quad_sub"].any(0)
    dtau = d["dtau_deg"]

    rebuilt, _ = nerf_rebuild(pos_r, bonds)
    rebuilt_al = kabsch(rebuilt, pos_r)
    rmsd_nerf = float(np.sqrt(((rebuilt_al - pos_r) ** 2).sum(-1).mean()))
    print(f"nerf rebuild rmsd = {rmsd_nerf * 1000:.2f} mA")

    fig = plt.figure(figsize=(15, 13), facecolor="white")
    kw = dict(z=z, bonds=bonds, quads=quads)
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    draw(ax, pos_r, moved=moved, title="(a) RDKit 现场构象（xyz 直读）", **kw)
    ax = fig.add_subplot(2, 2, 2, projection="3d")
    draw(ax, pos_d, ghost=pos_r, ghost_label="RDKit",
         title=f"(b) DFT 弛豫构象（灰=RDKit）RMSD {float(d['rmsd_raw']):.2f} Å",
         **kw)
    ax = fig.add_subplot(2, 2, 3, projection="3d")
    draw(ax, pos_f, ghost=pos_d, ghost_label="DFT",
         title=f"(c) RDKit+真值Δτ 手术（灰=DFT）残余 {float(d['rmsd_fix']):.2f} Å",
         **kw)
    ax = fig.add_subplot(2, 2, 4, projection="3d")
    draw(ax, rebuilt_al, ghost=pos_r, ghost_label="xyz",
         title=f"(d) 只用 r/θ/τ 重建（灰=xyz）残差 {rmsd_nerf * 1000:.1f} mÅ",
         **kw)
    dt_txt = "  ".join(f"Δτ{i + 1}={v:.0f}°" for i, v in enumerate(dtau))
    fig.suptitle(
        f"pairs132k 行 {int(d['row'])}（{len(z)} 原子，{len(quads)} 根可旋转键）："
        f"{dt_txt}；Δr={float(d['dr_mA']):.1f} mÅ、Δθ={float(d['dtheta_deg']):.2f}°\n"
        "橙键 = 可旋转键，红球 = 旋转片段；球色 白/灰/蓝/红 = H/C/N/O",
        fontsize=12)
    fig.tight_layout()
    out = r"demol_qm9\tau_viz_clean.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    print("saved", out)

    d2 = np.load(r"demol_qm9\tau_viz_case_chaos.npz")
    pos_r2, pos_d2 = d2["pos_rdkit"], d2["pos_dft"]
    z2, bonds2, quads2 = d2["z"], d2["bonds"], d2["quads"]
    moved2 = d2["quad_sub"].any(0)
    fig = plt.figure(figsize=(14, 6.5), facecolor="white")
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    draw(ax, pos_r2, z=z2, bonds=bonds2, quads=quads2, moved=moved2,
         title="RDKit 现场构象")
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    draw(ax, pos_d2, z=z2, bonds=bonds2, quads=quads2, moved=moved2,
         ghost=pos_r2, ghost_label="RDKit",
         title="DFT（灰=RDKit）：连“固定侧”都变形，Δτ 手术救不回")
    dt2 = "  ".join(f"Δτ{i + 1}={v:.0f}°" for i, v in enumerate(d2["dtau_deg"]))
    fig.suptitle(f"混沌对照（pairs132k 行 {int(d2['row'])}）：{dt2}；"
                 f"Δr={float(d2['dr_mA']):.1f} mÅ、"
                 f"Δθ={float(d2['dtheta_deg']):.2f}°", fontsize=12)
    fig.tight_layout()
    out2 = r"demol_qm9\tau_viz_chaos.png"
    fig.savefig(out2, dpi=170, bbox_inches="tight")
    print("saved", out2)


if __name__ == "__main__":
    main()
