"""数据集与 collate。

支持两种布局：

* **新格式**（本仓库 build_cache.py 产物）：quads / spd_atom / pos_dft 内建
  在 cache 目录里（meta.json 标记 has_dft）。
* **旧格式**（demol 仓库 cache）：quads 来自外部 plans 目录
  （quad_atoms/quad_offsets），pos_dft 来自 sidecar npz（pos_dft/n_atoms），
  spd_atom 缺失时 collate 期 BFS 现算。

两种布局对外接口一致：__getitem__ 返回 ragged numpy dict，tau_collate 出
  dense batch（含 τ 的 (cos,sin) 与真值 Δτ = wrap(τ_DFT − τ_RDKit)）。
"""

from __future__ import annotations

import os

import numpy as np
import torch

from .geom import spd_bfs, torsion_cossin

CACHE_ARRAYS = (
    "index", "atom_class", "atom_offsets", "pos",
    "bond_pairs", "bond_class", "bond_offsets",
    "line_shared", "line_shared_offsets",
    "spd_line", "spd_line_offsets",
    "targets",
)


class TauDataset(torch.utils.data.Dataset):
    """内存映射分子 cache，按行 carve 出 train/val。"""

    def __init__(
        self,
        cache_dir: str,
        dftpos: str = "",          # sidecar npz（旧格式 DFT 坐标）
        plans: str = "",           # 手术计划目录（旧格式 quads）
        carve: str = "all",        # train / val / all（行位次 val_mod 切分）
        val_mod: int = 50,
        subset: int = 0,           # >0 = 只取前 subset 行（冒烟/调试）
        split_value: int | None = None,  # 给定时按 split.npy == split_value 取行
    ):
        self.dir = cache_dir
        self.arrays = {}
        for name in CACHE_ARRAYS:
            path = os.path.join(cache_dir, f"{name}.npy")
            if os.path.exists(path):
                self.arrays[name] = np.load(path, mmap_mode="r")
        if "index" not in self.arrays:
            raise FileNotFoundError(f"{cache_dir} 不是合法 cache（缺 index.npy）")
        n_cache = len(self.arrays["index"])

        # 新格式可选数组
        self.new_format = os.path.exists(os.path.join(cache_dir, "quads.npy"))
        if self.new_format:
            self.arrays["quads"] = np.load(os.path.join(cache_dir, "quads.npy"),
                                           mmap_mode="r")
            self.arrays["quad_offsets"] = np.load(
                os.path.join(cache_dir, "quad_offsets.npy"))
            if os.path.exists(os.path.join(cache_dir, "pos_dft.npy")):
                self.arrays["pos_dft"] = np.load(
                    os.path.join(cache_dir, "pos_dft.npy"), mmap_mode="r")
        else:
            if not plans:
                raise ValueError("旧格式 cache 需要 --plans 目录提供 quads")
            self.plan_arrays = {
                n: np.load(os.path.join(plans, f"{n}.npy"), mmap_mode="r")
                for n in ("quad_atoms", "quad_offsets")
            }

        # DFT 坐标：cache 内建 或 sidecar npz
        if "pos_dft" in self.arrays:
            self.dft_in_cache = True
        else:
            self.dft_in_cache = False
            if dftpos:
                side = np.load(dftpos)
                self.dft_pos = np.asarray(side["pos_dft"], dtype=np.float32)
                n_atoms = np.asarray(side["n_atoms"], dtype=np.int64)
                if len(n_atoms) != n_cache:
                    raise ValueError(
                        f"{dftpos} 行数({len(n_atoms)})与 cache({n_cache})不一致")
                self.dft_offsets = np.concatenate(
                    [[0], np.cumsum(n_atoms)]).astype(np.int64)
            else:
                self.dft_pos = np.zeros((0, 3), dtype=np.float32)
                self.dft_offsets = np.zeros(n_cache + 1, dtype=np.int64)

        # 新格式 spd_atom（原子图距离，构建期预算）；旧格式 collate 现算
        if os.path.exists(os.path.join(cache_dir, "spd_atom.npy")):
            self.arrays["spd_atom"] = np.load(
                os.path.join(cache_dir, "spd_atom.npy"), mmap_mode="r")
            self.arrays["spd_atom_offsets"] = np.load(
                os.path.join(cache_dir, "spd_atom_offsets.npy"))

        if split_value is not None and os.path.exists(
                os.path.join(cache_dir, "split.npy")):
            split = np.load(os.path.join(cache_dir, "split.npy"))
            rows = np.flatnonzero(split == split_value).astype(np.int64)
        else:
            rows = np.arange(n_cache, dtype=np.int64)
        if carve == "train":
            rows = rows[(rows % val_mod) != 0]
        elif carve == "val":
            rows = rows[(rows % val_mod) == 0]
        elif carve != "all":
            raise ValueError(f"未知 carve={carve!r}（train/val/all）")
        self.rows = rows
        if subset and 0 < subset < len(rows):
            self.rows = rows[:subset]

    def close(self) -> None:
        for arr in self.arrays.values():
            mapping = getattr(arr, "_mmap", None)
            if mapping is not None:
                mapping.close()
        self.arrays = {}
        self.rows = np.zeros(0, dtype=np.int64)

    def __enter__(self) -> "TauDataset":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __len__(self) -> int:
        return int(self.rows.shape[0])

    def __getitem__(self, k: int) -> dict:
        row = int(self.rows[k])
        a = self.arrays
        a0, a1 = int(a["atom_offsets"][row]), int(a["atom_offsets"][row + 1])
        b0, b1 = int(a["bond_offsets"][row]), int(a["bond_offsets"][row + 1])
        n, m = a1 - a0, b1 - b0
        h0, h1 = (int(a["line_shared_offsets"][row]),
                  int(a["line_shared_offsets"][row + 1]))
        l0, l1 = (int(a["spd_line_offsets"][row]),
                  int(a["spd_line_offsets"][row + 1]))

        if self.new_format:
            q0, q1 = (int(a["quad_offsets"][row]),
                      int(a["quad_offsets"][row + 1]))
            quads = np.asarray(a["quads"][q0:q1], dtype=np.int64).reshape(-1, 4)
        else:
            q0, q1 = (int(self.plan_arrays["quad_offsets"][row]),
                      int(self.plan_arrays["quad_offsets"][row + 1]))
            quads = np.asarray(
                self.plan_arrays["quad_atoms"][q0:q1], dtype=np.int64
            ).reshape(-1, 4)

        if self.dft_in_cache:
            pos_dft = np.asarray(a["pos_dft"][a0:a1], dtype=np.float32)
        else:
            d0, d1 = int(self.dft_offsets[row]), int(self.dft_offsets[row + 1])
            pos_dft = (self.dft_pos[d0:d1] if d1 > d0
                       else np.zeros((0, 3), dtype=np.float32))

        out = {
            "n": int(n),
            "m": int(m),
            "pos": np.asarray(a["pos"][a0:a1], dtype=np.float32),
            "pos_dft": pos_dft,
            "atom_class": np.asarray(a["atom_class"][a0:a1], dtype=np.int64),
            "bond_pairs": np.asarray(a["bond_pairs"][b0:b1], dtype=np.int64),
            "bond_class": np.asarray(a["bond_class"][b0:b1], dtype=np.int64),
            "line_shared": np.asarray(
                a["line_shared"][h0:h1], dtype=np.int64).reshape(m, m),
            "spd_line": np.asarray(
                a["spd_line"][l0:l1], dtype=np.int64).reshape(m, m),
            "quads": quads,
            "gap_eV": float(a["targets"][row][0]),
        }
        if "spd_atom" in self.arrays:
            s0, s1 = (int(a["spd_atom_offsets"][row]),
                      int(a["spd_atom_offsets"][row + 1]))
            out["spd_atom"] = np.asarray(
                a["spd_atom"][s0:s1], dtype=np.int64).reshape(n, n)
        return out


def tau_collate(items: list[dict], spd_cap: int = 8) -> dict[str, torch.Tensor]:
    """ragged -> dense：键图 + 原子图 + quads + τ(cos,sin) + 真值 Δτ + gap(meV)。"""
    b = len(items)
    m_max = max(1, max(it["m"] for it in items))
    n_max = max(1, max(it["n"] for it in items))
    q_max = max(1, max(it["quads"].shape[0] for it in items))

    bond_idx = np.zeros((b, m_max, 2), dtype=np.int64)
    bond_class = np.zeros((b, m_max), dtype=np.int64)
    bond_z = np.zeros((b, m_max, 2), dtype=np.int64)
    bond_mask = np.zeros((b, m_max), dtype=bool)
    line_shared = np.full((b, m_max, m_max), -1, dtype=np.int64)
    spd_line = np.zeros((b, m_max, m_max), dtype=np.int64)
    pos = np.zeros((b, n_max, 3), dtype=np.float32)
    pos_dft = np.zeros((b, n_max, 3), dtype=np.float32)
    quads = np.zeros((b, q_max, 4), dtype=np.int64)
    quad_mask = np.zeros((b, q_max), dtype=bool)
    quad_bond = np.full((b, q_max), -1, dtype=np.int64)
    quad_side = np.full((b, q_max, 2), -1, dtype=np.int64)
    gap = np.zeros(b, dtype=np.float32)
    atom_z = np.zeros((b, n_max), dtype=np.int64)
    atom_mask = np.zeros((b, n_max), dtype=bool)
    spd_atom = np.zeros((b, n_max, n_max), dtype=np.int64)

    for k, it in enumerate(items):
        n, m = it["n"], it["m"]
        pos[k, :n] = it["pos"]
        if it["pos_dft"].shape[0] == n:
            pos_dft[k, :n] = it["pos_dft"]
        gap[k] = it["gap_eV"] * 1000.0                 # eV -> meV
        atom_z[k, :n] = it["atom_class"]
        atom_mask[k, :n] = True
        if "spd_atom" in it:
            spd_atom[k, :n, :n] = it["spd_atom"]
        else:
            spd_atom[k, :n, :n] = spd_bfs(n, it["bond_pairs"], spd_cap)
        bmap = {}
        for t in range(m):
            i, j = int(it["bond_pairs"][t, 0]), int(it["bond_pairs"][t, 1])
            bond_idx[k, t] = (i, j)
            bond_class[k, t] = int(it["bond_class"][t])
            bond_z[k, t] = (it["atom_class"][i], it["atom_class"][j])
            bmap[(i, j)] = t                           # pairs 已按 (min,max) 排序
        bond_mask[k, :m] = True
        line_shared[k, :m, :m] = it["line_shared"]
        spd_line[k, :m, :m] = it["spd_line"]
        for q in range(it["quads"].shape[0]):
            a, f, r, d = (int(x) for x in it["quads"][q])
            quads[k, q] = (a, f, r, d)
            quad_mask[k, q] = True
            quad_bond[k, q] = bmap.get((min(f, r), max(f, r)), -1)
            quad_side[k, q, 0] = bmap.get((min(a, f), max(a, f)), -1)
            quad_side[k, q, 1] = bmap.get((min(r, d), max(r, d)), -1)

    to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
    batch = {
        "bond_idx": to_t(bond_idx),
        "bond_class": to_t(bond_class),
        "bond_z": to_t(bond_z),
        "bond_mask": to_t(bond_mask),
        "atom_z": to_t(atom_z),
        "atom_mask": to_t(atom_mask),
        "spd_atom": to_t(spd_atom),
        "line_shared": to_t(line_shared),
        "spd_line": to_t(spd_line),
        "pos": to_t(pos),
        "pos_dft": to_t(pos_dft),
        "quads": to_t(quads),
        "quad_mask": to_t(quad_mask),
        "quad_bond": to_t(quad_bond),
        "quad_side": to_t(quad_side),
        "gap": to_t(gap),
    }
    # τ(cos,sin)：RDKit 输入态与 DFT oracle 态；真值 Δτ = τ_DFT − τ_RDKit（wrap）
    cos_r, sin_r = torsion_cossin(batch["pos"], batch["quads"])
    cos_d, sin_d = torsion_cossin(batch["pos_dft"], batch["quads"])
    qmf = batch["quad_mask"].unsqueeze(-1).float()
    batch["tau_cs"] = torch.stack([cos_r, sin_r], -1) * qmf
    batch["tau_cs_dft"] = torch.stack([cos_d, sin_d], -1) * qmf
    cosd = cos_d * cos_r + sin_d * sin_r
    sind = sin_d * cos_r - cos_d * sin_r
    batch["dtau_target"] = torch.atan2(sind, cosd) * batch["quad_mask"].float()
    # quad 的键映射必须齐全（否则 Δτ 头读到错键）
    valid = batch["quad_mask"]
    assert bool((batch["quad_bond"][valid] >= 0).all()), "quad 中心键映射失败"
    assert bool((batch["quad_side"][valid] >= 0).all()), "quad 侧键映射失败"
    return batch
