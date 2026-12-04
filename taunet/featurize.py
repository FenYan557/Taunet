"""RDKit 分子 -> cache 特征（词表 / 键 / quads / SPD / 构象嵌入）。

仅服务器/本机有 RDKit 时使用（build_cache.py）；模型与数据读取不依赖本模块。
元素词表 **只允许追加，不允许重排**（旧 cache 的类别索引按旧顺序解释）。
"""

from __future__ import annotations

import numpy as np

ATOM_VOCAB = (
    "H", "C", "N", "O", "F", "OTHER",
    "B", "Si", "P", "S", "Cl", "Br", "I", "Se",
)
N_ATOM_CLASSES = len(ATOM_VOCAB)

_Z_TO_CLASS = {
    1: 0, 6: 1, 7: 2, 8: 3, 9: 4,                    # H C N O F
    5: 6, 14: 7, 15: 8, 16: 9, 17: 10, 35: 11, 53: 12, 34: 13,
}
OTHER_CLASS = ATOM_VOCAB.index("OTHER")              # 5

_BOND_CLASS = {1: 1, 2: 2, 3: 3, 12: 4}              # SINGLE/DOUBLE/TRIPLE/AROMATIC


def atom_class_of(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z)
    out = np.full(z.shape, OTHER_CLASS, dtype=np.int64)
    for zi, cls in _Z_TO_CLASS.items():
        out[z == zi] = cls
    return out


# --------------------------------------------------------------------------
# 图矩阵
# --------------------------------------------------------------------------
def line_shared_matrix(pairs: np.ndarray, m: int) -> np.ndarray:
    """(M,M)：两键共享的原子索引，无共享 = −1，对角 = −1。"""
    out = np.full((m, m), -1, dtype=np.int16)
    if m == 0:
        return out
    p0, p1 = pairs[:, 0], pairs[:, 1]
    for a in range(m):
        for b_ in range(a + 1, m):
            s = -1
            if p0[a] == p0[b_]:
                s = p0[a]
            elif p0[a] == p1[b_]:
                s = p0[a]
            elif p1[a] == p0[b_]:
                s = p1[a]
            elif p1[a] == p1[b_]:
                s = p1[a]
            if s >= 0:
                out[a, b_] = s
                out[b_, a] = s
    return out


def _spd_matrix(pairs: np.ndarray, nn: int, cap: int) -> np.ndarray:
    from .geom import spd_bfs
    return spd_bfs(nn, pairs, cap)


def quads_of(mol) -> np.ndarray:
    """可旋转键四元组 (a,f,r,d)：非环、单键、两端重原子、两侧有重邻居。

    锚点取原子序号最小的重邻居；f/r 取向按原子序号 f<r。刚体旋转下
    Δτ 监督与 τ 输入在同一 quad 定义下自洽，取向约定不影响学习。
    """
    quads = []
    for bond in mol.GetBonds():
        if bond.IsInRing():
            continue
        if bond.GetBondTypeAsDouble() != 1.0:
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        ai, aj = mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j)
        if ai.GetAtomicNum() <= 1 or aj.GetAtomicNum() <= 1:
            continue
        f, r = (i, j) if i < j else (j, i)

        def heavy_anchor(idx: int, other: int) -> int:
            cands = [n.GetIdx() for n in mol.GetAtomWithIdx(idx).GetNeighbors()
                     if n.GetIdx() != other and n.GetAtomicNum() > 1]
            return min(cands) if cands else -1

        a = heavy_anchor(f, r)
        d = heavy_anchor(r, f)
        if a < 0 or d < 0:
            continue
        quads.append((a, f, r, d))
    return np.asarray(quads, dtype=np.int16).reshape(-1, 4)


# --------------------------------------------------------------------------
# 构象嵌入（RDKit 现场构象，ETKDGv3 + MMFF）
# --------------------------------------------------------------------------
def embed_conformer(mol):
    """在 mol 的副本上嵌入 RDKit 构象（SDF mol 则保持其原子序），返回 (mol, pos)。"""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    m = Chem.Mol(mol)
    if m.GetNumConformers() == 0 or m.GetConformer().GetPositions().shape[0] != m.GetNumAtoms():
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        if AllChem.EmbedMolecule(m, params) != 0:
            params.useRandomCoords = True
            AllChem.EmbedMolecule(m, params)
    try:
        AllChem.MMFFOptimizeMolecule(m)
    except Exception:
        pass
    pos = np.asarray(m.GetConformer().GetPositions(), dtype=np.float32)
    return m, pos


def featurize_mol(mol, pos_rdkit: np.ndarray, pos_dft: np.ndarray | None,
                  gap_eV: float, split: int, spd_cap: int = 8) -> dict | None:
    """mol（键已感知、原子序与 pos 对齐）-> per-mol 特征 dict；失败返回 None。"""
    n = mol.GetNumAtoms()
    if n == 0 or pos_rdkit.shape[0] != n:
        return None
    z = np.asarray([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int64)
    atom_class = atom_class_of(z)

    bonds = list(mol.GetBonds())
    m = len(bonds)
    if m == 0:
        return None
    pairs = np.zeros((m, 2), dtype=np.int32)
    bcls = np.zeros((m,), dtype=np.int8)
    for k, bd in enumerate(bonds):
        i, j = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        pairs[k] = (min(i, j), max(i, j))
        bcls[k] = _BOND_CLASS.get(int(bd.GetBondTypeAsDouble()), 0)
    order = np.argsort(pairs[:, 0].astype(np.int64) * n + pairs[:, 1])
    pairs, bcls = pairs[order], bcls[order]

    ls = line_shared_matrix(pairs, m)
    spd_line = _spd_matrix(pairs, n, spd_cap)
    spd_atom = _spd_matrix(pairs, n, spd_cap)
    quads = quads_of(mol)
    if pos_dft is None or pos_dft.shape[0] != n:
        pos_dft = np.zeros((n, 3), dtype=np.float32)

    return {
        "atom_class": atom_class.astype(np.int8),
        "pos": pos_rdkit.astype(np.float32),
        "pos_dft": pos_dft.astype(np.float32),
        "bond_pairs": pairs,
        "bond_class": bcls,
        "line_shared": ls,
        "spd_line": spd_line,
        "spd_atom": spd_atom,
        "quads": quads,
        "gap_eV": float(gap_eV),
        "split": int(split),
    }
