"""cache 构建 I/O：分片累积 -> 写 shard -> 合并（面向 329 万全量）。

所有数组 ragged 平铺 + offsets 寻址，布局见 README「Cache 格式」。
"""

from __future__ import annotations

import json
import os

import numpy as np

# 每分子特征（featurize.py 产出的 per-mol dict 键）
FEAT_KEYS = (
    "atom_class", "pos", "pos_dft",
    "bond_pairs", "bond_class",
    "line_shared", "spd_line", "spd_atom",
    "quads",
)


def new_store() -> dict:
    """空累积器：变长数组平铺 + offsets（含哨兵，finalize 时收口）。"""
    store: dict[str, list] = {k: [] for k in FEAT_KEYS}
    store["targets"] = []
    store["split"] = []
    store["n_mol"] = 0
    store["n_atom"] = 0
    store["n_bond"] = 0
    store["n_quad"] = 0
    return store


def add_molecule(store: dict, feats: dict) -> None:
    """feats = featurize 的 per-mol 输出（numpy，无 padding）。"""
    for k in FEAT_KEYS:
        store[k].append(np.asarray(feats[k]))
    store["targets"].append(float(feats["gap_eV"]))
    store["split"].append(int(feats.get("split", 0)))
    store["n_mol"] += 1
    store["n_atom"] += int(feats["atom_class"].shape[0])
    store["n_bond"] += int(feats["bond_class"].shape[0])
    store["n_quad"] += int(feats["quads"].shape[0])


def _offsets(store: dict, key: str, per_mol: list[int]) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(np.asarray(per_mol, dtype=np.int64))])


def write_shard(store: dict, out_dir: str, shard_idx: int) -> None:
    """把一个 shard 的累积物写成 npy 目录（offsets 此时收口为 n+1 维）。"""
    os.makedirs(out_dir, exist_ok=True)
    # 方阵（line_shared/spd_line/spd_atom）逐分子形状不同，先展平再拼
    flat = {k: (np.concatenate([np.asarray(a).reshape(-1) for a in store[k]])
                if store[k] else np.zeros(0, dtype=_dtype(k)))
            for k in FEAT_KEYS}

    def per_mol_size(k: str) -> np.ndarray:
        """每个分子在该数组上的平铺长度。"""
        if k == "atom_class":
            return np.asarray([a.shape[0] for a in store["atom_class"]])
        if k == "pos" or k == "pos_dft":
            return np.asarray([a.shape[0] for a in store["pos"]])
        if k == "bond_pairs" or k == "bond_class":
            return np.asarray([a.shape[0] for a in store["bond_pairs"]])
        if k in ("line_shared", "spd_line"):
            return np.asarray([a.shape[0] for a in store["bond_class"]]) ** 2
        if k == "spd_atom":
            return np.asarray([a.shape[0] for a in store["atom_class"]]) ** 2
        if k == "quads":
            return np.asarray([a.shape[0] for a in store["quads"]]) * 4
        raise KeyError(k)

    out = {
        "atom_class": flat["atom_class"].astype(np.int8),
        "pos": flat["pos"].astype(np.float32).reshape(-1, 3),
        "pos_dft": flat["pos_dft"].astype(np.float32).reshape(-1, 3),
        "bond_pairs": flat["bond_pairs"].astype(np.int32).reshape(-1, 2),
        "bond_class": flat["bond_class"].astype(np.int8),
        "line_shared": flat["line_shared"].astype(np.int16).reshape(-1),
        "spd_line": flat["spd_line"].astype(np.int16).reshape(-1),
        "spd_atom": flat["spd_atom"].astype(np.int16).reshape(-1),
        "quads": flat["quads"].astype(np.int16).reshape(-1, 4),
        "targets": np.asarray(store["targets"], dtype=np.float32).reshape(-1, 1),
        "split": np.asarray(store["split"], dtype=np.int8),
    }
    offs = {
        "atom_offsets": _offsets(store, "atom", per_mol_size("atom_class")),
        "bond_offsets": _offsets(store, "bond", per_mol_size("bond_class")),
        "line_shared_offsets": _offsets(store, "ls", per_mol_size("line_shared")),
        "spd_line_offsets": _offsets(store, "sl", per_mol_size("spd_line")),
        "spd_atom_offsets": _offsets(store, "sa", per_mol_size("spd_atom")),
        "quad_offsets": _offsets(store, "q", per_mol_size("quads") // 4),
    }
    index = np.arange(shard_idx, shard_idx + store["n_mol"], dtype=np.int64)
    out["index"] = index
    for name, arr in {**out, **offs}.items():
        np.save(os.path.join(out_dir, f"{name}.npy"), arr)
    stats = {
        "n_mol": store["n_mol"], "n_atom": store["n_atom"],
        "n_bond": store["n_bond"], "n_quad": store["n_quad"],
    }
    with open(os.path.join(out_dir, "shard_stats.json"), "w",
              encoding="utf-8") as f:
        json.dump(stats, f)


def _dtype(key: str):
    return {
        "atom_class": np.int64, "pos": np.float32, "pos_dft": np.float32,
        "bond_pairs": np.int64, "bond_class": np.int64,
        "line_shared": np.int64, "spd_line": np.int64,
        "spd_atom": np.int64, "quads": np.int64,
    }[key]


OFFSET_FOR = {
    "atom_class": "atom_offsets", "pos": "atom_offsets",
    "pos_dft": "atom_offsets", "bond_pairs": "bond_offsets",
    "bond_class": "bond_offsets", "line_shared": "line_shared_offsets",
    "spd_line": "spd_line_offsets", "spd_atom": "spd_atom_offsets",
    "quads": "quad_offsets",
}

FINAL_ARRAYS = (
    "index", "atom_class", "atom_offsets", "pos", "pos_dft",
    "bond_pairs", "bond_class", "bond_offsets",
    "line_shared", "line_shared_offsets",
    "spd_line", "spd_line_offsets",
    "spd_atom", "spd_atom_offsets",
    "quads", "quad_offsets",
    "targets", "split",
)


def merge_shards(shard_dirs: list[str], out_dir: str, meta: dict) -> dict:
    """合并 shard 目录为最终 cache（offsets 重基于全局）。"""
    os.makedirs(out_dir, exist_ok=True)
    n_mol = 0
    for name in FINAL_ARRAYS:
        parts = [np.load(os.path.join(d, f"{name}.npy")) for d in shard_dirs]
        if name.endswith("_offsets"):
            base = 0
            merged = []
            for p in parts:
                merged.append(p + base)
                base += int(p[-1])
            arr = np.concatenate(merged)
        else:
            arr = np.concatenate(parts)
        np.save(os.path.join(out_dir, f"{name}.npy"), arr)
        if name == "index":
            n_mol = len(arr)
    stats = {
        **meta,
        "n_mol": int(n_mol),
        "format": "taunet-v1",
    }
    with open(os.path.join(out_dir, "cache_stats.json"), "w",
              encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats
