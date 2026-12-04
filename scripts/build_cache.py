#!/usr/bin/env python
"""构建 τ 网 cache（新格式，分片并行，面向全量 329 万）。

两种数据源：

* --sdf + --labels-csv：官方 PCQM4Mv2 train SDF（9.1G，含 DFT 平衡构象），
  在 SDF mol 副本上现场嵌 RDKit 构象（ETKDGv3+MMFF），与 DFT 构象严格
  原子对齐；标签从 csv 按 idx 取（列名自动识别 gap/homolumogap）。
* --csv：SMILES + gap（如 valid 集），RDKit 加氢后嵌入构象，无 DFT。

流程：流式读入 -> worker 池 featurize -> 主进程累积到 --shard-size 个分子
写一分片 -> 全部完成后 merge 成最终 cache（含 cache_stats.json）。

用法（服务器 48 workers，预计十几小时）：
    python scripts/build_cache.py \
        --sdf data/pcq/pcqm4m-v2-train.sdf \
        --labels-csv data/pcq/pcq_train_labels.csv \
        --out data/pcq_cache_full --workers 48 --shard-size 50000
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from taunet import cacheio, featurize  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build TauNet cache (sharded)")
    src = p.add_argument_group("数据源（二选一）")
    src.add_argument("--sdf", default="", help="官方 pcqm4m-v2-train.sdf")
    src.add_argument("--labels-csv", default="", help="idx,smiles,gap（支持 .gz）")
    src.add_argument("--csv", default="", help="含 smiles 与 gap 列的 csv（无 DFT）")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--shard-size", type=int, default=50000)
    p.add_argument("--spd-cap", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="调试用：只处理前 N 个分子")
    return p.parse_args()


def _open_csv(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_labels(path: str) -> dict[int, float]:
    """idx -> gap(eV)。列名自动识别：idx|index，gap|homolumogap|homo_lumo_gap。"""
    labels: dict[int, float] = {}
    with _open_csv(path) as f:
        reader = csv.DictReader(f)
        cols = {c.lower(): c for c in (reader.fieldnames or [])}
        idx_c = next((cols[c] for c in ("idx", "index") if c in cols), None)
        gap_c = next((cols[c] for c in
                      ("gap", "homolumogap", "homo_lumo_gap") if c in cols), None)
        if gap_c is None:
            raise ValueError(f"{path} 找不到 gap 列：{reader.fieldnames}")
        for i, row in enumerate(reader):
            key = int(row[idx_c]) if idx_c else i
            labels[key] = float(row[gap_c])
    return labels


# --------------------------------------------------------------------------
# worker（模块级函数，可被 pickle）
# --------------------------------------------------------------------------
_WORKER_CAP = 8


def _init_worker(cap: int) -> None:
    global _WORKER_CAP
    _WORKER_CAP = cap


def _work_sdf(payload: tuple[int, float, str]):
    """SDF mol block -> per-mol 特征。pos_dft 取 SDF conformer。"""
    idx, gap, block = payload
    from rdkit import Chem

    mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=True)
    if mol is None:
        return idx, None
    pos_dft = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
    _, pos_rdkit = featurize.embed_conformer(mol)
    feats = featurize.featurize_mol(mol, pos_rdkit, pos_dft, gap,
                                    split=0, spd_cap=_WORKER_CAP)
    return idx, feats


def _work_csv(payload: tuple[int, float, str]):
    """SMILES -> per-mol 特征（加氢 + 嵌入，无 DFT）。"""
    idx, gap, smiles = payload
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return idx, None
    mol = Chem.AddHs(mol)
    _, pos_rdkit = featurize.embed_conformer(mol)
    feats = featurize.featurize_mol(mol, pos_rdkit, None, gap,
                                    split=1, spd_cap=_WORKER_CAP)
    return idx, feats


def _iter_sdf_blocks(path: str):
    """流式产出 (position_idx, mol_block)。按 '$$$$' 分隔。"""
    idx = 0
    buf: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("$$$$"):
                if buf:
                    yield idx, "\n".join(buf)
                    idx += 1
                    buf = []
            else:
                buf.append(line.rstrip("\n"))
    if buf:
        yield idx, "\n".join(buf)


def main() -> None:
    args = parse_args()
    if bool(args.sdf) == bool(args.csv):
        raise SystemExit("必须且只能给 --sdf（配 --labels-csv）或 --csv")

    os.makedirs(args.out, exist_ok=True)
    shard_root = os.path.join(args.out, "_shards")
    os.makedirs(shard_root, exist_ok=True)

    if args.sdf:
        labels = load_labels(args.labels_csv)
        print(f"[labels] {len(labels)} 条", flush=True)

        def make_iter():
            for idx, block in _iter_sdf_blocks(args.sdf):
                if idx not in labels:
                    continue
                yield idx, labels[idx], block
        work = _work_sdf
    else:
        rows = []
        with _open_csv(args.csv) as f:
            reader = csv.DictReader(f)
            cols = {c.lower(): c for c in (reader.fieldnames or [])}
            smi_c = next((cols[c] for c in ("smiles", "canonical_smiles")
                          if c in cols), None)
            gap_c = next((cols[c] for c in
                          ("gap", "homolumogap", "homo_lumo_gap")
                          if c in cols), None)
            if smi_c is None or gap_c is None:
                raise SystemExit(f"{args.csv} 需要 smiles 与 gap 列")
            for i, row in enumerate(reader):
                rows.append((i, float(row[gap_c]), row[smi_c]))

        def make_iter():
            yield from rows
        work = _work_csv

    import multiprocessing as mp

    store = cacheio.new_store()
    shard_dirs: list[str] = []
    done = failed = 0
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers, initializer=_init_worker,
                  initargs=(args.spd_cap,)) as pool:
        for idx, feats in pool.imap(work, make_iter(), chunksize=64):
            if args.limit and done >= args.limit:
                break
            if feats is None:
                failed += 1
                continue
            cacheio.add_molecule(store, feats)
            done += 1
            if done % 5000 == 0:
                rate = done / max(time.time() - t0, 1e-6)
                print(f"[build] {done} mols ({rate:.0f}/s, failed={failed})",
                      flush=True)
            if store["n_mol"] >= args.shard_size:
                sd = os.path.join(shard_root, f"shard_{len(shard_dirs):05d}")
                cacheio.write_shard(store, sd, len(shard_dirs) * args.shard_size)
                shard_dirs.append(sd)
                store = cacheio.new_store()
    if store["n_mol"]:
        sd = os.path.join(shard_root, f"shard_{len(shard_dirs):05d}")
        cacheio.write_shard(store, sd, len(shard_dirs) * args.shard_size)
        shard_dirs.append(sd)

    print(f"[build] done: {done} mols, {failed} failed, "
          f"{len(shard_dirs)} shards, {time.time() - t0:.0f}s", flush=True)
    if not shard_dirs:
        raise SystemExit("没有任何分子被成功 featurize")

    meta = {
        "source": args.sdf or args.csv,
        "has_dft": bool(args.sdf),
        "targets": [{"name": "gap", "unit": "eV"}],
        "spd_cap": args.spd_cap,
        "n_failed": failed,
    }
    stats = cacheio.merge_shards(shard_dirs, args.out, meta)
    print(f"[merge] -> {args.out}: {stats}", flush=True)


if __name__ == "__main__":
    main()
