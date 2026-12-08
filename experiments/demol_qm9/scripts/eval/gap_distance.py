#!/usr/bin/env python
# 表示空间缺口分析：算每个 PCQ 分子的 embedding 到 QM9 embedding 集合的
# kNN 距离，打印分布，并按距离从远到近排序输出名单。
#
#
# 注意：graph_repr = [atom_mean, atom_sum, bond_mean, bond_sum] 四段各 D//4 维。
# sum 段随分子大小线性增长，欧氏距离会被"分子大小"主导而非化学差异。
# --drop-sum 丢掉 sum 段，--normalize 做 L2 归一化（≈余弦距离），
# --pcq-cache-dir 可载入缓存原子数，打印距离与原子数的相关系数来量化大小效应。
#
# 用法：
#   ~/yangsensen/venvs/demol/bin/python scripts/gap_distance.py \
#       --qm9 runs/emb/emb_qm9_train.npz \
#       --pcq runs/emb/emb_pcq_train.npz \
#       --k 5 --out runs/emb/gap_rank.json \
#       --drop-sum --normalize --pcq-cache-dir data/pcq_cache_v2
#
# 输出：
#   1) 终端打印距离分布的分位数 —— 先看分布长什么样，再定筛选阈值；
#   2) gap_rank.json：按距离从远到近排序的 [{row, dist}]，
#      row 是缓存行号（与 extract_embeddings.py 的输出一致），
#      后面拿它回 jsonl 抽 SMILES 组新子集。

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch


def preprocess(x: np.ndarray, drop_sum: bool, normalize: bool) -> np.ndarray:
    if drop_sum:
        q = x.shape[1] // 4
        x = np.concatenate([x[:, :q], x[:, 2 * q: 3 * q]], axis=1)
    if normalize:
        x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-9)
    return np.ascontiguousarray(x, dtype=np.float32)


@torch.no_grad()
def knn_distance(p: np.ndarray, q: np.ndarray, k: int, chunk: int,
                 device: torch.device) -> np.ndarray:
    """p 的每行到 q 集合的 k 近邻平均欧氏距离，分块算防爆显存。"""
    qt = torch.from_numpy(q).to(device)
    out = np.empty(len(p), dtype=np.float32)
    for s in range(0, len(p), chunk):
        pc = torch.from_numpy(p[s : s + chunk]).to(device)
        d = torch.cdist(pc, qt)                          # (chunk, Nq)
        topk = torch.topk(d, k, largest=False).values    # (chunk, k)
        out[s : s + chunk] = topk.mean(dim=1).cpu().numpy()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qm9", required=True, help="QM9 embedding npz（参照系）")
    ap.add_argument("--pcq", required=True, help="PCQ embedding npz")
    ap.add_argument("--k", type=int, default=5, help="到最近 k 个 QM9 分子取平均")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--out", required=True, help="输出 json 路径")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--drop-sum", action="store_true",
                    help="丢掉 sum pooling 段（消除分子大小对距离的主导）")
    ap.add_argument("--normalize", action="store_true",
                    help="L2 归一化 embedding（欧氏距离≈余弦距离）")
    ap.add_argument("--pcq-cache-dir", default=None,
                    help="可选：PCQ 缓存目录，打印距离-原子数相关系数")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    q = preprocess(np.load(args.qm9)["emb"].astype(np.float32),
                   args.drop_sum, args.normalize)
    pz = np.load(args.pcq)
    p = preprocess(pz["emb"].astype(np.float32), args.drop_sum, args.normalize)
    row = pz["row"]
    print(f"[info] QM9 {q.shape}, PCQ {p.shape}, device={device}")

    dist = knn_distance(p, q, args.k, args.chunk, device)

    qs = np.percentile(dist, [10, 25, 50, 75, 90, 99])
    print(f"[dist] p10={qs[0]:.3f} p25={qs[1]:.3f} p50={qs[2]:.3f} "
          f"p75={qs[3]:.3f} p90={qs[4]:.3f} p99={qs[5]:.3f} max={dist.max():.3f}")
    print(f"[dist] mean={dist.mean():.3f} std={dist.std():.3f}")

    if args.pcq_cache_dir:
        off = np.load(os.path.join(args.pcq_cache_dir, "atom_offsets.npy"),
                      mmap_mode="r")
        n_atoms = np.diff(off)[row]              # 每个分子的原子数
        r = float(np.corrcoef(dist, n_atoms)[0, 1])
        print(f"[stat] 距离-原子数 Pearson r = {r:.3f} "
              f"(|r| 接近 1 说明距离被分子大小主导)")

    order = np.argsort(-dist)   # 从远（陌生）到近（熟悉）
    ranking = [{"row": int(row[i]), "dist": round(float(dist[i]), 4)}
               for i in order]
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"k": args.k, "n_qm9": int(len(q)), "n_pcq": int(len(p)),
                   "quantiles": {f"p{q_}": round(float(v), 4)
                                 for q_, v in zip([10, 25, 50, 75, 90, 99], qs)},
                   "ranking": ranking}, fh)
    print(f"[ok  ] 排序名单（远->近）-> {args.out}")
    print("[next] 看分布后定阈值；拿 row 回 data/pcq/train_subset_140k.jsonl.gz "
          "按行抽 SMILES 即可组新子集")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
