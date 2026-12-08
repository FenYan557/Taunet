#!/bin/bash
# GeoOpt-Net 零样本精修 holdout RDKit 构象 -> 预处理 -> pcq_lora 模型评测
# 对照：RDKit 原样 177.3 meV / DFT 构象 87.4 meV（runs/holdout_ablation.log）
# 用法：bash scripts/chain_geoopt_holdout.sh 2>&1 | tee runs/geoopt_holdout.log
set -e
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python

echo "=== [1/3] GeoOpt-Net 精修 (68,797) ==="
$PY scripts/geoopt_refine_jsonl.py \
    --in data/pcq/holdout_rdkit_common.jsonl.gz \
    --out data/pcq/holdout_geoopt.jsonl.gz \
    --batch-size 64

echo "=== [2/3] 预处理 ==="
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/pcq/holdout_geoopt.jsonl.gz \
    --cache-dir data/pcq_cache_holdout_geoopt

echo "=== [3/3] pcq_lora 模型评测（GeoOpt 精修构象） ==="
$PY scripts/eval_pcq_lora.py \
    --ckpt runs/pcq_lora/last.pt \
    --cache-dir data/pcq_cache_holdout_geoopt --split train

echo "=== 全部完成 ==="
