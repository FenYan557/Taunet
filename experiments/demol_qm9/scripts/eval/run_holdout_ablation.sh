#!/bin/bash
# 构象消融链路：同一批 holdout 分子（不在 ChemBERTa2 子集内），
# 分别用 RDKit 构象和 DFT 构象（SDF）评测同一个 LoRA 模型。
# 用法：bash scripts/run_holdout_ablation.sh 2>&1 | tee runs/holdout_ablation.log
set -e
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python

echo "=== [1/5] RDKit 构象生成 (73k) ==="
$PY scripts/gen_pcq_valid_conformers.py \
    --smiles-file data/pcq/holdout_smiles.csv \
    --out data/pcq/holdout_rdkit.jsonl.gz \
    --workers 48

echo "=== [2/5] SDF 抽 DFT 构象 ==="
$PY scripts/extract_pcq_subset_sdf.py \
    --sdf data/pcq/pcqm4m-v2-train.sdf \
    --subset-csv data/pcq/holdout_smiles.csv \
    --out data/pcq/holdout_dft.jsonl.gz

echo "=== [3/5] 按 subset_idx 取交集 ==="
$PY - <<'EOF'
import gzip, json

def load(path):
    d = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            d[rec["subset_idx"]] = rec
    return d

rdk = load("data/pcq/holdout_rdkit.jsonl.gz")
dft = load("data/pcq/holdout_dft.jsonl.gz")
common = sorted(set(rdk) & set(dft))
print(f"rdkit={len(rdk)} dft={len(dft)} common={len(common)}")
for name, src in (("rdkit", rdk), ("dft", dft)):
    with gzip.open(f"data/pcq/holdout_{name}_common.jsonl.gz", "wt") as out:
        for idx in common:
            out.write(json.dumps(src[idx]) + "\n")
EOF

echo "=== [4/5] 特征化两个缓存 ==="
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/pcq/holdout_rdkit_common.jsonl.gz \
    --cache-dir data/pcq_cache_holdout_rdkit
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/pcq/holdout_dft_common.jsonl.gz \
    --cache-dir data/pcq_cache_holdout_dft

echo "=== [5/5] LoRA 模型双评测 ==="
echo "----- RDKit 构象（推理口径）-----"
$PY scripts/eval_pcq_lora.py \
    --ckpt runs/pcq_lora/last.pt \
    --cache-dir data/pcq_cache_holdout_rdkit --split train
echo "----- DFT 构象（训练口径） -----"
$PY scripts/eval_pcq_lora.py \
    --ckpt runs/pcq_lora/last.pt \
    --cache-dir data/pcq_cache_holdout_dft --split train

echo "=== 全部完成 ==="
