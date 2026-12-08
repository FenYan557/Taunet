#!/bin/bash
# 补集构象税实测：ChemBERTa2 132k 子集的补集里随机抽 5000 个分子，
# 同一批分子分别用 RDKit 构象和 DFT 构象（SDF）喂同一个 LoRA 模型，
# 与 holdout 消融（79.8 meV）同口径，模型用 runs/pcq_lora/last.pt。
# 用法：bash scripts/chain_complement_eval.sh 2>&1 | tee runs/complement_eval.log
set -e
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python

echo "=== [1/5] RDKit 构象生成 (5k) ==="
$PY scripts/gen_pcq_valid_conformers.py \
    --smiles-file data/pcq/complement5k_smiles.csv \
    --out data/pcq/complement5k_rdkit.jsonl.gz \
    --workers 48

echo "=== [2/5] SDF 抽 DFT 构象 ==="
$PY scripts/extract_pcq_subset_sdf.py \
    --sdf data/pcq/pcqm4m-v2-train.sdf \
    --subset-csv data/pcq/complement5k_smiles.csv \
    --out data/pcq/complement5k_dft.jsonl.gz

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

rdk = load("data/pcq/complement5k_rdkit.jsonl.gz")
dft = load("data/pcq/complement5k_dft.jsonl.gz")
common = sorted(set(rdk) & set(dft))
print(f"rdkit={len(rdk)} dft={len(dft)} common={len(common)}")
for name, src in (("rdkit", rdk), ("dft", dft)):
    with gzip.open(f"data/pcq/complement5k_{name}_common.jsonl.gz", "wt") as out:
        for idx in common:
            out.write(json.dumps(src[idx]) + "\n")
EOF

echo "=== [4/5] 预处理成两个缓存 ==="
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/pcq/complement5k_rdkit_common.jsonl.gz \
    --cache-dir data/pcq_cache_complement_rdkit
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/pcq/complement5k_dft_common.jsonl.gz \
    --cache-dir data/pcq_cache_complement_dft

echo "=== [5/5] LoRA 模型双构象推理 ==="
echo "----- RDKit 构象 -----"
$PY scripts/eval_pcq_lora.py \
    --ckpt runs/pcq_lora/last.pt \
    --cache-dir data/pcq_cache_complement_rdkit --split train
echo "----- DFT 构象 -----"
$PY scripts/eval_pcq_lora.py \
    --ckpt runs/pcq_lora/last.pt \
    --cache-dir data/pcq_cache_complement_dft --split train

echo "=== 全部完成 ==="
