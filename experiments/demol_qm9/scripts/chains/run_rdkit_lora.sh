#!/bin/bash
# RDKit 构象对齐实验：ChemBERTa2 子集改用 RDKit 构象做 LoRA 微调，
# valid 同样是 RDKit 构象 —— 与 runs/pcq_lora（DFT 构象训练, 187.1 meV）
# 只差"训练构象来源"一个变量。
# 用法：bash scripts/run_rdkit_lora.sh 2>&1 | tee runs/pcq_lora_rdkit.log
set -e
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [1/4] 子集 jsonl -> smiles csv（保证分子集合与基线一致）==="
$PY - <<'EOF'
import csv, gzip, json

with gzip.open("data/pcq/train_subset_140k.jsonl.gz", "rt") as fh, \
     open("data/pcq/subset132k_smiles.csv", "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["idx", "smiles", "y"])
    n = 0
    for line in fh:
        rec = json.loads(line)
        w.writerow([rec["subset_idx"],
                    rec["labels"]["object"]["SMILES"],
                    rec["labels"]["object"]["gap"]])
        n += 1
print(f"{n} rows -> data/pcq/subset132k_smiles.csv")
EOF

echo "=== [2/4] 生成 RDKit 构象 (132k) ==="
$PY scripts/gen_pcq_valid_conformers.py \
    --smiles-file data/pcq/subset132k_smiles.csv \
    --out data/pcq/train_subset_140k_rdkit.jsonl.gz \
    --workers 48

echo "=== [3/4] 特征化（train=RDKit 子集, val=已有 RDKit valid）==="
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/pcq/train_subset_140k_rdkit.jsonl.gz \
    --valid-jsonl data/pcq/valid_rdkit.jsonl.gz \
    --cache-dir data/pcq_cache_rdkit

echo "=== [4/4] LoRA 微调（超参与 runs/pcq_lora 基线一致）==="
~/yangsensen/venvs/demol/bin/torchrun --nproc_per_node=4 --master_port=29504 \
    scripts/run_pcq_finetune.py --preset paper \
    --pretrained runs/pretrain_paper/ema_model.pt \
    --cache-dir data/pcq_cache_rdkit --out-dir runs/pcq_lora_rdkit \
    --set-train batch_size=256 --set-train total_steps=20000 \
    --set-train amp=bf16 --set-train eval_every=500 \
    --num-workers 8

echo "=== 全部完成 ==="
