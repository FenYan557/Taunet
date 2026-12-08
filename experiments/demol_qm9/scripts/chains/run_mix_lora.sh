#!/bin/bash
# 混合构象 LoRA：同一批 132k 分子的 DFT 构象 + RDKit 构象合并成 264k 训练集，
# valid 仍是 RDKit 构象。与 runs/pcq_lora（纯DFT, 187.1）和
# runs/pcq_lora_rdkit（纯RDKit, ~150）构成三方对照。
# 用法：bash scripts/run_mix_lora.sh 2>&1 | tee runs/pcq_lora_mix_prep.log
set -e
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python

echo "=== [1/2] 合并 DFT + RDKit 构象 -> 264k 训练集 ==="
$PY - <<'EOF'
import gzip, json

srcs = ["data/pcq/train_subset_140k.jsonl.gz",        # DFT 构象
        "data/pcq/train_subset_140k_rdkit.jsonl.gz"]  # RDKit 构象 (seed 42)
n = 0
with gzip.open("data/pcq/train_subset_mix.jsonl.gz", "wt") as out:
    for src in srcs:
        with gzip.open(src, "rt") as fh:
            for line in fh:
                out.write(line)
                n += 1
print(f"{n} rows -> data/pcq/train_subset_mix.jsonl.gz")
EOF

echo "=== [2/2] 特征化混合缓存 ==="
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/pcq/train_subset_mix.jsonl.gz \
    --valid-jsonl data/pcq/valid_rdkit.jsonl.gz \
    --cache-dir data/pcq_cache_mix

echo "=== 准备完成。等 GPU 空出来后跑： ==="
echo "torchrun --nproc_per_node=4 scripts/run_pcq_finetune.py --preset paper \\"
echo "  --pretrained runs/pretrain_paper/ema_model.pt \\"
echo "  --cache-dir data/pcq_cache_mix --out-dir runs/pcq_lora_mix \\"
echo "  --set-train batch_size=128 --set-train total_steps=20000 \\"
echo "  --set-train amp=bf16 --set-train eval_every=500 --num-workers 8"
