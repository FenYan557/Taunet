#!/bin/bash
# SFT（全参微调）管线冒烟测试：从混合构象集随机抽 5 万条，跑 300 步看崩不崩。
# 用法: bash scripts/run_sft_smoke.sh 2>&1 | tee runs/sft_smoke.log
set -e
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python

echo "=== [1/3] 混合集 264k -> 随机 50k ==="
$PY - <<'EOF'
import gzip, random

rng = random.Random(7)
with gzip.open("data/pcq/train_subset_mix.jsonl.gz", "rt") as fh:
    lines = fh.readlines()
sel = rng.sample(range(len(lines)), 50000)
with gzip.open("data/pcq/subset_mix_50k.jsonl.gz", "wt") as out:
    for i in sorted(sel):
        out.write(lines[i])
print(f"50000/{len(lines)} -> data/pcq/subset_mix_50k.jsonl.gz")
EOF

echo "=== [2/3] 特征化（只要 train，冒烟不评估）==="
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/pcq/subset_mix_50k.jsonl.gz \
    --cache-dir data/pcq_cache_sft50k

echo "=== [3/3] SFT 300 步冒烟（全参, lr=5e-5, 不评估）==="
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
~/yangsensen/venvs/demol/bin/torchrun --nproc_per_node=4 --master_port=29507 \
    scripts/run_pcq_finetune.py --preset paper --no-lora \
    --pretrained runs/pretrain_paper/ema_model.pt \
    --cache-dir data/pcq_cache_sft50k --out-dir runs/sft_smoke \
    --set-train batch_size=128 --set-train total_steps=300 \
    --set-train lr=5e-5 --set-train amp=bf16 --set-train eval_every=100000 \
    --num-workers 8

echo "=== 冒烟通过 ==="
