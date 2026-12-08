#!/bin/bash
# 接力：等 gsup_lora（v2，LoRA 预训好）跑完 -> 启动 gsup_lora_scratch
# （LoRA 从零 + G，DFT 坐标监督，16k 步，lr-lora 5e-4）
# 用法：nohup bash scripts/chain_gsup_scratch.sh > runs/chain_gsup_scratch.log 2>&1 &
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python

echo "[chain] 等待 v2 (gsup_lora) 结束..."
while pgrep -f "run_gsup_finetune.py.*out-dir runs/gsup_lora " > /dev/null; do
    sleep 60
done
echo "[chain] v2 已结束，启动 scratch 版"

CUDA_VISIBLE_DEVICES=2 PYTORCH_ALLOC_CONF=expandable_segments:True \
$PY scripts/run_gsup_finetune.py \
    --ckpt runs/pcq_lora_mix_m3d/best.pt \
    --cache-dir data/pcq_cache_pairs132k \
    --sidecar data/pcq/pairs132k_dftpos.npz \
    --val-cache-dir data/pcq_cache_v2 \
    --out-dir runs/gsup_lora_scratch \
    --steps 16000 --batch-size 128 \
    --lr-lora 5e-4 --scratch-lora

echo "[chain] scratch 版完成"
