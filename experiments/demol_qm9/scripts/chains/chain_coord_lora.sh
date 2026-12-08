#!/bin/bash
# Chain: [wait for pcq_full_mix] -> stage1 coord pre-adaptation (GPU0)
#        -> stage2 mix LoRA finetune from adapted backbone (4xGPU DDP)
# Stage 2 config identical to runs/pcq_lora_mix_m3d (lr 5e-4 default for LoRA,
# 20k steps, bs 128/gpu, bf16).
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python
TR=~/yangsensen/venvs/demol/bin/torchrun

echo "[chain] $(date +%H:%M:%S) waiting for pcq_full_mix to finish..."
while pgrep -f "run_pcq_finetune.py" > /dev/null; do sleep 60; done
echo "[chain] $(date +%H:%M:%S) full mix done -> stage1 coord preadapt"

CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True \
    $PY scripts/run_coord_preadapt.py \
    --out-dir runs/coord_preadapt --steps 6000 || { echo "[chain] ABORT stage1"; exit 1; }
echo "[chain] $(date +%H:%M:%S) stage1 done -> stage2 LoRA mix finetune"

PYTORCH_ALLOC_CONF=expandable_segments:True \
    $TR --nproc_per_node=4 scripts/run_pcq_finetune.py \
    --preset paper --pretrained runs/coord_preadapt/best.pt \
    --cache-dir data/pcq_cache_mix --out-dir runs/pcq_lora_mix_coord \
    --set-train batch_size=128 --set-train total_steps=20000 \
    --set-train amp=bf16 --set-train eval_every=500 --num-workers 8 \
    || { echo "[chain] ABORT stage2"; exit 1; }
echo "[chain] $(date +%H:%M:%S) all done"
