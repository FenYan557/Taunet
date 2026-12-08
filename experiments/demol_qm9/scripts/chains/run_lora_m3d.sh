#!/bin/bash
# LoRA on DFT chemberta2 subset (pcq_cache_v2) with QM9+M3D pretrained weights.
# Recipe identical to runs/pcq_lora_r2 except --pretrained and --out-dir.
cd ~/yangsensen/chem-lora/demol_qm9
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
~/yangsensen/venvs/demol/bin/torchrun --nproc_per_node=4 --master_port=29512 \
  scripts/run_pcq_finetune.py --preset paper \
  --pretrained runs/pretrain_qm9_m3d/ema_model.pt \
  --cache-dir data/pcq_cache_v2 --out-dir runs/pcq_lora_m3d \
  --set-train batch_size=224 --set-train total_steps=6000 \
  --set-train warmup_steps=1000 --set-train lr=5e-4 \
  --set-train amp=bf16 --set-train eval_every=250 --set-train save_every=2000 \
  --num-workers 8 >> runs/pcq_lora_m3d.log 2>&1
