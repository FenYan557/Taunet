#!/bin/bash
# Watchdog for LoRA-DFT finetune from QM9+M3D pretrain (runs/pcq_lora_m3d).
# Relaunches with --resume on crash; lowers batch on OOM; exits when done.
cd ~/yangsensen/chem-lora/demol_qm9
LOG=runs/pcq_lora_m3d.log
BATCH=224
FAILS=0
while true; do
  if grep -q "training finished" "$LOG" 2>/dev/null; then
    echo "[dog] $(date +%H:%M) training finished, watchdog exits" >> "$LOG"
    break
  fi
  if pgrep -f "torchru[n].*29512" > /dev/null; then
    sleep 60
    continue
  fi
  CKPT=""
  [ -f runs/pcq_lora_m3d/last.pt ] && CKPT="--resume runs/pcq_lora_m3d/last.pt"
  if tail -50 "$LOG" 2>/dev/null | grep -q "OutOfMemoryError"; then
    if [ "$BATCH" -gt 128 ]; then BATCH=128; else BATCH=96; fi
    echo "[dog] $(date +%H:%M) OOM detected, batch -> $BATCH" >> "$LOG"
  else
    FAILS=$((FAILS+1))
    echo "[dog] $(date +%H:%M) process gone, relaunch batch=$BATCH ${CKPT:-(scratch)} (fail=$FAILS)" >> "$LOG"
  fi
  if [ "$FAILS" -ge 6 ]; then
    echo "[dog] $(date +%H:%M) too many failures, giving up" >> "$LOG"
    break
  fi
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  ~/yangsensen/venvs/demol/bin/torchrun --nproc_per_node=4 --master_port=29512 \
    scripts/run_pcq_finetune.py --preset paper \
    --pretrained runs/pretrain_qm9_m3d/ema_model.pt \
    --cache-dir data/pcq_cache_v2 --out-dir runs/pcq_lora_m3d \
    --set-train batch_size=$BATCH --set-train total_steps=6000 \
    --set-train warmup_steps=1000 --set-train lr=5e-4 \
    --set-train amp=bf16 --set-train eval_every=250 --set-train save_every=2000 \
    --num-workers 8 $CKPT >> "$LOG" 2>&1
  sleep 10
done
