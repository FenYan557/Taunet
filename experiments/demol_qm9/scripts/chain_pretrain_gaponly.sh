#!/bin/bash
# Chain: gap-only pretrain (remedy for targets=all multi-task prop head).
# Same QM9+M3D DFT cache, same config as pretrain_qm9_m3d, only --targets gap.
# Question: does the multi-task prop head help or hurt gap learning?
#   stage1  pretrain 100k steps (watchdog loop with resume)
#   stage2  export EMA + zero-shot PCQ valid eval
#   stage3  mix LoRA 132k finetune
# Usage: tmux new-session -d -s gaponly 'bash scripts/chain_pretrain_gaponly.sh'
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
TR=~/yangsensen/venvs/demol/bin/torchrun
LOG=runs/chain_pretrain_gaponly.log
CACHE=data/qm9_m3d_cache
PRE=runs/pretrain_qm9_m3d_gaponly
PRE_LOG=runs/pretrain_qm9_m3d_gaponly.log
LORA_OUT=runs/pcq_lora_gaponly_mix
LORA_LOG=runs/pcq_lora_gaponly_mix.log
PORT_PRE=${PORT_PRE:-29541}
PORT_LORA=${PORT_LORA:-29542}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) gaponly chain start (targets=gap, DFT cache)" >> "$LOG"

# ---- stage1: pretrain with watchdog ----
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: pretrain watchdog start port=$PORT_PRE" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT_PRE}" > /dev/null; then
    FAILS=0
    sleep 120
    continue
  fi
  if [ -f "$PRE/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) pretrain finished" >> "$LOG"
    break
  fi
  echo "[chain] $(date +%F_%H:%M) pretrain dead, restarting" >> "$LOG"
  FAILS=$((FAILS + 1))
  if [ "$FAILS" -gt "$MAX_FAILS" ]; then
    echo "[chain] $(date +%F_%H:%M) $FAILS consecutive failures, ABORT" >> "$LOG"
    exit 1
  fi
  CKPT=""
  [ -f "$PRE/last.pt" ] && CKPT="--resume $PRE/last.pt"
  echo "[chain] $(date +%F_%H:%M) pretrain launch ${CKPT:-(from scratch)}" >> "$LOG"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $TR --nproc_per_node=4 --master_port="$PORT_PRE" \
    scripts/run_pretrain.py --preset paper --targets gap \
    --cache-dir "$CACHE" --out-dir "$PRE" \
    --set-train batch_size=64 \
    --set-train accum_steps=4 \
    --set-train total_steps=100000 \
    --set-train warmup_steps=10000 \
    --set-train amp=bf16 \
    --set-train num_workers=12 \
    --set-train eval_every=5000 \
    --set-train save_every=2500 \
    --set-train log_every=200 \
    --set-train lr=3e-4 \
    $CKPT >> "$PRE_LOG" 2>&1
  sleep 15
done

# ---- stage2: export EMA + zero-shot PCQ valid ----
if [ ! -f "$PRE/ema_model.pt" ]; then
  $PY scripts/export_ema_from_ckpt.py --ckpt "$PRE/last.pt" --out "$PRE/ema_model.pt" >> "$LOG" 2>&1
  echo "[chain] $(date +%F_%H:%M) ema exported" >> "$LOG"
fi
echo "[chain] $(date +%F_%H:%M) stage2: zero-shot PCQ valid eval" >> "$LOG"
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_pcq_zeroshot.py \
  --pretrained "$PRE/ema_model.pt" \
  --cache-dir data/pcq_cache_v2 --split val --batch-size 256 >> "$LOG" 2>&1
echo "[chain] $(date +%F_%H:%M) zero-shot eval end" >> "$LOG"

# ---- stage3: mix LoRA 132k finetune with watchdog ----
FAILS=0
BATCH=128
echo "[chain] $(date +%F_%H:%M) stage3: mix LoRA 132k watchdog start" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT_LORA}" > /dev/null; then
    FAILS=0
    sleep 120
    continue
  fi
  if [ -f "$LORA_OUT/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) lora finished, all done" >> "$LOG"
    break
  fi
  echo "[chain] $(date +%F_%H:%M) lora dead, restarting batch=$BATCH" >> "$LOG"
  FAILS=$((FAILS + 1))
  if [ "$FAILS" -gt "$MAX_FAILS" ]; then
    echo "[chain] $(date +%F_%H:%M) $FAILS consecutive failures, ABORT" >> "$LOG"
    exit 1
  fi
  CKPT=""
  [ -f "$LORA_OUT/last.pt" ] && CKPT="--resume $LORA_OUT/last.pt"
  echo "[chain] $(date +%F_%H:%M) lora launch ${CKPT:-(from scratch)}" >> "$LOG"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $TR --nproc_per_node=4 --master_port="$PORT_LORA" \
    scripts/run_pcq_finetune.py --preset paper \
    --pretrained "$PRE/ema_model.pt" \
    --cache-dir data/pcq_cache_mix --out-dir "$LORA_OUT" \
    --set-train batch_size=$BATCH \
    --set-train total_steps=20000 \
    --set-train warmup_steps=1000 \
    --set-train lr=5e-4 \
    --set-train amp=bf16 \
    --set-train eval_every=500 \
    --set-train save_every=500 \
    --num-workers 8 \
    $CKPT >> "$LORA_LOG" 2>&1
  sleep 15
done
echo "[chain] $(date +%F_%H:%M) gaponly chain all done" >> "$LOG"
