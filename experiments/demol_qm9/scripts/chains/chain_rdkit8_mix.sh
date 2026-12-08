#!/bin/bash
# 插队棒：RDKit8 骨干 × mix 构象（DFT+RDKit 各一份, 264,792 条）LoRA
# 目的：检验在纯 RDKit 预训练骨干上，DFT 构象监督是否仍带信息
# 等 pcq_lora_rdkit8_random 跑完再接；带看门狗。
#
# 用法: tmux new-session -d -s rdk8mix 'bash scripts/chain_rdkit8_mix.sh'
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
WAIT_OUT=runs/pcq_lora_rdkit8_random
LOG=runs/chain_rdkit8_mix.log
LORA_OUT=runs/pcq_lora_rdkit8_mix
LORA_LOG=runs/pcq_lora_rdkit8_mix.log
PORT=${PORT:-29517}
BATCH=224
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain-mix] $(date +%F_%H:%M) start, waiting for $WAIT_OUT" >> "$LOG"

while [ ! -f "$WAIT_OUT/final_metrics.json" ]; do
  sleep 300
done
echo "[chain-mix] $(date +%F_%H:%M) random LoRA done" >> "$LOG"
cat "$WAIT_OUT/final_metrics.json" >> "$LOG" 2>/dev/null

FAILS=0
LAST_OFF=$(stat -c %s "$LORA_LOG" 2>/dev/null || echo 0)
echo "[chain-mix] $(date +%F_%H:%M) lora watchdog start batch=$BATCH port=$PORT" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 60
    continue
  fi
  if [ -f "$LORA_OUT/final_metrics.json" ]; then
    echo "[chain-mix] $(date +%F_%H:%M) lora finished" >> "$LOG"
    cat "$LORA_OUT/final_metrics.json" >> "$LOG" 2>/dev/null
    break
  fi
  SEG=$(tail -c +$((LAST_OFF + 1)) "$LORA_LOG" 2>/dev/null)
  if printf '%s' "$SEG" | grep -q "OutOfMemoryError"; then
    if [ "$BATCH" -gt 32 ]; then BATCH=$((BATCH / 2)); fi
    echo "[chain-mix] $(date +%F_%H:%M) OOM -> batch=$BATCH" >> "$LOG"
  else
    echo "[chain-mix] $(date +%F_%H:%M) lora dead (no OOM), batch=$BATCH" >> "$LOG"
  fi
  FAILS=$((FAILS + 1))
  if [ "$FAILS" -gt "$MAX_FAILS" ]; then
    echo "[chain-mix] $(date +%F_%H:%M) $FAILS consecutive failures, give up" >> "$LOG"
    break
  fi
  CKPT=""
  [ -f "$LORA_OUT/last.pt" ] && CKPT="--resume $LORA_OUT/last.pt"
  LAST_OFF=$(stat -c %s "$LORA_LOG" 2>/dev/null || echo 0)
  echo "[chain-mix] $(date +%F_%H:%M) lora launch ${CKPT:-(from scratch)}" >> "$LOG"

  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ~/yangsensen/venvs/demol/bin/torchrun --nproc_per_node=4 --master_port="$PORT" \
    scripts/run_pcq_finetune.py --preset paper \
    --pretrained runs/pretrain_qm9_m3d_rdkit8/ema_model.pt \
    --cache-dir data/pcq_cache_mix --out-dir "$LORA_OUT" \
    --set-train batch_size=$BATCH \
    --set-train total_steps=6000 \
    --set-train warmup_steps=1000 \
    --set-train lr=5e-4 \
    --set-train amp=bf16 \
    --set-train eval_every=250 \
    --set-train save_every=500 \
    --num-workers 8 \
    $CKPT >> "$LORA_LOG" 2>&1
  sleep 15
done
