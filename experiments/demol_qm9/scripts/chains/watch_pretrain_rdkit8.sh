#!/bin/bash
# 纯 RDKit 构象预训练看门狗：进程死自动从 last.pt 续跑；OOM 自动降 batch
# （同时加倍梯度累积，保证有效 batch 不变）；连续失败超上限就放弃。
#
# 用法: tmux new-session -d -s rdk8dog 'bash scripts/watch_pretrain_rdkit8.sh'
# 可用环境变量覆盖: BATCH / ACCUM / WORKERS / PORT / MAX_FAILS / STEPS
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1

LOG=runs/pretrain_qm9_m3d_rdkit8.log
OUT=runs/pretrain_qm9_m3d_rdkit8
CACHE=data/qm9_m3d_rdkit8_cache
PORT=${PORT:-29513}
BATCH=${BATCH:-64}
ACCUM=${ACCUM:-4}
WORKERS=${WORKERS:-12}
STEPS=${STEPS:-100000}
MAX_FAILS=${MAX_FAILS:-6}
FAILS=0
mkdir -p "$OUT" runs
: >> "$LOG"
LAST_OFF=$(stat -c %s "$LOG" 2>/dev/null || echo 0)

echo "[dog] $(date +%F_%H:%M) watchdog start batch=$BATCH accum=$ACCUM steps=$STEPS port=$PORT" >> "$LOG"

while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 60
    continue
  fi

  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[dog] $(date +%F_%H:%M) pretrain finished, watchdog exit" >> "$LOG"
    break
  fi

  SEG=$(tail -c +$((LAST_OFF + 1)) "$LOG" 2>/dev/null)
  if printf '%s' "$SEG" | grep -q "OutOfMemoryError"; then
    if [ "$BATCH" -gt 8 ]; then
      BATCH=$((BATCH / 2))
      ACCUM=$((ACCUM * 2))
    fi
    echo "[dog] $(date +%F_%H:%M) OOM detected -> batch=$BATCH accum=$ACCUM" >> "$LOG"
  else
    echo "[dog] $(date +%F_%H:%M) process dead (no OOM), batch=$BATCH accum=$ACCUM" >> "$LOG"
  fi

  FAILS=$((FAILS + 1))
  if [ "$FAILS" -gt "$MAX_FAILS" ]; then
    echo "[dog] $(date +%F_%H:%M) $FAILS consecutive failures, give up" >> "$LOG"
    break
  fi

  CKPT=""
  [ -f "$OUT/last.pt" ] && CKPT="--resume $OUT/last.pt"
  LAST_OFF=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
  echo "[dog] $(date +%F_%H:%M) launch ${CKPT:-(from scratch)}" >> "$LOG"

  PYTORCH_ALLOC_CONF=expandable_segments:True \
  ~/yangsensen/venvs/demol/bin/torchrun --nproc_per_node=4 --master_port="$PORT" \
    scripts/run_pretrain.py --preset paper --scale local \
    --cache-dir "$CACHE" --out-dir "$OUT" \
    --set-train batch_size=$BATCH \
    --set-train accum_steps=$ACCUM \
    --set-train total_steps=$STEPS \
    --set-train warmup_steps=10000 \
    --set-train amp=bf16 \
    --set-train num_workers=$WORKERS \
    --set-train eval_every=5000 \
    --set-train save_every=2500 \
    --set-train log_every=200 \
    --set-train lr=3e-4 \
    $CKPT >> "$LOG" 2>&1
  sleep 15
done
