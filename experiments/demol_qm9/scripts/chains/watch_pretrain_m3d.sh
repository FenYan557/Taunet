#!/bin/bash
# QM9+M3D 合并预训练看门狗：进程死掉自动从 last.pt 续跑，OOM 自动把 batch 减半
# （同时把梯度累积翻倍，等效 batch 不变），连续失败到上限就放弃。
#
# 用法: tmux new-session -d -s m3dog 'bash scripts/watch_pretrain_m3d.sh'
# 环境变量可覆盖: BATCH / ACCUM / WORKERS / PORT / MAX_FAILS / STEPS
#
# 为什么默认 batch=64 accum=4：M3D 子集最大分子 72 原子（QM9 只有 29），而 DeMol
# 的结构偏置是 O(N^2)，实测 batch 256 直接 OOM、batch 128 峰值 35GB。
# 64*4 = 256/卡，全局 1024，与 QM9 基线 runs/pretrain_paper 完全一致。
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1

LOG=runs/pretrain_qm9_m3d.log
OUT=runs/pretrain_qm9_m3d
CACHE=data/qm9_m3d_cache
PORT=${PORT:-29511}
BATCH=${BATCH:-64}
ACCUM=${ACCUM:-4}
WORKERS=${WORKERS:-12}
STEPS=${STEPS:-100000}
MAX_FAILS=${MAX_FAILS:-6}
FAILS=0
mkdir -p "$OUT" runs
: >> "$LOG"
# 只看"本次启动之后"新增的日志，避免上一轮的 OOM 报文被反复误判
LAST_OFF=$(stat -c %s "$LOG" 2>/dev/null || echo 0)

echo "[dog] $(date +%F_%H:%M) 看门狗启动 batch=$BATCH accum=$ACCUM steps=$STEPS port=$PORT" >> "$LOG"

while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 60
    continue
  fi

  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[dog] $(date +%F_%H:%M) 预训练正常完成，看门狗退出" >> "$LOG"
    break
  fi

  SEG=$(tail -c +$((LAST_OFF + 1)) "$LOG" 2>/dev/null)
  if printf '%s' "$SEG" | grep -q "OutOfMemoryError"; then
    if [ "$BATCH" -gt 8 ]; then
      BATCH=$((BATCH / 2))
      ACCUM=$((ACCUM * 2))
    fi
    echo "[dog] $(date +%F_%H:%M) 检测到 OOM，改为 batch=$BATCH accum=$ACCUM 续跑" >> "$LOG"
  else
    echo "[dog] $(date +%F_%H:%M) 进程消失，按 batch=$BATCH accum=$ACCUM 续跑" >> "$LOG"
  fi

  FAILS=$((FAILS + 1))
  if [ "$FAILS" -gt "$MAX_FAILS" ]; then
    echo "[dog] $(date +%F_%H:%M) 连续 $FAILS 次失败，放弃自动续跑（需人工介入）" >> "$LOG"
    break
  fi

  CKPT=""
  [ -f "$OUT/last.pt" ] && CKPT="--resume $OUT/last.pt"
  LAST_OFF=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
  echo "[dog] $(date +%F_%H:%M) launch ${CKPT:-(从头)}" >> "$LOG"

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
