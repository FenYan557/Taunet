#!/bin/bash
# SFT 看门狗：进程死掉自动续跑，连续 OOM 自动降 batch。
# 用法: tmux new-session -d -s sftdog 'bash scripts/watch_sft.sh'
cd ~/yangsensen/chem-lora/demol_qm9
LOG=runs/pcq_sft_mix.log

BATCH=128
while true; do
  if pgrep -f 'run_pcq_finetun[e]' > /dev/null; then
    sleep 60
    continue
  fi

  # 进程不在：判断是练完了还是挂了
  if grep -q "training finished" "$LOG" 2>/dev/null; then
    echo "[dog] $(date +%H:%M) 训练正常完成，看门狗退出"
    break
  fi

  CKPT=""
  [ -f runs/pcq_sft_mix/last.pt ] && CKPT="--resume runs/pcq_sft_mix/last.pt"

  # 上次日志尾部有 OOM 且不是第一次重启 -> 降 batch
  if tail -50 "$LOG" 2>/dev/null | grep -q "OutOfMemoryError"; then
    if [ "$BATCH" -gt 64 ]; then
      BATCH=96
    elif [ "$BATCH" -gt 48 ]; then
      BATCH=64
    else
      BATCH=48
    fi
    echo "[dog] $(date +%H:%M) 检测到 OOM，batch 降为 $BATCH 续跑"
  else
    echo "[dog] $(date +%H:%M) 进程消失，按 batch=$BATCH 续跑 ${CKPT:-(从头)}"
  fi

  PYTORCH_ALLOC_CONF=expandable_segments:True \
  ~/yangsensen/venvs/demol/bin/torchrun --nproc_per_node=4 --master_port=29507 \
    scripts/run_pcq_finetune.py --preset paper --no-lora \
    --pretrained runs/pretrain_paper/ema_model.pt \
    --cache-dir data/pcq_cache_mix --out-dir runs/pcq_sft_mix \
    --set-train batch_size=$BATCH --set-train total_steps=10000 \
    --set-train lr=5e-5 --set-train amp=bf16 --set-train eval_every=500 \
    --set-train save_every=500 \
    $CKPT \
    --num-workers 8 >> "$LOG" 2>&1
  sleep 10
done
