#!/bin/bash
# 看门狗：等 train_log 出现目标 step 的 val 行后，等检查点落盘再停训练。
# 用法: bash scripts/stop_at_step.sh <run_dir> <step> <tmux_session>
RUN_DIR=$1
TARGET=$2
SESSION=$3
while true; do
  if grep -a "step ${TARGET}]" "$RUN_DIR/train_log.txt" 2>/dev/null | grep -q "val loss"; then
    sleep 120   # 等 last.pt / best.pt 写完
    tmux kill-session -t "$SESSION" 2>/dev/null
    pkill -f run_pcq_finetune
    echo "stopped at $(date)" > "$RUN_DIR/watchdog_stopped.txt"
    break
  fi
  sleep 30
done
