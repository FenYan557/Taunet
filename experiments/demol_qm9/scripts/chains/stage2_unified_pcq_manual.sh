#!/bin/bash
# 手动 stage2：stage1 在 ~11.6k 步提前停（val 自 8.5k 起走平 300-308 meV，
# 12-03 深夜用户拍板："不如停了做 stage2"）。
# 读数 = 当前 last.pt（EMA，step ~11000 存档点）：
#   ① rounds=3（门控主读数）② rounds=0（T0 消融臂）
# 与 chain_unified_gate20k_pcq.sh 的 stage2 命令逐项一致，仅跳过 stage1。
# 注意门控口径变化：对照仍读 last.pt/EMA；best.pt 是旧 val 口径遗留，不用。
#
# Usage: tmux new-session -d -s unified_eval 'bash scripts/chains/stage2_unified_pcq_manual.sh'
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
LOG=runs/chain_unified_gate20k_pcq.log
OUT=runs/unified_L8_pcq_gate20k

: >> "$LOG"
echo "[manual] $(date +%F_%H:%M) stage1 early-stopped by user at ~11.6k; manual stage2 on $OUT/last.pt" >> "$LOG"

echo "[manual] $(date +%F_%H:%M) stage2: unified-pcq zero-shot PCQ valid (rounds=3)" >> "$LOG"
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_pcq_zeroshot_unified.py \
  --ckpt "$OUT/last.pt" \
  --cache-dir data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
  --split val --batch-size 128 --rounds 3 >> "$LOG" 2>&1
echo "[manual] $(date +%F_%H:%M) stage2b: T0 ablation (rounds=0)" >> "$LOG"
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_pcq_zeroshot_unified.py \
  --ckpt "$OUT/last.pt" \
  --cache-dir data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
  --split val --batch-size 128 --rounds 0 >> "$LOG" 2>&1
echo "[manual] $(date +%F_%H:%M) manual stage2 all done" >> "$LOG"
