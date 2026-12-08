#!/bin/bash
# 通宵接力管线（纯 RDKit 预训练之后）：
#   1. 等 pretrain_qm9_m3d_rdkit8 跑完（final_metrics.json 出现）
#   2. 导出 EMA 权重（若训练脚本没自动写）
#   3. PCQ valid 零样本测评（pcq_cache_v2 val，RDKit 构象，同 583/263.7 口径）
#   4. chemberta2 子集 RDKit LoRA 微调（pcq_cache_rdkit），自带看门狗：
#      进程死自动从 last.pt 续跑，OOM 降 batch，连续失败超上限放弃
#
# 用法: tmux new-session -d -s rdk8chain 'bash scripts/chain_rdkit8_eval_lora.sh'
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
PRE=runs/pretrain_qm9_m3d_rdkit8
LOG=runs/chain_rdkit8.log
LORA_OUT=runs/pcq_lora_rdkit8
LORA_LOG=runs/pcq_lora_rdkit8.log
PORT=${PORT:-29514}
BATCH=${BATCH:-224}
MAX_FAILS=${MAX_FAILS:-6}

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) chain start, waiting for pretrain $PRE" >> "$LOG"

# ---- stage 1: wait for pretrain ----
while [ ! -f "$PRE/final_metrics.json" ]; do
  sleep 300
done
sleep 60
echo "[chain] $(date +%F_%H:%M) pretrain done" >> "$LOG"

# ---- stage 2: export EMA if needed ----
if [ ! -f "$PRE/ema_model.pt" ]; then
  $PY scripts/export_ema_from_ckpt.py --ckpt "$PRE/last.pt" --out "$PRE/ema_model.pt" >> "$LOG" 2>&1
  echo "[chain] $(date +%F_%H:%M) ema exported" >> "$LOG"
fi

# ---- stage 3: zero-shot PCQ valid ----
echo "[chain] $(date +%F_%H:%M) zero-shot PCQ valid eval start" >> "$LOG"
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_pcq_zeroshot.py \
  --pretrained "$PRE/ema_model.pt" \
  --cache-dir data/pcq_cache_v2 --split val --batch-size 256 >> "$LOG" 2>&1
echo "[chain] $(date +%F_%H:%M) zero-shot eval end" >> "$LOG"

# ---- stage 4: LoRA on RDKit subset with watchdog ----
FAILS=0
LAST_OFF=$(stat -c %s "$LORA_LOG" 2>/dev/null || echo 0)
echo "[chain] $(date +%F_%H:%M) lora watchdog start batch=$BATCH port=$PORT" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 60
    continue
  fi

  if [ -f "$LORA_OUT/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) lora finished, chain complete" >> "$LOG"
    break
  fi

  SEG=$(tail -c +$((LAST_OFF + 1)) "$LORA_LOG" 2>/dev/null)
  if printf '%s' "$SEG" | grep -q "OutOfMemoryError"; then
    if [ "$BATCH" -gt 32 ]; then
      BATCH=$((BATCH / 2))
    fi
    echo "[chain] $(date +%F_%H:%M) OOM -> batch=$BATCH" >> "$LOG"
  else
    echo "[chain] $(date +%F_%H:%M) lora dead (no OOM), batch=$BATCH" >> "$LOG"
  fi

  FAILS=$((FAILS + 1))
  if [ "$FAILS" -gt "$MAX_FAILS" ]; then
    echo "[chain] $(date +%F_%H:%M) $FAILS consecutive failures, give up" >> "$LOG"
    break
  fi

  CKPT=""
  [ -f "$LORA_OUT/last.pt" ] && CKPT="--resume $LORA_OUT/last.pt"
  LAST_OFF=$(stat -c %s "$LORA_LOG" 2>/dev/null || echo 0)
  echo "[chain] $(date +%F_%H:%M) lora launch ${CKPT:-(from scratch)}" >> "$LOG"

  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ~/yangsensen/venvs/demol/bin/torchrun --nproc_per_node=4 --master_port="$PORT" \
    scripts/run_pcq_finetune.py --preset paper \
    --pretrained "$PRE/ema_model.pt" \
    --cache-dir data/pcq_cache_rdkit --out-dir "$LORA_OUT" \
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
