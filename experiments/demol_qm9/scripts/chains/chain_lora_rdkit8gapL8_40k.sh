#!/bin/bash
# Chain: pure-RDKit LoRA 132k on the 8-layer gap-only(RDKit8) 40k backbone.
#   stage0  wait for upstream chain_rdkit8_gaponly_L8_40k.sh to finish
#           (marker "chain done" in its log + ema_best40k.pt exists)
#   stage1  pure-RDKit LoRA 132k with watchdog (same config as the 12-layer
#           control chain: 20k steps, lr 5e-4, batch 128 x 4 GPUs)
#   NOTE: --set-model n_layers=8 is REQUIRED (run_pcq_finetune defaults to the
#   12-layer paper preset; the 2026-12-01 incident silently loaded the 8L
#   backbone into a 12L model). A shape guard in run_pcq_finetune.py now also
#   auto-syncs from the backbone config.json, but keep this explicit.
# Usage: tmux new-session -d -s r8loraL8_40k 'bash scripts/chain_lora_rdkit8gapL8_40k.sh'
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
TR=~/yangsensen/venvs/demol/bin/torchrun
LOG=runs/chain_lora_rdkit8gapL8_40k.log
PRE=runs/pretrain_rdkit8_gaponly_L8
UPSTREAM_LOG=runs/chain_rdkit8_gaponly_L8_40k.log
LORA_OUT=runs/pcq_lora_rdkit8gapL8_40k_rdkit
LORA_LOG=runs/pcq_lora_rdkit8gapL8_40k_rdkit.log
PORT_LORA=${PORT_LORA:-29564}
MAX_FAILS=6
BATCH=128

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) L8-40k lora chain start, waiting for upstream" >> "$LOG"

# ---- stage0: wait for upstream 40k chain to finish ----
while true; do
  if grep -q "chain done" "$UPSTREAM_LOG" 2>/dev/null; then
    break
  fi
  sleep 120
done
if [ ! -f "$PRE/ema_best40k.pt" ]; then
  echo "[chain] $(date +%F_%H:%M) ABORT: $PRE/ema_best40k.pt missing" >> "$LOG"
  exit 1
fi
echo "[chain] $(date +%F_%H:%M) upstream done, ema_best40k.pt ready" >> "$LOG"

# ---- stage1: pure-RDKit LoRA 132k with watchdog ----
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: pure-rdkit LoRA 132k watchdog start" >> "$LOG"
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
    --pretrained "$PRE/ema_best40k.pt" \
    --set-model n_layers=8 \
    --cache-dir data/pcq_cache_rdkit --out-dir "$LORA_OUT" \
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
echo "[chain] $(date +%F_%H:%M) lora chain all done" >> "$LOG"
