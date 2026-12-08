#!/bin/bash
# Chain: extend 8-layer gap-only(RDKit8) pretrain 20k -> 40k (resume from last.pt)
#   stage0  backup 20k artifacts (once): last_20k.pt / best_20k.pt / final_metrics_20k.json
#   stage1  pretrain --resume, total_steps=40000, watchdog loop
#           NOTE: early_stop disabled (patience=0) on purpose -- the lr re-plan
#           jumps lr back to ~1.6e-4 at step 20000, val regresses first and a
#           patience=5 window (2500 steps) may be too short to re-beat 0.0747.
#   stage2  export EMA from best.pt -> ema_best40k.pt + zero-shot PCQ valid, STOP.
#           No LoRA stage (user decides separately).
# Usage: tmux new-session -d -s r8gapL8_40k 'bash scripts/chain_rdkit8_gaponly_L8_40k.sh'
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
TR=~/yangsensen/venvs/demol/bin/torchrun
LOG=runs/chain_rdkit8_gaponly_L8_40k.log
CACHE=data/qm9_m3d_rdkit8_full
PRE=runs/pretrain_rdkit8_gaponly_L8
PRE_LOG=runs/pretrain_rdkit8_gaponly_L8_40k.log
PORT_PRE=${PORT_PRE:-29563}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) L8-40k extend chain start" >> "$LOG"

# ---- stage0: backup 20k artifacts (once) ----
if [ ! -f "$PRE/last_20k.pt" ]; then
  cp "$PRE/last.pt" "$PRE/last_20k.pt"
  cp "$PRE/best.pt" "$PRE/best_20k.pt"
  mv "$PRE/final_metrics.json" "$PRE/final_metrics_20k.json"
  echo "[chain] $(date +%F_%H:%M) stage0: 20k artifacts backed up (last_20k.pt best_20k.pt final_metrics_20k.json)" >> "$LOG"
fi

# ---- stage1: resume pretrain to 40k with watchdog ----
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: pretrain(resume->40k, patience=0) start" >> "$LOG"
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
  echo "[chain] $(date +%F_%H:%M) pretrain launch --resume $PRE/last.pt" >> "$LOG"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $TR --nproc_per_node=4 --master_port="$PORT_PRE" \
    scripts/run_pretrain.py --preset paper --targets gap \
    --cache-dir "$CACHE" --out-dir "$PRE" \
    --set-model n_layers=8 \
    --set-train batch_size=128 \
    --set-train accum_steps=2 \
    --set-train total_steps=40000 \
    --set-train warmup_steps=2000 \
    --set-train amp=bf16 \
    --set-train num_workers=20 \
    --set-train eval_every=500 \
    --set-train save_every=1000 \
    --set-train log_every=200 \
    --set-train lr=3e-4 \
    --set-train early_stop_patience=0 \
    --resume "$PRE/last.pt" >> "$PRE_LOG" 2>&1
  sleep 15
done

# ---- stage2: export EMA from best.pt + zero-shot PCQ valid, then STOP ----
$PY scripts/export_ema_from_ckpt.py --ckpt "$PRE/best.pt" --out "$PRE/ema_best40k.pt" >> "$LOG" 2>&1
echo "[chain] $(date +%F_%H:%M) ema exported from best.pt -> ema_best40k.pt" >> "$LOG"
echo "[chain] $(date +%F_%H:%M) stage2: zero-shot PCQ valid eval" >> "$LOG"
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_pcq_zeroshot.py \
  --pretrained "$PRE/ema_best40k.pt" \
  --cache-dir data/pcq_cache_v2 --split val --batch-size 256 >> "$LOG" 2>&1
echo "[chain] $(date +%F_%H:%M) zero-shot eval end, chain done (no LoRA)" >> "$LOG"
