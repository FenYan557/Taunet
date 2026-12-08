#!/bin/bash
# Chain: mix55 pretrain (QM9+M3D, DFT:RDKit = 1:1 paired sampling)
#   stage0  build interleaved paired cache (CPU numpy, ~0.5h)
#   stage1  pretrain 100k steps, config identical to runs/pretrain_qm9_m3d
#           (watchdog loop with resume, like watch_pretrain_m3d.sh)
#   stage2  export EMA + zero-shot PCQ valid eval (compare: DFT 263.7 / RDKit8 224.5)
#   stage3  mix LoRA 132k finetune (compare: 133.7) with watchdog
# Usage: tmux new-session -d -s mix55 'bash scripts/chain_pretrain_mix55.sh'
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
TR=~/yangsensen/venvs/demol/bin/torchrun
LOG=runs/chain_pretrain_mix55.log
CACHE=data/qm9_m3d_mix55_cache
PRE=runs/pretrain_qm9_m3d_mix55
PRE_LOG=runs/pretrain_qm9_m3d_mix55.log
LORA_OUT=runs/pcq_lora_mix55_mix
LORA_LOG=runs/pcq_lora_mix55_mix.log
PORT_PRE=${PORT_PRE:-29521}
PORT_LORA=${PORT_LORA:-29522}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) mix55 chain start" >> "$LOG"

# ---- stage0: build paired cache ----
if [ -f "$CACHE/paired.json" ]; then
  echo "[chain] $(date +%F_%H:%M) stage0 skip: cache exists" >> "$LOG"
else
  echo "[chain] $(date +%F_%H:%M) stage0: build paired mix55 cache" >> "$LOG"
  $PY scripts/build_mix55_cache.py \
      --dft-cache data/qm9_m3d_cache \
      --rdkit-cache data/qm9_m3d_rdkit8_cache \
      --out "$CACHE" --confs-per-mol 8 >> "$LOG" 2>&1 \
      || { echo "[chain] ABORT stage0" >> "$LOG"; exit 1; }
fi

# ---- stage1: pretrain with watchdog ----
FAILS=0
LAST_OFF=$(stat -c %s "$PRE_LOG" 2>/dev/null || echo 0)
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
  LAST_OFF=$(stat -c %s "$PRE_LOG" 2>/dev/null || echo 0)
  echo "[chain] $(date +%F_%H:%M) pretrain launch ${CKPT:-(from scratch)}" >> "$LOG"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $TR --nproc_per_node=4 --master_port="$PORT_PRE" \
    scripts/run_pretrain.py --preset paper \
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
LAST_OFF=$(stat -c %s "$LORA_LOG" 2>/dev/null || echo 0)
echo "[chain] $(date +%F_%H:%M) stage3: mix LoRA 132k watchdog start port=$PORT_LORA" >> "$LOG"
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
  LAST_OFF=$(stat -c %s "$LORA_LOG" 2>/dev/null || echo 0)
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
echo "[chain] $(date +%F_%H:%M) mix55 chain all done" >> "$LOG"
