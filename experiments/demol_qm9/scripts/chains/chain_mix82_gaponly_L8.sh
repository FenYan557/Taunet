#!/bin/bash
# Chain: mix82 (DFT:RDKit=8:2) + pure-gap pretrain, 8-layer backbone.
# Question: does mixing DFT conformations into pretraining help under the
# paper-consistent gap-only protocol? Control = L8 pure-RDKit gap-only 20k
# (runs/pretrain_rdkit8_gaponly_L8 @20k: val 0.0747, zero-shot 307.1 meV).
#
# FULL CONFIG (explicit per red line; no hidden preset fields):
#   model : preset paper + n_layers=8  => d_atom=d_bond=768, heads=8, K=128,
#           ffn_mult=1, 123.76M params
#   data  : cache=data/qm9_m3d_mix82_full (train 246,939 mol x (4 DFT + 1 RDKit)
#           = 1,234,695 rows; val/test = RDKit 1-conf caches, same as control)
#   train : targets=gap, total_steps=20000, warmup=2000, lr=3e-4 (linear to 0),
#           batch 128/card x accum 2 x 4 GPUs = 1024, bf16, eval/500, save/1000,
#           log/200, workers=20, early_stop_patience=5 (fresh run, no lr jump)
#   stage0: build mix82 cache (CPU, safe to run while LoRA occupies GPUs)
#   stage1: wait for LoRA chain (pcq_lora_rdkit8gapL8_40k_rdkit) to finish
#   stage2: pretrain 20k with watchdog
#   stage3: export EMA from best.pt + zero-shot PCQ valid, then STOP (no LoRA)
# Usage: tmux new-session -d -s mix82gapL8 'bash scripts/chain_mix82_gaponly_L8.sh'
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
TR=~/yangsensen/venvs/demol/bin/torchrun
LOG=runs/chain_mix82_gaponly_L8.log
CACHE=data/qm9_m3d_mix82_full
PRE=runs/pretrain_mix82_gaponly_L8
PRE_LOG=runs/pretrain_mix82_gaponly_L8.log
LORA_UPSTREAM=runs/pcq_lora_rdkit8gapL8_40k_rdkit
PORT_PRE=${PORT_PRE:-29565}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) mix82-gaponly-L8 chain start" >> "$LOG"

# ---- stage0: build mix82 cache (CPU only) ----
if [ -f "$CACHE/split.npy" ]; then
  echo "[chain] $(date +%F_%H:%M) stage0 skip: cache exists" >> "$LOG"
else
  echo "[chain] $(date +%F_%H:%M) stage0: build mix82 cache (DFT:RDKit=4:1 rows)" >> "$LOG"
  $PY scripts/data/build_mix82_cache.py \
      --dft-cache data/qm9_m3d_cache \
      --rdkit-cache data/qm9_m3d_rdkit8_cache \
      --val-cache data/qm9_rdkit_val_cache \
      --test-cache data/qm9_rdkit_test_cache \
      --out "$CACHE" --dft-repeat 4 --rdkit-per-mol 1 >> "$LOG" 2>&1 \
      || { echo "[chain] ABORT stage0" >> "$LOG"; exit 1; }
fi

# ---- stage1: wait for LoRA chain to release GPUs ----
echo "[chain] $(date +%F_%H:%M) stage1: waiting for LoRA chain ($LORA_UPSTREAM)" >> "$LOG"
while true; do
  if [ -f "$LORA_UPSTREAM/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) LoRA upstream finished" >> "$LOG"
    sleep 60
    break
  fi
  sleep 120
done

# ---- stage2: pretrain 20k with watchdog + early stop ----
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage2: pretrain(mix82, gap, L8, 20k, patience=5) start" >> "$LOG"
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
  echo "[chain] $(date +%F_%H:%M) pretrain launch ${CKPT:-(from scratch)}" >> "$LOG"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $TR --nproc_per_node=4 --master_port="$PORT_PRE" \
    scripts/run_pretrain.py --preset paper --targets gap \
    --cache-dir "$CACHE" --out-dir "$PRE" \
    --set-model n_layers=8 \
    --set-train batch_size=128 \
    --set-train accum_steps=2 \
    --set-train total_steps=20000 \
    --set-train warmup_steps=2000 \
    --set-train amp=bf16 \
    --set-train num_workers=20 \
    --set-train eval_every=500 \
    --set-train save_every=1000 \
    --set-train log_every=200 \
    --set-train lr=3e-4 \
    --set-train early_stop_patience=5 \
    $CKPT >> "$PRE_LOG" 2>&1
  sleep 15
done

# ---- stage3: export EMA from best.pt + zero-shot PCQ valid, then STOP ----
$PY scripts/export_ema_from_ckpt.py --ckpt "$PRE/best.pt" --out "$PRE/ema_best.pt" >> "$LOG" 2>&1
echo "[chain] $(date +%F_%H:%M) ema exported from best.pt" >> "$LOG"
echo "[chain] $(date +%F_%H:%M) stage3: zero-shot PCQ valid eval" >> "$LOG"
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_pcq_zeroshot.py \
  --pretrained "$PRE/ema_best.pt" \
  --cache-dir data/pcq_cache_v2 --split val --batch-size 256 >> "$LOG" 2>&1
echo "[chain] $(date +%F_%H:%M) zero-shot eval end, chain done (no LoRA)" >> "$LOG"
