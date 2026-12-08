#!/bin/bash
# Chain: pure-RDKit + pure-gap pretrain (20k steps, early stop patience=5),
# val/test ALSO RDKit conformers (protocol-consistent val).
#   stage0  build RDKit val/test caches (1 conf per molecule) + merge full cache
#   stage1  pretrain --targets gap, 20k steps (watchdog loop with resume)
#   stage2  export EMA + zero-shot PCQ valid eval
#   stage3  pure-RDKit LoRA 132k finetune (compare: RDKit8-multitask 164.5)
# Usage: tmux new-session -d -s r8gap 'bash scripts/chain_rdkit8_gaponly.sh'
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
TR=~/yangsensen/venvs/demol/bin/torchrun
LOG=runs/chain_rdkit8_gaponly_L8.log
CACHE=data/qm9_m3d_rdkit8_full
PRE=runs/pretrain_rdkit8_gaponly_L8
PRE_LOG=runs/pretrain_rdkit8_gaponly_L8.log
LORA_OUT=runs/pcq_lora_rdkit8gapL8_rdkit
LORA_LOG=runs/pcq_lora_rdkit8gapL8_rdkit.log
PORT_PRE=${PORT_PRE:-29561}
PORT_LORA=${PORT_LORA:-29562}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) rdkit8-gaponly chain start" >> "$LOG"

# ---- stage0: RDKit val/test + merged cache ----
if [ -f "$CACHE/split.npy" ]; then
  echo "[chain] $(date +%F_%H:%M) stage0 skip: cache exists" >> "$LOG"
else
  echo "[chain] $(date +%F_%H:%M) stage0a: RDKit conformers for val split" >> "$LOG"
  $PY scripts/build_rdkit8_cache.py --src-cache data/qm9_m3d_cache \
      --split-id 1 --out data/qm9_rdkit_val_cache --n-confs 1 --workers 48 >> "$LOG" 2>&1 \
      || { echo "[chain] ABORT stage0a" >> "$LOG"; exit 1; }
  echo "[chain] $(date +%F_%H:%M) stage0b: RDKit conformers for test split" >> "$LOG"
  $PY scripts/build_rdkit8_cache.py --src-cache data/qm9_m3d_cache \
      --split-id 2 --out data/qm9_rdkit_test_cache --n-confs 1 --workers 48 >> "$LOG" 2>&1 \
      || { echo "[chain] ABORT stage0b"; exit 1; }
  # relabel split ids: val cache -> 1, test cache -> 2
  $PY - <<'EOF'
import numpy as np
for path, sid in [("data/qm9_rdkit_val_cache", 1), ("data/qm9_rdkit_test_cache", 2)]:
    sp = np.load(f"{path}/split.npy")
    sp[:] = sid
    np.save(f"{path}/split.npy", sp)
    print(f"relabel {path} -> {sid}, rows={len(sp)}")
EOF
  echo "[chain] $(date +%F_%H:%M) stage0c: merge full rdkit cache" >> "$LOG"
  $PY scripts/merge_caches_any.py \
      --sources data/qm9_m3d_rdkit8_cache:0 data/qm9_rdkit_val_cache:1 data/qm9_rdkit_test_cache:2 \
      --out "$CACHE" >> "$LOG" 2>&1 \
      || { echo "[chain] ABORT stage0c" >> "$LOG"; exit 1; }
fi

# ---- stage1: pretrain 20k with watchdog + early stop ----
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: pretrain(targets=gap, 20k, patience=5) start" >> "$LOG"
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

# ---- stage2: export EMA from best.pt + zero-shot PCQ valid ----
# 注意：run_pretrain 结束时导出的 ema_model.pt 是终点 EMA（早停场景下已被
# 后期过拟合污染），这里统一从 best.pt 导出。
$PY scripts/export_ema_from_ckpt.py --ckpt "$PRE/best.pt" --out "$PRE/ema_best.pt" >> "$LOG" 2>&1
echo "[chain] $(date +%F_%H:%M) ema exported from best.pt" >> "$LOG"
echo "[chain] $(date +%F_%H:%M) stage2: zero-shot PCQ valid eval" >> "$LOG"
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_pcq_zeroshot.py \
  --pretrained "$PRE/ema_best.pt" \
  --cache-dir data/pcq_cache_v2 --split val --batch-size 256 >> "$LOG" 2>&1
echo "[chain] $(date +%F_%H:%M) zero-shot eval end" >> "$LOG"

# ---- stage3: pure-RDKit LoRA 132k with watchdog ----
FAILS=0
BATCH=128
echo "[chain] $(date +%F_%H:%M) stage3: pure-rdkit LoRA 132k watchdog start" >> "$LOG"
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
    --pretrained "$PRE/ema_best.pt" \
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
echo "[chain] $(date +%F_%H:%M) rdkit8-gaponly chain all done" >> "$LOG"
