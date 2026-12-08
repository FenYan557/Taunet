#!/bin/bash
# Torsion-correction chain:
#   0) build torsion labels (CPU heavy, ~1h) if missing
#   1) stage-1 supervised TorsionGNN on GPU0 (early-stop, runs alongside scratch)
#   2) wait for gsup_lora_scratch (pid 17506) to finish, then stage-2 coupling
# Watchdog: alert_bridge polls runs/*.log -> runs/torsion_chain.log
set -u
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python
LOG=runs/torsion_chain.log
SCRATCH_PID=${1:-17506}

echo "[chain] start $(date)" >> "$LOG"

if [ ! -f data/pcq/pairs132k_torsion.npz ]; then
  echo "[chain] phase0: build torsion labels $(date)" >> "$LOG"
  $PY scripts/build_torsion_labels.py \
    --jsonl data/pcq/pairs132k.jsonl.gz \
    --subset-csv data/pcq/chemberta2_train_subset_140k.csv \
    --sdf data/pcq/pcqm4m-v2-train.sdf \
    --cache-dir data/pcq_cache_pairs132k \
    --sidecar data/pcq/pairs132k_dftpos.npz \
    --out data/pcq/pairs132k_torsion.npz \
    --workers 48 >> "$LOG" 2>&1
  echo "[chain] phase0 exit=$? $(date)" >> "$LOG"
else
  echo "[chain] labels exist, skip phase0" >> "$LOG"
fi

if [ -f data/pcq/pairs132k_torsion.npz ]; then
  echo "[chain] phase1: supervised TorsionGNN on GPU0 $(date)" >> "$LOG"
  CUDA_VISIBLE_DEVICES=0 $PY scripts/run_torsion_sup.py \
    --cache-dir data/pcq_cache_pairs132k \
    --labels data/pcq/pairs132k_torsion.npz \
    --out-dir runs/torsion_sup >> "$LOG" 2>&1
  echo "[chain] phase1 exit=$? $(date)" >> "$LOG"

  echo "[chain] waiting for scratch pid=$SCRATCH_PID ..." >> "$LOG"
  while kill -0 "$SCRATCH_PID" 2>/dev/null; do sleep 120; done
  echo "[chain] scratch done, phase2: coupling on GPU1 $(date)" >> "$LOG"

  CKPT=runs/gsup_lora_scratch/best.pt
  [ -f "$CKPT" ] || CKPT=runs/pcq_lora_mix_m3d/best.pt
  CUDA_VISIBLE_DEVICES=1 $PY scripts/run_torsion_couple.py \
    --ckpt "$CKPT" \
    --torsion-init runs/torsion_sup/best.pt \
    --cache-dir data/pcq_cache_pairs132k \
    --labels data/pcq/pairs132k_torsion.npz \
    --out-dir runs/torsion_couple >> "$LOG" 2>&1
  echo "[chain] phase2 exit=$? $(date)" >> "$LOG"
else
  echo "[chain] ABORT: labels missing, nothing to run" >> "$LOG"
fi
echo "[chain] all done $(date)" >> "$LOG"
