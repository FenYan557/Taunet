#!/bin/bash
# 接力第二棒：子集消融（RDKit8 骨干 × 随机子集 × RDKit 构象 LoRA）
#   1. 等 pcq_lora_rdkit8（chemberta2 子集）跑完
#   2. 随机子集 -> RDKit 构象 jsonl -> pcq_cache_random_rdkit
#   3. 同配方 LoRA -> runs/pcq_lora_rdkit8_random（自带看门狗）
#
# 用法: tmux new-session -d -s rdk8rand 'bash scripts/chain_rdkit8_random.sh'
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
WAIT_OUT=runs/pcq_lora_rdkit8
LOG=runs/chain_rdkit8_random.log
LORA_OUT=runs/pcq_lora_rdkit8_random
LORA_LOG=runs/pcq_lora_rdkit8_random.log
PORT=${PORT:-29515}
BATCH=${BATCH:-224}
MAX_FAILS=${MAX_FAILS:-6}

mkdir -p runs
: >> "$LOG"
echo "[chain2] $(date +%F_%H:%M) start, waiting for $WAIT_OUT" >> "$LOG"

# ---- stage 1: wait for the chemberta2-subset LoRA ----
while [ ! -f "$WAIT_OUT/final_metrics.json" ]; do
  sleep 300
done
echo "[chain2] $(date +%F_%H:%M) chemberta2 LoRA done" >> "$LOG"

# ---- stage 2: random subset -> RDKit conformers -> cache ----
if [ ! -f data/pcq_cache_random_rdkit/cache_stats.json ]; then
  if [ ! -f data/pcq/random_subset_140k_rdkit.jsonl.gz ]; then
    echo "[chain2] $(date +%F_%H:%M) gen smiles csv for random subset" >> "$LOG"
    $PY - <<'EOF' >> "$LOG" 2>&1
import csv, gzip, json
with gzip.open("data/pcq/random_subset_140k.jsonl.gz", "rt") as fh, \
     open("data/pcq/random132k_smiles.csv", "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["idx", "smiles", "y"])
    n = 0
    for line in fh:
        rec = json.loads(line)
        w.writerow([rec["subset_idx"],
                    rec["labels"]["object"]["SMILES"],
                    rec["labels"]["object"]["gap"]])
        n += 1
print(f"{n} rows -> data/pcq/random132k_smiles.csv")
EOF
    echo "[chain2] $(date +%F_%H:%M) gen RDKit conformers for random subset" >> "$LOG"
    $PY scripts/gen_pcq_valid_conformers.py \
      --smiles-file data/pcq/random132k_smiles.csv \
      --out data/pcq/random_subset_140k_rdkit.jsonl.gz \
      --workers 48 >> "$LOG" 2>&1
  fi
  echo "[chain2] $(date +%F_%H:%M) featurize random-rdkit cache" >> "$LOG"
  $PY scripts/preprocess_pcq.py \
    --train-jsonl data/pcq/random_subset_140k_rdkit.jsonl.gz \
    --valid-jsonl data/pcq/valid_rdkit.jsonl.gz \
    --cache-dir data/pcq_cache_random_rdkit --workers 48 >> "$LOG" 2>&1
fi
echo "[chain2] $(date +%F_%H:%M) cache ready" >> "$LOG"

# ---- stage 3: LoRA with watchdog ----
FAILS=0
LAST_OFF=$(stat -c %s "$LORA_LOG" 2>/dev/null || echo 0)
echo "[chain2] $(date +%F_%H:%M) lora watchdog start batch=$BATCH port=$PORT" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 60
    continue
  fi

  if [ -f "$LORA_OUT/final_metrics.json" ]; then
    echo "[chain2] $(date +%F_%H:%M) lora finished, chain2 complete" >> "$LOG"
    break
  fi

  SEG=$(tail -c +$((LAST_OFF + 1)) "$LORA_LOG" 2>/dev/null)
  if printf '%s' "$SEG" | grep -q "OutOfMemoryError"; then
    if [ "$BATCH" -gt 32 ]; then
      BATCH=$((BATCH / 2))
    fi
    echo "[chain2] $(date +%F_%H:%M) OOM -> batch=$BATCH" >> "$LOG"
  else
    echo "[chain2] $(date +%F_%H:%M) lora dead (no OOM), batch=$BATCH" >> "$LOG"
  fi

  FAILS=$((FAILS + 1))
  if [ "$FAILS" -gt "$MAX_FAILS" ]; then
    echo "[chain2] $(date +%F_%H:%M) $FAILS consecutive failures, give up" >> "$LOG"
    break
  fi

  CKPT=""
  [ -f "$LORA_OUT/last.pt" ] && CKPT="--resume $LORA_OUT/last.pt"
  LAST_OFF=$(stat -c %s "$LORA_LOG" 2>/dev/null || echo 0)
  echo "[chain2] $(date +%F_%H:%M) lora launch ${CKPT:-(from scratch)}" >> "$LOG"

  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ~/yangsensen/venvs/demol/bin/torchrun --nproc_per_node=4 --master_port="$PORT" \
    scripts/run_pcq_finetune.py --preset paper \
    --pretrained runs/pretrain_qm9_m3d_rdkit8/ema_model.pt \
    --cache-dir data/pcq_cache_random_rdkit --out-dir "$LORA_OUT" \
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
