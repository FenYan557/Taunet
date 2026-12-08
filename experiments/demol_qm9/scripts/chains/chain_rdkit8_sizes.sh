#!/bin/bash
# 接力第三棒：数据规模消融（RDKit8 骨干 × chemberta2 子集 40k/70k/210k/280k × RDKit 构象 LoRA）
#   0. 等 pcq_lora_rdkit8_random 跑完（其 final_metrics 即 PCQ valid 评测）
#   1. SDF -> smiles 总表（若无）→ 嵌套配额抽样 4 个尺寸名单
#   2. 每个尺寸：RDKit 构象生成 -> 特征化缓存 -> 同配方 LoRA（看门狗）
#
# 用法: tmux new-session -d -s rdk8sizes 'bash scripts/chain_rdkit8_sizes.sh'
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
WAIT_OUT=runs/pcq_lora_rdkit8_mix
LOG=runs/chain_rdkit8_sizes.log
PORT=${PORT:-29516}
BATCH=224
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain3] $(date +%F_%H:%M) start, waiting for $WAIT_OUT" >> "$LOG"

while [ ! -f "$WAIT_OUT/final_metrics.json" ]; do
  sleep 300
done
echo "[chain3] $(date +%F_%H:%M) mix LoRA done (val MAE in $WAIT_OUT/final_metrics.json)" >> "$LOG"
cat "$WAIT_OUT/final_metrics.json" >> "$LOG" 2>/dev/null

# ---- smiles 总表 ----
if [ ! -f data/pcq/pcq_train_sdf_smiles.csv ]; then
  echo "[chain3] $(date +%F_%H:%M) dump sdf smiles" >> "$LOG"
  $PY scripts/dump_pcq_sdf_smiles.py >> "$LOG" 2>&1
fi

# ---- 尺寸名单 ----
if [ ! -f subsets/pcq_chemb2_280k.csv ]; then
  echo "[chain3] $(date +%F_%H:%M) make size subsets" >> "$LOG"
  $PY scripts/make_size_subsets.py >> "$LOG" 2>&1
fi

run_lora () {
  local SIZE=$1
  local CSV=subsets/pcq_chemb2_${SIZE}k.csv
  local JSONL=data/pcq/chemb2_${SIZE}k_rdkit.jsonl.gz
  local CACHE=data/pcq_cache_chemb2_${SIZE}k_rdkit
  local OUT=runs/pcq_lora_rdkit8_s${SIZE}k
  local LLOG=runs/pcq_lora_rdkit8_s${SIZE}k.log
  local B=$BATCH

  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[chain3] $(date +%F_%H:%M) ${SIZE}k already done, skip" >> "$LOG"
    return 0
  fi

  if [ ! -f "$JSONL" ]; then
    echo "[chain3] $(date +%F_%H:%M) ${SIZE}k: gen RDKit conformers" >> "$LOG"
    $PY scripts/gen_pcq_valid_conformers.py \
      --smiles-file "$CSV" --out "$JSONL" --workers 48 >> "$LOG" 2>&1
  fi
  if [ ! -f "$CACHE/cache_stats.json" ]; then
    echo "[chain3] $(date +%F_%H:%M) ${SIZE}k: featurize" >> "$LOG"
    $PY scripts/preprocess_pcq.py \
      --train-jsonl "$JSONL" --valid-jsonl data/pcq/valid_rdkit.jsonl.gz \
      --cache-dir "$CACHE" --workers 48 >> "$LOG" 2>&1
  fi

  echo "[chain3] $(date +%F_%H:%M) ${SIZE}k: lora watchdog start" >> "$LOG"
  local FAILS=0
  local LAST_OFF=$(stat -c %s "$LLOG" 2>/dev/null || echo 0)
  while true; do
    if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
      FAILS=0
      sleep 60
      continue
    fi
    if [ -f "$OUT/final_metrics.json" ]; then
      echo "[chain3] $(date +%F_%H:%M) ${SIZE}k lora finished" >> "$LOG"
      cat "$OUT/final_metrics.json" >> "$LOG" 2>/dev/null
      break
    fi
    local SEG
    SEG=$(tail -c +$((LAST_OFF + 1)) "$LLOG" 2>/dev/null)
    if printf '%s' "$SEG" | grep -q "OutOfMemoryError"; then
      if [ "$B" -gt 32 ]; then B=$((B / 2)); fi
      echo "[chain3] $(date +%F_%H:%M) ${SIZE}k OOM -> batch=$B" >> "$LOG"
    else
      echo "[chain3] $(date +%F_%H:%M) ${SIZE}k lora dead, batch=$B" >> "$LOG"
    fi
    FAILS=$((FAILS + 1))
    if [ "$FAILS" -gt "$MAX_FAILS" ]; then
      echo "[chain3] $(date +%F_%H:%M) ${SIZE}k $FAILS failures, give up this size" >> "$LOG"
      break
    fi
    local CKPT=""
    [ -f "$OUT/last.pt" ] && CKPT="--resume $OUT/last.pt"
    LAST_OFF=$(stat -c %s "$LLOG" 2>/dev/null || echo 0)
    echo "[chain3] $(date +%F_%H:%M) ${SIZE}k lora launch ${CKPT:-(scratch)}" >> "$LOG"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    ~/yangsensen/venvs/demol/bin/torchrun --nproc_per_node=4 --master_port="$PORT" \
      scripts/run_pcq_finetune.py --preset paper \
      --pretrained runs/pretrain_qm9_m3d_rdkit8/ema_model.pt \
      --cache-dir "$CACHE" --out-dir "$OUT" \
      --set-train batch_size=$B \
      --set-train total_steps=6000 \
      --set-train warmup_steps=1000 \
      --set-train lr=5e-4 \
      --set-train amp=bf16 \
      --set-train eval_every=250 \
      --set-train save_every=500 \
      --num-workers 8 \
      $CKPT >> "$LLOG" 2>&1
    sleep 15
  done
}

for SIZE in 40 70 210 280; do
  run_lora $SIZE
done
echo "[chain3] $(date +%F_%H:%M) ALL DONE" >> "$LOG"
