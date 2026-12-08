#!/bin/bash
# Holdout 三方评测（12-08 用户提议）：同一批 holdout 分子（68,797，行对齐）
# 的 DFT / RDKit / RDKit+mskanneal修正 三几何，全用 DFT 裁判
# pcq_lora_dft132k2x/best.pt 评 gap。比 pcq_cache_v2 干净（同分子配对，
# 消掉分子组成差异）：DFT=域内天花板，RDKit=OOD 地板，修正后应落中间。
# holdout split 全 0 → 裁判用 --split train，修正器用 --split-id 0。
# 前置：holdout_rdkit 无面计划，先 build_plane_plans（单域门，CPU）。
# 等主链 stage4 收官（judge_dft.done）再占 GPU，避免争用。
# Usage: tmux new-session -d -s holdout_judge bash /home/donghui/yangsensen/chem-lora/demol_qm9/scripts/chains/chain_holdout_dft_judge.sh
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
export PYTHONPATH=$PWD
LOG=runs/holdout_dft_judge.log
JUDGE=runs/pcq_lora_dft132k2x/best.pt
CKPT=runs/taunet_planecorr_mskanneal/last.pt
HR=data/pcq_cache_holdout_rdkit
HD=data/pcq_cache_holdout_dft
HPP=data/pcq_cache_holdout_rdkit_pplanes
FIX=data/pcq_cache_holdout_rdkit_planefix_mskanneal
: >> "$LOG"
echo "[holdout] $(date +%F_%H:%M) chain start" >> "$LOG"

# ---- 前置：quad plans 必须在；面计划现建（CPU，单域门） --------------------
if [ ! -f "$HR/plans/quad_atoms.npy" ] && [ ! -d data/pcq_cache_holdout_rdkit_plans ]; then
  echo "[holdout] ABORT: 缺 holdout_rdkit quad plans" >> "$LOG"; exit 1
fi
if [ ! -f "$HPP/frag_meta.npy" ]; then
  echo "[holdout] $(date +%F_%H:%M) build plane plans (single-domain gate)" >> "$LOG"
  $PY scripts/data/build_plane_plans.py --cache "$HR" --out "$HPP" >> "$LOG" 2>&1
fi

# ---- 等主链收官（stage4 DFT 裁判完成哨兵），避免 GPU 争用 -------------------
while [ ! -f runs/taunet_planecorr_mskanneal/judge_dft.done ]; do
  sleep 60
done
echo "[holdout] $(date +%F_%H:%M) main chain done, start GPU evals" >> "$LOG"

# ---- 三方评测（DFT 裁判，--split train 因 holdout split 全 0） --------------
if ! grep -q "dft done" "$LOG"; then
  CUDA_VISIBLE_DEVICES=0 $PY scripts/eval/eval_pcq_lora.py --ckpt "$JUDGE" \
    --cache-dir "$HD" --split train --batch-size 256 >> "$LOG" 2>&1 \
    && echo "[holdout] $(date +%F_%H:%M) dft done" >> "$LOG"
fi
if ! grep -q "rdkit done" "$LOG"; then
  CUDA_VISIBLE_DEVICES=0 $PY scripts/eval/eval_pcq_lora.py --ckpt "$JUDGE" \
    --cache-dir "$HR" --split train --batch-size 256 >> "$LOG" 2>&1 \
    && echo "[holdout] $(date +%F_%H:%M) rdkit done" >> "$LOG"
fi
# ---- RDKit + mskanneal 修正（手术写修正版 cache） ---------------------------
if [ ! -d "$FIX" ]; then
  echo "[holdout] $(date +%F_%H:%M) apply plane corrector (split 0)" >> "$LOG"
  $PY scripts/eval/apply_plane_corrector.py --mode correct \
    --ckpt "$CKPT" --ema --cache "$HR" \
    --plans data/pcq_cache_holdout_rdkit_plans --plane-plans "$HPP" \
    --split-id 0 --out "$FIX" >> "$LOG" 2>&1
fi
if ! grep -q "rdkitfix done" "$LOG"; then
  CUDA_VISIBLE_DEVICES=0 $PY scripts/eval/eval_pcq_lora.py --ckpt "$JUDGE" \
    --cache-dir "$FIX" --split train --batch-size 256 >> "$LOG" 2>&1 \
    && echo "[holdout] $(date +%F_%H:%M) rdkitfix done" >> "$LOG"
fi
echo "[holdout] $(date +%F_%H:%M) holdout three-way all done" >> "$LOG"