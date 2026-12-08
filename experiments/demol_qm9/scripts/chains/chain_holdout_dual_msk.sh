#!/bin/bash
# Holdout 三方对照之 dual_msk 修正版（12-08 用户提议"用 holdout 的 dft/rdk/
# rdk-tau修 分别推理看差距"）。DFT/RDKit 两基线已由 chain_holdout_dft_judge.sh
# 跑出（DFT 84.64 / RDKit 158.70，runs/holdout_dft_judge.log）；本链只补
# dual_msk 修正版那一读：apply_plane_corrector（split 0）手术 + DFT 裁判。
# 等 dual_msk 主链 stage4 收官（judge_dft.done）再占 GPU。
# Usage: tmux new-session -d -s holdout_dual bash /home/donghui/yangsensen/chem-lora/demol_qm9/scripts/chains/chain_holdout_dual_msk.sh
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
export PYTHONPATH=$PWD
LOG=runs/holdout_dual_msk.log
JUDGE=runs/pcq_lora_dft132k2x/best.pt
CKPT=runs/taunet_dual_msk/last.pt
HR=data/pcq_cache_holdout_rdkit
HPP=data/pcq_cache_holdout_rdkit_pplanes
FIX=data/pcq_cache_holdout_rdkit_planefix_dual_msk
: >> "$LOG"
echo "[holdout-dual] $(date +%F_%H:%M) chain start" >> "$LOG"

# 等 dual_msk 主链收官
while [ ! -f runs/taunet_dual_msk/judge_dft.done ]; do
  sleep 60
done
echo "[holdout-dual] $(date +%F_%H:%M) dual_msk main done, start" >> "$LOG"

# 手术：dual_msk 修正器应用到 holdout_rdkit（split 全 0）
if [ ! -d "$FIX" ]; then
  $PY scripts/eval/apply_plane_corrector.py --mode correct \
    --ckpt "$CKPT" --ema --cache "$HR" \
    --plans data/pcq_cache_holdout_rdkit_plans --plane-plans "$HPP" \
    --split-id 0 --out "$FIX" >> "$LOG" 2>&1
fi
# DFT 裁判评修正版（--split train 因 holdout split 全 0）
if ! grep -q "rdkitfix done" "$LOG"; then
  CUDA_VISIBLE_DEVICES=0 $PY scripts/eval/eval_pcq_lora.py --ckpt "$JUDGE" \
    --cache-dir "$FIX" --split train --batch-size 256 >> "$LOG" 2>&1 \
    && echo "[holdout-dual] $(date +%F_%H:%M) rdkitfix done" >> "$LOG"
fi
echo "[holdout-dual] $(date +%F_%H:%M) holdout dual_msk done" >> "$LOG"