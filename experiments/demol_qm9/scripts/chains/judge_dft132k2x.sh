#!/bin/bash
# DFT 裁判基线（12-08 用户新要求："评测只用 dft 训练的 demol 做测评"）：
# 裁判 = runs/pcq_lora_dft132k2x/best.pt（配置速查表：12L d768 gap-only，
# 20k 步 lr 5e-4 batch 128，cache=data/pcq_cache_dft132k2x【DFT 构象】，
# 骨干 pretrain_qm9_m3d【多任务口径，引用需注明】；自身 DFT val ~160 meV）。
# 两读数：① pcq_cache_v2（RDKit 现场构象 73,257）② pcq_cache_v2_planefix
# （§54 查表修正版）。若修正真实，DFT 裁判应给 planefix 低于 RDKit 的分
# ——重判 §54 的"打平"是否 RDKit 裁判口径假象。
# Usage: tmux new-session -d -s judge_dft 'bash scripts/chains/judge_dft132k2x.sh'
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
export PYTHONPATH=$PWD
LOG=runs/judge_dft132k2x.log
: >> "$LOG"
echo "[judge] $(date +%F_%H:%M) DFT judge baseline start (pcq_lora_dft132k2x/best.pt)" >> "$LOG"
if ! grep -q "v2(RDKit) done" "$LOG"; then
  CUDA_VISIBLE_DEVICES=0 $PY scripts/eval/eval_pcq_lora.py \
    --ckpt runs/pcq_lora_dft132k2x/best.pt \
    --cache-dir data/pcq_cache_v2 --split val --batch-size 256 \
    >> "$LOG" 2>&1 \
    && echo "[judge] $(date +%F_%H:%M) v2(RDKit) done" >> "$LOG"
fi
if ! grep -q "planefix done" "$LOG"; then
  CUDA_VISIBLE_DEVICES=0 $PY scripts/eval/eval_pcq_lora.py \
    --ckpt runs/pcq_lora_dft132k2x/best.pt \
    --cache-dir data/pcq_cache_v2_planefix --split val --batch-size 256 \
    >> "$LOG" 2>&1 \
    && echo "[judge] $(date +%F_%H:%M) planefix done" >> "$LOG"
fi
echo "[judge] $(date +%F_%H:%M) DFT judge baseline all done" >> "$LOG"