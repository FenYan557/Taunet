#!/bin/bash
# Chain: 独立修正器几何探针（双头 A/B 的单臂，2026-12-02 定稿）
#   stage1  独立训练（纯几何监督，watchdog + last.pt 续训）
#   stage2  holdout 几何裁判（eval_corrector_geo.py，对齐后 vs DFT）
#   stage3  holdout 功能裁判（eval_corrector_functional.py，冻结 mix-LoRA）
#
# 两臂各起一个 tmux（GPU 空闲，单卡一臂）：
#   tmux new-session -d -s cgeo_tau 'bash scripts/chains/chain_corrector_geo.sh torsion 0'
#   tmux new-session -d -s cgeo_xyz 'bash scripts/chains/chain_corrector_geo.sh xyz 1'
#
# 配置（红线：全部显式，两臂唯一变量 = --head）：
#   修正器 dim=256 layers=14（~10.9M）rounds=3 max_dxyz=0.5（仅 xyz 臂用）
#   batch=64 单卡、lr 1e-3 线性到 0、warmup 1000、wd 0.01、clip 1.0、
#   total 20000、bf16、EMA 0.999、eval/2000（val 100 批）、save/2000、
#   seed 42、workers 8；输入 = 原始 RDKit 构象（推理协议），监督 = DFT 内坐标。
HEAD=${1:?usage: chain_corrector_geo.sh torsion|xyz [GPU]}
GPU=${2:-0}
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
OUT=runs/corrector_geo_${HEAD}
LOG=runs/chain_corrector_geo_${HEAD}.log
OUT_LOG=runs/corrector_geo_${HEAD}.log
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) corrector-geo (${HEAD}, GPU${GPU}) chain start" >> "$LOG"

for P in data/qm9_m3d_cache_plans data/pcq_cache_holdout_rdkit_plans; do
  if [ ! -f "$P/plan_stats.json" ]; then
    echo "[chain] ABORT: $P 未建好（先跑 build_surgery_plans.py）" >> "$LOG"
    exit 1
  fi
done

# ---- stage1: 独立训练 20k（watchdog） ------------------------------------
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: train ${HEAD} 20k start" >> "$LOG"
while true; do
  if pgrep -f "train_corrector_ge[o].*--head ${HEAD}" > /dev/null; then
    FAILS=0
    sleep 120
    continue
  fi
  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) train ${HEAD} finished" >> "$LOG"
    break
  fi
  FAILS=$((FAILS + 1))
  if [ "$FAILS" -gt "$MAX_FAILS" ]; then
    echo "[chain] $(date +%F_%H:%M) $FAILS consecutive failures, ABORT" >> "$LOG"
    exit 1
  fi
  CKPT=""
  [ -f "$OUT/last.pt" ] && CKPT="--resume $OUT/last.pt"
  echo "[chain] $(date +%F_%H:%M) launch ${HEAD} ${CKPT:-(fresh)}" >> "$LOG"
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/train_corrector_geo.py \
    --head $HEAD \
    --cache data/qm9_m3d_rdkit8_full \
    --dft-cache data/qm9_m3d_cache \
    --plans data/qm9_m3d_cache_plans \
    --out-dir "$OUT" \
    --batch-size 64 --total-steps 20000 --lr 1e-3 --weight-decay 0.01 \
    --warmup-steps 1000 --min-lr-ratio 0.0 --grad-clip 1.0 \
    --ema-decay 0.999 --amp bf16 --rounds 3 \
    --corrector-dim 256 --corrector-layers 14 --max-dxyz 0.5 \
    --eval-every 2000 --save-every 2000 --log-every 50 --eval-batches 100 \
    --num-workers 8 --seed 42 \
    $CKPT >> "$OUT_LOG" 2>&1
  sleep 15
done

# ---- stage2: holdout 几何裁判 ---------------------------------------------
echo "[chain] $(date +%F_%H:%M) stage2: holdout geometry eval ${HEAD}" >> "$LOG"
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_corrector_geo.py \
  --ckpt "$OUT/best.pt" \
  --cache data/pcq_cache_holdout_rdkit \
  --plans data/pcq_cache_holdout_rdkit_plans \
  --dft-cache data/pcq_cache_holdout_dft \
  --batch-size 64 --metric-limit 3000 \
  --out "$OUT/holdout_geo.json" >> "$LOG" 2>&1

# ---- stage3: holdout 功能裁判（冻结 mix-LoRA，§34 锚点） -------------------
echo "[chain] $(date +%F_%H:%M) stage3: functional judge ${HEAD}" >> "$LOG"
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_corrector_functional.py \
  --corrector-ckpt "$OUT/best.pt" \
  --judge-ckpt runs/pcq_lora_mix_m3d/best.pt \
  --cache data/pcq_cache_holdout_rdkit \
  --plans data/pcq_cache_holdout_rdkit_plans \
  --batch-size 48 \
  --out "$OUT/holdout_functional.json" >> "$LOG" 2>&1
echo "[chain] $(date +%F_%H:%M) corrector-geo ${HEAD} chain all done" >> "$LOG"
