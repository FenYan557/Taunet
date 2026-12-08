#!/bin/bash
# Chain: TauNet 纯 Δτ 修正器 + DeMol 裁判（12-08 用户拍板，§50）：
# "训练一个修的 tau，不预测 gap，再用 DeMol 推理修过的和没修的 RDKit"。
# 闭环外验证：修正器只学 RDKit τ -> DFT τ（quad 旧定义，可加性必须），
# 修正坐标真算出来（apply_corrections 手术），裁判 = pcq_lora_mix_m3d
# best.pt（133.7 meV，mix 微调见过两种几何，分布偏移最小）。
#
# 配置（显式声明，红线 §35）：
#   stage1 训练（runs/taunet_tauonly）：
#     数据 pairs132k train carve（val_mod=50，val 2,643 对）+ 手术计划 quads
#     模型 dim=256 x 4 层 x 4 头 ffn=2（2.32M）键型+RBF(16)+端点原子嵌入
#          (--atom-feat)+Fourier(4)+SPD(8)；quad-τ [cosτ,sinτ]；Δτ 头
#          zero-init ±60°/轮，rounds=1
#     训练 steps=20,000 batch=256x2 卡（全局 512）lr=1e-3 warmup 1000->0
#          bf16，EMA 0.999，clip 1.0，wd 0，--lambda-gap 0.0（gap 头不学习）
#          --lambda-tau 20.0，mix-dft-prob 0（纯 RDKit 输入——修正目标
#          是 RDKit->DFT，mix 的 DFT 输入样本 Δτ 监督失配（已知瑕疵））
#   stage2 sanity（pairs132k val，有 DFT 配对）：修正前后 Kabsch RMSD vs
#     DFT（配对地板 1.66A）+ τ 空间残差（零动作地板 = mean|Δτ|≈72°）
#   stage3 correct：pcq_cache_v2 valid 73,257 条修正 -> pcq_cache_v2_taufix
#   stage4 裁判：eval_pcq_zeroshot.py x pcq_lora_mix_m3d/best.pt，
#     原 cache vs taufix cache 双跑（先复现 133.7 基线再信 delta）
#
# Usage: tmux new-session -d -s taunet_tauonly 'bash scripts/chains/chain_taunet_tauonly.sh'
# （启动前把 $LOG / $OUT_LOG 加进本机 alert_bridge 的 WATCHES！）
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
TR=~/yangsensen/venvs/demol/bin/torchrun
PY=~/yangsensen/venvs/demol/bin/python
LOG=runs/chain_taunet_tauonly.log
OUT=runs/taunet_tauonly
OUT_LOG=runs/taunet_tauonly.log
FIXED=data/pcq_cache_v2_taufix
JUDGE=runs/pcq_lora_mix_m3d/best.pt
PORT=${PORT_TAUNET_TAUONLY:-29585}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) taunet tauonly chain start" >> "$LOG"

if [ ! -f "data/pcq_cache_pairs132k_plans/plan_stats.json" ]; then
  echo "[chain] ABORT: plans 未建好" >> "$LOG"
  exit 1
fi

# ---- stage1: 纯 Δτ 训练 20k（watchdog + last.pt 续训） ---------------------
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: tauonly 20k start" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 120
    continue
  fi
  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) tauonly training finished" >> "$LOG"
    break
  fi
  FAILS=$((FAILS + 1))
  if [ "$FAILS" -gt "$MAX_FAILS" ]; then
    echo "[chain] $(date +%F_%H:%M) $FAILS consecutive failures, ABORT" >> "$LOG"
    exit 1
  fi
  CKPT=""
  [ -f "$OUT/last.pt" ] && CKPT="--resume $OUT/last.pt"
  echo "[chain] $(date +%F_%H:%M) taunet launch ${CKPT:-(scratch)}" >> "$LOG"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $TR --nproc_per_node=2 --master_port="$PORT" \
    scripts/train/run_taunet.py \
    --cache data/pcq_cache_pairs132k \
    --dftpos data/pcq/pairs132k_dftpos.npz \
    --plans data/pcq_cache_pairs132k_plans \
    --out-dir "$OUT" \
    --val-mod 50 \
    --dim 256 --layers 4 --heads 4 --ffn-mult 2 \
    --rbf 16 --th-fourier 4 --spd-cap 8 \
    --max-dtau-deg 60.0 --rounds 1 --dropout 0.0 \
    --steps 20000 --batch-size 256 --lr 1e-3 \
    --weight-decay 0.0 --warmup 1000 \
    --lambda-gap 0.0 --lambda-tau 20.0 \
    --mix-dft-prob 0.0 --atom-feat \
    --grad-clip 1.0 --ema-decay 0.999 --amp bf16 \
    --eval-every 500 --save-every 1000 --log-every 100 \
    --num-workers 16 --seed 42 \
    $CKPT >> "$OUT_LOG" 2>&1
  sleep 15
done

# ---- stage2: sanity（修正前后 vs DFT，pairs132k val） ----------------------
if [ ! -f "$OUT/tau_corrector_sanity.json" ]; then
  echo "[chain] $(date +%F_%H:%M) stage2: sanity start" >> "$LOG"
  $PY scripts/eval/apply_tau_corrector.py --mode sanity \
      --ckpt "$OUT/last.pt" --ema \
      >> "$OUT_LOG" 2>&1
  echo "[chain] $(date +%F_%H:%M) stage2 done" >> "$LOG"
fi

# ---- stage3: 修正 pcq_cache_v2 valid -> taufix cache -----------------------
if [ ! -f "$FIXED/taufix_meta.json" ]; then
  echo "[chain] $(date +%F_%H:%M) stage3: correct valid start" >> "$LOG"
  $PY scripts/eval/apply_tau_corrector.py --mode correct \
      --ckpt "$OUT/last.pt" --ema \
      --cache data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
      --out "$FIXED" --batch-size 512 \
      >> "$OUT_LOG" 2>&1
  echo "[chain] $(date +%F_%H:%M) stage3 done" >> "$LOG"
fi

# ---- stage4: DeMol 裁判双跑（基线复现 + 修正版） ---------------------------
if [ ! -f "$OUT/judge_baseline.log" ]; then
  echo "[chain] $(date +%F_%H:%M) stage4: judge baseline (expect ~133.7)" >> "$LOG"
  CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_pcq_zeroshot.py \
      --pretrained "$JUDGE" \
      --cache-dir data/pcq_cache_v2 --split val --batch-size 256 \
      > "$OUT/judge_baseline.log" 2>&1
fi
if [ ! -f "$OUT/judge_taufix.log" ]; then
  echo "[chain] $(date +%F_%H:%M) stage4: judge taufix" >> "$LOG"
  CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_pcq_zeroshot.py \
      --pretrained "$JUDGE" \
      --cache-dir "$FIXED" --split val --batch-size 256 \
      > "$OUT/judge_taufix.log" 2>&1
fi

echo "[chain] $(date +%F_%H:%M) judge baseline:" >> "$LOG"
tail -3 "$OUT/judge_baseline.log" >> "$LOG"
echo "[chain] $(date +%F_%H:%M) judge taufix:" >> "$LOG"
tail -3 "$OUT/judge_taufix.log" >> "$LOG"
echo "[chain] $(date +%F_%H:%M) taunet tauonly chain all done" >> "$LOG"
