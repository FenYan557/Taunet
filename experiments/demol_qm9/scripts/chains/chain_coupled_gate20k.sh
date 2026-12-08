#!/bin/bash
# Chain: 耦合修正器 20k 门控跑（设计 v2 验收门，见 耦合修正器设计.md）
#   stage1  耦合预训练（warm start L8-40k ema_best40k.pt，watchdog + last.pt 续训）
#   stage2  耦合零样本 PCQ valid（对照：纯 RDKit8 L8 零样本 299.8 meV）
#
# 与 L8 对照的同/异（唯一变量原则说明）：
#   同：n_layers=8/d=768/ffn_mult=1/K=128（读对照 config.json）、lr 3e-4、
#       batch 128x2(accum)x4卡=1024、warmup 2000、mask 0.15、coord_noise 0.1、
#       bf16、EMA 0.999、eval/500、同 cache 同 split 协议；
#   异：warm start 起步（对照是从零 40k）、总预算 20k（门控跑，非全文配方）、
#       patience=0（固定预算；对照链用 patience=5）、输入侧多了修正器+课程。
#   另：--torsions-only（12-02 §38 探针拍板）：Δr/Δθ 监督信号≈0
#       （blen≈1e-4/angle≈2e-3 vs tau≈0.7），砍掉后 apply 串行 op 降一个量级；
#       若门控差口气，摘掉该 flag 重开 r/θ 头是第一个旋钮（§34 自洽修正）。
#
# Usage: tmux new-session -d -s coupled 'bash scripts/chains/chain_coupled_gate20k.sh'
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
TR=~/yangsensen/venvs/demol/bin/torchrun
LOG=runs/chain_coupled_gate20k.log
OUT=runs/coupled_rdkit8_L8_gate20k
OUT_LOG=runs/coupled_rdkit8_L8_gate20k.log
PORT=${PORT_COUPLED:-29571}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) coupled-gate20k chain start" >> "$LOG"

# ---- 前置检查：plans 必须已全量建好 --------------------------------------
for P in data/qm9_m3d_cache_plans data/pcq_cache_v2_plans; do
  if [ ! -f "$P/plan_stats.json" ]; then
    echo "[chain] ABORT: $P 未建好（先跑 build_surgery_plans.py）" >> "$LOG"
    exit 1
  fi
done

# ---- stage1: 耦合预训练 20k（watchdog） ----------------------------------
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: coupled pretrain 20k start" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 120
    continue
  fi
  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) coupled pretrain finished" >> "$LOG"
    break
  fi
  FAILS=$((FAILS + 1))
  if [ "$FAILS" -gt "$MAX_FAILS" ]; then
    echo "[chain] $(date +%F_%H:%M) $FAILS consecutive failures, ABORT" >> "$LOG"
    exit 1
  fi
  CKPT=""
  [ -f "$OUT/last.pt" ] && CKPT="--resume $OUT/last.pt"
  echo "[chain] $(date +%F_%H:%M) coupled launch ${CKPT:-(warm start)}" >> "$LOG"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $TR --nproc_per_node=4 --master_port="$PORT" \
    scripts/run_coupled_pretrain.py \
    --cache data/qm9_m3d_rdkit8_full \
    --dft-cache data/qm9_m3d_cache \
    --plans data/qm9_m3d_cache_plans \
    --backbone-run runs/pretrain_rdkit8_gaponly_L8 \
    --backbone-ema runs/pretrain_rdkit8_gaponly_L8/ema_best40k.pt \
    --out-dir "$OUT" \
    --num-workers 20 \
    --corrector-dim 256 --corrector-layers 14 \
    --torsions-only \
    --rounds 3 \
    --geom-w0 1.0 --geom-w1 0.2 \
    --label-prob 0.8 --mid-prob 0.1 --noise 1.0 \
    --set-train total_steps=20000 \
    --set-train warmup_steps=2000 \
    --set-train lr=3e-4 \
    --set-train batch_size=128 \
    --set-train accum_steps=2 \
    --set-train amp=bf16 \
    --set-train ema_decay=0.999 \
    --set-train mask_ratio=0.15 \
    --set-train coord_noise=0.1 \
    --set-train eval_every=500 \
    --set-train save_every=1000 \
    --set-train log_every=200 \
    --set-train early_stop_patience=0 \
    $CKPT >> "$OUT_LOG" 2>&1
  sleep 15
done

# ---- stage2: 耦合零样本 PCQ valid（EMA 权重，对照 299.8 meV） -------------
echo "[chain] $(date +%F_%H:%M) stage2: coupled zero-shot PCQ valid" >> "$LOG"
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_pcq_zeroshot_coupled.py \
  --ckpt "$OUT/best.pt" \
  --cache-dir data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
  --split val --batch-size 128 >> "$LOG" 2>&1
echo "[chain] $(date +%F_%H:%M) coupled-gate20k chain all done" >> "$LOG"
