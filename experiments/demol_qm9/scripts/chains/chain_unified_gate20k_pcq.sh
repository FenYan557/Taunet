#!/bin/bash
# Chain: Uni-Mol+ 式一体化 20k 门控跑 —— PCQ chemberta-132k 配对版
# （12-03 用户拍板："预训练就用 PCQ 子集的预训练，证明坐标映射与修正有效"）
#
# 与 QM9 版 chain_unified_gate20k.sh 的唯一变量 = 训练数据域：
#   QM9 rdkit8 多构象（267,770 分子 x8）-> PCQ chemberta-132k 原子对齐配对
#   （pcq_cache_pairs132k：132,141 行 RDKit 输入 + pairs132k_dftpos.npz DFT 标签，
#    build_pair_jsonl.py 同 mol 副本嵌入 -> 严格原子对齐，无需图同构映射；
#    targets 1 列 gap(eV) -> PCQPairDataset pad 成 12 列、col4 x1000 转 meV，
#    保住 warm start 的 12 宽 prop 头）。
# 骨干 warm start / 修正头 / 轮循环 / 课程 / 超参全部与 QM9 版逐项一致
# （L8-40k ema_best40k.pt，rounds=3，micro 64 x accum 4 = 等效 1024，
#  lr 3e-4，20k 步）。val = pairs132k 行位次 1/50 切片（cache 无自带 split）。
# 12-03 修订（用户拍板）：模型选择集改为 PCQ valid 目标分布——训练期用
# 固定 ~8k 等距子样本（pcq_cache_v2 split1 + vocab 降级 + pcq_cache_v2_plans），
# val 指标直接是目标口径 meV；stage2 终判仍跑全量 73,257。
# 同次重启顺带加载了 unified.py 的 evaluate 口径修复（val gap_mae 打印变真）。
#
#   stage1  一体化预训练（watchdog + last.pt 续训）
#   stage2  零样本 PCQ valid 双读数：last.pt rounds=3（门控主读数）+
#           rounds=0（T0 消融臂——门控条件②：R 轮必须显著优于 T0）
#
# 验收门（§40 预登记，对照 = 耦合 20k 的 277.9 / QM9 版一体化 run）：
#   ① rounds=3 零样本 < 对照；② rounds=3 显著优于 rounds=0（修正器有贡献）。
# 注意：PCQ 分子更大（max_atoms 53 vs QM9 29），s/步以启动后实测为准。
#
# Usage: tmux new-session -d -s unified_pcq 'bash scripts/chains/chain_unified_gate20k_pcq.sh'
# （启动前把 $LOG / $OUT_LOG 加进本机 alert_bridge 的 WATCHES！）
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PY=~/yangsensen/venvs/demol/bin/python
TR=~/yangsensen/venvs/demol/bin/torchrun
LOG=runs/chain_unified_gate20k_pcq.log
OUT=runs/unified_L8_pcq_gate20k
OUT_LOG=runs/unified_L8_pcq_gate20k.log
PORT=${PORT_UNIFIED_PCQ:-29574}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) unified-gate20k-PCQ chain start" >> "$LOG"

# ---- 前置检查：pairs132k 计划 + 门控评估计划必须已全量建好 ---------------
for P in data/pcq_cache_pairs132k_plans data/pcq_cache_v2_plans; do
  if [ ! -f "$P/plan_stats.json" ]; then
    echo "[chain] ABORT: $P 未建好（先跑 build_surgery_plans.py）" >> "$LOG"
    exit 1
  fi
done

# ---- stage1: 一体化预训练 20k（watchdog） --------------------------------
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: unified PCQ pretrain 20k start" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 120
    continue
  fi
  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) unified PCQ pretrain finished" >> "$LOG"
    break
  fi
  FAILS=$((FAILS + 1))
  if [ "$FAILS" -gt "$MAX_FAILS" ]; then
    echo "[chain] $(date +%F_%H:%M) $FAILS consecutive failures, ABORT" >> "$LOG"
    exit 1
  fi
  CKPT=""
  [ -f "$OUT/last.pt" ] && CKPT="--resume $OUT/last.pt"
  echo "[chain] $(date +%F_%H:%M) unified-pcq launch ${CKPT:-(warm start)}" >> "$LOG"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $TR --nproc_per_node=4 --master_port="$PORT" \
    scripts/run_unified_pretrain.py \
    --data-mode pcq \
    --cache data/pcq_cache_pairs132k \
    --dftpos data/pcq/pairs132k_dftpos.npz \
    --plans data/pcq_cache_pairs132k_plans \
    --backbone-run runs/pretrain_rdkit8_gaponly_L8 \
    --backbone-ema runs/pretrain_rdkit8_gaponly_L8/ema_best40k.pt \
    --out-dir "$OUT" \
    --num-workers 20 \
    --refine-hidden 512 --max-dtau-deg 30.0 \
    --rounds 3 \
    --geom-w0 1.0 --geom-w1 0.2 \
    --label-prob 0.8 --mid-prob 0.1 --noise 1.0 \
    --val-cache data/pcq_cache_v2 \
    --val-plans data/pcq_cache_v2_plans \
    --val-subset 8000 \
    --set-model n_layers=8 \
    --set-model d_atom=768 \
    --set-model d_bond=768 \
    --set-model n_heads=8 \
    --set-model n_kernels=128 \
    --set-model ffn_mult=1 \
    --set-train total_steps=20000 \
    --set-train warmup_steps=2000 \
    --set-train lr=3e-4 \
    --set-train batch_size=64 \
    --set-train accum_steps=4 \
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

# ---- stage2: 零样本 PCQ valid（last.pt/EMA；rounds=3 门控 + rounds=0 T0 臂）
echo "[chain] $(date +%F_%H:%M) stage2: unified-pcq zero-shot PCQ valid (rounds=3)" >> "$LOG"
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_pcq_zeroshot_unified.py \
  --ckpt "$OUT/last.pt" \
  --cache-dir data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
  --split val --batch-size 128 --rounds 3 >> "$LOG" 2>&1
echo "[chain] $(date +%F_%H:%M) stage2b: T0 ablation (rounds=0)" >> "$LOG"
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_pcq_zeroshot_unified.py \
  --ckpt "$OUT/last.pt" \
  --cache-dir data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
  --split val --batch-size 128 --rounds 0 >> "$LOG" 2>&1
echo "[chain] $(date +%F_%H:%M) unified-gate20k-PCQ chain all done" >> "$LOG"
