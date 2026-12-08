#!/bin/bash
# Chain: TauNet mix50 + 端点原子特征（A1）—— 2026-12-04 用户拍板：
# 待拍板菜单"scale-up + mix50 + 补 3D 通道"拆变量：不扩大规模（仍 d256x4L
# 2.31M），只补端点原子特征（+4K 参数），隔离测量"3D/原子通道多了多少信息"。
# 唯一变量 = --atom-feat；对照 = runs/taunet_mix50（官方 257.6 EMA / 切片 A 209.6）。
#
# 配置（显式声明，红线 §35；与 taunet_mix50 config.json 逐项一致，仅多 atom-feat）：
#   数据   pairs132k train carve（行位次 1/50 切 val，val=2,643 分子对）
#   模型   键图 transformer dim=256 x 4 层 x 4 头 ffn=2（2.31M + 原子嵌入 4K）；
#          键型 + 键长 RBF(16) + 端点原子类嵌入(16) / Fourier(4) 键角 bias /
#          SPD bias(cap 8)；Δτ 头 zero-init ±60°/轮；R=1；gap 头 masked-mean+linear
#   训练   steps=20000 batch=128x4 卡 lr=1e-3（线性 warmup 1000 -> 0）
#          bf16 autocast，EMA 0.999，grad clip 1.0，wd 0，lambda_tau=20
#          --mix-dft-prob 0.5（训练输入 50% DFT 几何，坐标+τ 全换，标签不动）
#   评测   四臂 A/B/C/D + Δτ 留出精度，eval_every=500（raw）；
#          训练完 EMA/last 双读数 rounds 0..3 -> final_metrics.json；
#          stage2 官方口径补测 pcq_cache_v2 全量 73,257（EMA+last, rounds 0/1）
#
# Usage: tmux new-session -d -s taunet_atom 'bash scripts/chains/chain_taunet_mix50atom.sh'
# （启动前把 $LOG / $OUT_LOG 加进本机 alert_bridge 的 WATCHES！）
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
TR=~/yangsensen/venvs/demol/bin/torchrun
PY=~/yangsensen/venvs/demol/bin/python
LOG=runs/chain_taunet_mix50atom.log
OUT=runs/taunet_mix50atom
OUT_LOG=runs/taunet_mix50atom.log
PORT=${PORT_TAUNET_ATOM:-29581}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) taunet mix50+atomfeat chain start" >> "$LOG"

# ---- 前置检查：pairs132k 计划必须已全量建好 --------------------------------
if [ ! -f "data/pcq_cache_pairs132k_plans/plan_stats.json" ]; then
  echo "[chain] ABORT: data/pcq_cache_pairs132k_plans 未建好" >> "$LOG"
  exit 1
fi

# ---- stage1: 训练 20k（watchdog + last.pt 续训） ---------------------------
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: mix50+atomfeat 20k start" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 120
    continue
  fi
  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) mix50+atomfeat training finished" >> "$LOG"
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
  $TR --nproc_per_node=4 --master_port="$PORT" \
    scripts/train/run_taunet.py \
    --cache data/pcq_cache_pairs132k \
    --dftpos data/pcq/pairs132k_dftpos.npz \
    --plans data/pcq_cache_pairs132k_plans \
    --out-dir "$OUT" \
    --val-mod 50 \
    --dim 256 --layers 4 --heads 4 --ffn-mult 2 \
    --rbf 16 --th-fourier 4 --spd-cap 8 \
    --max-dtau-deg 60.0 --rounds 1 --dropout 0.0 \
    --steps 20000 --batch-size 128 --lr 1e-3 \
    --weight-decay 0.0 --warmup 1000 --lambda-tau 20.0 \
    --mix-dft-prob 0.5 --atom-feat \
    --grad-clip 1.0 --ema-decay 0.999 --amp bf16 \
    --eval-every 500 --save-every 1000 --log-every 100 \
    --num-workers 20 --seed 42 \
    $CKPT >> "$OUT_LOG" 2>&1
  sleep 15
done

# ---- stage2: 官方口径补测（pcq_cache_v2 全量 73,257，RDKit 现场构象） --------
if [ ! -f "$OUT/eval_pcq_valid.json" ]; then
  echo "[chain] $(date +%F_%H:%M) stage2: official pcq valid eval start" >> "$LOG"
  $PY scripts/eval/eval_taunet_pcq.py \
      --ckpt "$OUT/last.pt" \
      --cache data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
      --rounds 0 1 --batch-size 512 --num-workers 8 \
      >> "$OUT_LOG" 2>&1
  $PY scripts/eval/eval_taunet_pcq.py \
      --ckpt "$OUT/last.pt" --ema --tag ema \
      --cache data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
      --rounds 0 1 --batch-size 512 --num-workers 8 \
      >> "$OUT_LOG" 2>&1
  echo "[chain] $(date +%F_%H:%M) stage2: official eval done" >> "$LOG"
fi

echo "[chain] $(date +%F_%H:%M) taunet mix50+atomfeat chain all done" >> "$LOG"
