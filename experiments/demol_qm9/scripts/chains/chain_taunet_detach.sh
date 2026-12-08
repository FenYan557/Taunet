#!/bin/bash
# Chain: TauNet detach+λ200 判决炉 —— 学长假设：修正头是被 gap loss 吓得不敢修？
# 唯一变量（对照 = chain_taunet_probe.sh 逐项一致）：--detach-dtau-gap --lambda-tau 200.0
# （2026-12-04 定稿：内坐标 + 键图 + 闭环二面角修正的极简网络，~2.3M 参数，
#  两项 loss。设计 = 对话"无中生有"版；机制判决 = 四臂税回收率。）
#
# 配置（显式声明，红线 §35；与 run_taunet.py 默认值逐项一致）：
#   数据   pairs132k train carve（行位次 1/50 切 val，val=2,642 分子对）
#   模型   键图 transformer dim=256 x 4 层 x 4 头 ffn=2（~2.3M）；
#          RBF(16) 键长 / Fourier(4) 键角 bias / SPD bias(cap 8)；
#          Δτ 头 zero-init ±60°/轮；R=1；gap 头 masked-mean+linear
#   训练   steps=20000 batch=128x4 卡 lr=1e-3（线性 warmup 1000 -> 线性降到 0）
#          bf16 autocast，EMA 0.999，grad clip 1.0，wd 0，lambda_tau=20（meV/rad）
#   loss   |Δgap meV| + 20 x |Δτ_cum − (τ_DFT−τ_RDKit)| rad（就两项）
#   评测   四臂矩阵 A/B/C/D + Δτ 留出精度 + 税回收率，eval_every=500（raw 权重）；
#          训练完 EMA 双读数 + rounds 0..3 扫描 -> final_metrics.json
#
# 判决（预登记）：
#   机制活 <=> B 臂显著优于 A 臂且税回收率 >> 0（v1 死法 = T0≡T3）；
#   Δτ 留出精度单独读（表达层是否"看得见"修正）。
#
# Usage: tmux new-session -d -s taunet 'bash scripts/chains/chain_taunet_probe.sh'
# （启动前把 $LOG / $OUT_LOG 加进本机 alert_bridge 的 WATCHES！）
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
TR=~/yangsensen/venvs/demol/bin/torchrun
LOG=runs/chain_taunet_probe.log
OUT=runs/taunet_detach
OUT_LOG=runs/taunet_detach.log
PORT=${PORT_TAUNET_D:-29584}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) taunet-probe chain start" >> "$LOG"

# ---- 前置检查：pairs132k 计划必须已全量建好 --------------------------------
if [ ! -f "data/pcq_cache_pairs132k_plans/plan_stats.json" ]; then
  echo "[chain] ABORT: data/pcq_cache_pairs132k_plans 未建好" >> "$LOG"
  exit 1
fi

# ---- stage1: 探针训练 20k（watchdog + last.pt 续训） -----------------------
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: taunet probe 20k start" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 120
    continue
  fi
  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) taunet probe finished" >> "$LOG"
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
    --weight-decay 0.0 --warmup 1000 --lambda-tau 200.0 --detach-dtau-gap \
    --grad-clip 1.0 --ema-decay 0.999 --amp bf16 \
    --eval-every 500 --save-every 1000 --log-every 100 \
    --num-workers 20 --seed 42 \
    $CKPT >> "$OUT_LOG" 2>&1
  sleep 15
done

echo "[chain] $(date +%F_%H:%M) taunet-probe chain all done" >> "$LOG"
