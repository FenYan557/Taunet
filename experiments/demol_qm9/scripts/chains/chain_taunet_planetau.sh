#!/bin/bash
# Chain: TauNet 面间角臂（plane-tau）—— 2026-12-08 用户拍板：
# "先跑一个小 taunet，二面角用我们现在定义找的面去计算"。
# 唯一变量 = τ 通道：quad-τ [cosτ,sinτ] -> 面间角 [cos2θ,|sin2θ|]
# （拓扑划面 build_plane_plans.py，collate 现场算，镜像盲+180° 周期，§48）。
# 对照 = runs/taunet_mix50atom（官方 73,257 = 178.2 meV / 切片 A 149.7 /
# D−A = 3.8，§47）。关键读数：A、D−A（面特征真含信号则应显著 >3.8）、C。
#
# 配置（显式声明，红线 §35；与 taunet_mix50atom config.json 逐项一致，
# 仅 plane_tau / rounds / lambda_tau 三个不同 + 2 卡全局 batch 对齐）：
#   数据   pairs132k train carve（行位次 1/50 切 val，val=2,643 分子对）
#          面计划 data/pcq_cache_pairs132k_pplanes（两域质量门，59,330 面间键
#          = plane_audit 全量清洗口径逐一复核一致）
#   模型   键图 transformer dim=256 x 4 层 x 4 头 ffn=2（2.31M + 原子嵌入 4K）；
#          键型 + 键长 RBF(16) + 端点原子类嵌入(16) / Fourier(4) 键角 bias /
#          SPD bias(cap 8)；tau_proj 输入改 [cos2θ,|sin2θ|,is_plane]；
#          rounds=0（闭环修正关闭：偶不变量不可加）；gap 头 masked-mean+linear
#   训练   steps=20000 batch=256x2 卡（全局 512 = 对照 128x4）lr=1e-3
#         （线性 warmup 1000 -> 0）bf16 autocast，EMA 0.999，grad clip 1.0，
#          wd 0，lambda_tau=0（无 Δτ 监督）；--mix-dft-prob 0.5
#         （面间角随输入几何现场重算，mix50 语义天然正确）
#   评测   四臂 A/B/C/D（B≡A at rounds=0），eval_every=500（raw）；
#          训练完 EMA/last 双读数 -> final_metrics.json；
#          stage2 官方口径补测 pcq_cache_v2 全量 73,257（EMA+last, rounds 0，
#          面计划 data/pcq_cache_v2_pplanes 单域质量门）
#
# Usage: tmux new-session -d -s taunet_plane 'bash scripts/chains/chain_taunet_planetau.sh'
# （启动前把 $LOG / $OUT_LOG 加进本机 alert_bridge 的 WATCHES！）
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
TR=~/yangsensen/venvs/demol/bin/torchrun
PY=~/yangsensen/venvs/demol/bin/python
LOG=runs/chain_taunet_planetau.log
OUT=runs/taunet_planetau
OUT_LOG=runs/taunet_planetau.log
PORT=${PORT_TAUNET_PLANE:-29584}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) taunet plane-tau chain start" >> "$LOG"

# ---- 前置检查：面计划必须已全量建好 ----------------------------------------
for d in data/pcq_cache_pairs132k_pplanes data/pcq_cache_v2_pplanes; do
  if [ ! -f "$d/plane_stats.json" ]; then
    echo "[chain] ABORT: $d 未建好" >> "$LOG"
    exit 1
  fi
done

# ---- stage1: 训练 20k（watchdog + last.pt 续训） ---------------------------
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: plane-tau 20k start" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 120
    continue
  fi
  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) plane-tau training finished" >> "$LOG"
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
    --plane-plans data/pcq_cache_pairs132k_pplanes \
    --out-dir "$OUT" \
    --val-mod 50 \
    --dim 256 --layers 4 --heads 4 --ffn-mult 2 \
    --rbf 16 --th-fourier 4 --spd-cap 8 \
    --max-dtau-deg 60.0 --rounds 0 --dropout 0.0 \
    --steps 20000 --batch-size 256 --lr 1e-3 \
    --weight-decay 0.0 --warmup 1000 --lambda-tau 0.0 \
    --mix-dft-prob 0.5 --atom-feat \
    --grad-clip 1.0 --ema-decay 0.999 --amp bf16 \
    --eval-every 500 --save-every 1000 --log-every 100 \
    --num-workers 16 --seed 42 \
    $CKPT >> "$OUT_LOG" 2>&1
  sleep 15
done

# ---- stage2: 官方口径补测（pcq_cache_v2 全量 73,257，RDKit 现场构象） --------
if [ ! -f "$OUT/eval_pcq_valid.json" ]; then
  echo "[chain] $(date +%F_%H:%M) stage2: official pcq valid eval start" >> "$LOG"
  $PY scripts/eval/eval_taunet_pcq.py \
      --ckpt "$OUT/last.pt" \
      --cache data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
      --plane-plans data/pcq_cache_v2_pplanes \
      --rounds 0 --batch-size 512 --num-workers 8 \
      >> "$OUT_LOG" 2>&1
  $PY scripts/eval/eval_taunet_pcq.py \
      --ckpt "$OUT/last.pt" --ema --tag ema \
      --cache data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
      --plane-plans data/pcq_cache_v2_pplanes \
      --rounds 0 --batch-size 512 --num-workers 8 \
      >> "$OUT_LOG" 2>&1
  echo "[chain] $(date +%F_%H:%M) stage2: official eval done" >> "$LOG"
fi

echo "[chain] $(date +%F_%H:%M) taunet plane-tau chain all done" >> "$LOG"
