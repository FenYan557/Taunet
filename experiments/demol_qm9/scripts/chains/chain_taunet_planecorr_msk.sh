#!/bin/bash
# Chain: TauNet 面间角修正器 v3（planecorr_msk）—— 2026-12-08 用户拍板：
# "只对 rdk 输入做 loss"。唯一变量 = 轨道 loss 掩码到 RDKit 输入样本
#（batch["tau_sup_mask"] = (~sw) & theta_tgt_mask），gap loss 不动。
# §53 死因：mix50 零和——DFT 半边目标≡输入、任何移动被罚，与 RDKit 半边
# 收益精确抵消（planecorr 0.011° / sgn 0.05° 塌零）；对照组 tauonly
#（mix=0，噪声目标）dtau_abs=27.9° 证明无 DFT 半边时修正器会动。
# 对照 = runs/taunet_planecorr_sgn（官方 181.07，修正零动作）。
# 相对 §49 plane-tau（纯表示臂，rounds=0/λτ=0，官方 179.5 平手）的增量：
#   ① 状态 = 有向面间角 θ（τ 空间精确可加，θ_new=θ+δ，手术已验证）；
#   ② 特征 = [cos2θ,sin2θ 有符号] + 面描述符 x8（尺寸/核心长/芳香/羰基）；
#   ③ 同面注意力偏置 same_plane（"模型能看到面"，用户定稿设计）；
#   ④ 监督 = 轨道 loss |α(θ_final)−α(θ_tgt)|，α=|wrap_p180 θ|（商空间坐标，
#      镜像/180° 周期/2 重翻面对称性由 loss 商掉，§48 口径层级终点）；
#   ⑤ rounds=3 链式修正（"第三相对第二"的相对量天然满足）。
# 成功判据：val 轨道残差 dtau_err_deg << 零动作地板 orbit_floor_deg
# （镜像盲 mean ~14.9° 量级，§48）；后续 DeMol 裁判复用 §50 管线。
#
# 配置（显式声明，红线 §35；与 taunet_planetau config.json 逐项一致，
# 仅 rounds 0->3 / lambda_tau 0->20 两个不同）：
#   数据   pairs132k train carve（行位次 1/50 切 val，val=2,643 分子对）
#          面计划 data/pcq_cache_pairs132k_pplanes（含 frag_meta，12-08 重建，
#          两域质量门，59,330 面间键）
#   模型   键图 transformer dim=256 x 4 层 x 4 头 ffn=2（~2.3M）；
#          键型 + 键长 RBF(16) + 端点原子类嵌入(16) / Fourier(4) 键角 bias /
#          SPD bias(cap 8) + same_plane 偏置；tau_proj 输入 11 维
#          [cos2θ,|sin2θ|,desc x8,is_plane]；Δτ 头 zero-init 限幅 ±60°/轮；
#          rounds=3；gap 头 masked-mean+linear
#   训练   steps=20000 batch=256x2 卡（全局 512）lr=1e-3（线性 warmup 1000
#          -> 0）bf16 autocast，EMA 0.999，grad clip 1.0，wd 0，
#          lambda_tau=20 lambda_gap=1；--mix-dft-prob 0.5（plane 模式 swap
#          换 theta_in/theta_tgt，mix 的 Δτ 失配瑕疵天然消失）
#   评测   四臂 A/B/C/D + 轨道残差/地板，eval_every=500（raw）；
#          训练完 EMA/last 双读数 rounds 0..3 -> final_metrics.json；
#          stage2 官方口径补测 pcq_cache_v2 全量 73,257（EMA+last, rounds 0 3，
#          面计划 data/pcq_cache_v2_pplanes 单域质量门，12-08 重建）
#
# Usage: tmux new-session -d -s taunet_pmsk 'bash scripts/chains/chain_taunet_planecorr_msk.sh'
# （启动前把 $LOG / $OUT_LOG 加进本机 alert_bridge 的 WATCHES！）
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
TR=~/yangsensen/venvs/demol/bin/torchrun
PY=~/yangsensen/venvs/demol/bin/python
LOG=runs/chain_taunet_planecorr_msk.log
OUT=runs/taunet_planecorr_msk
OUT_LOG=runs/taunet_planecorr_msk.log
PORT=${PORT_TAUNET_PMSK:-29588}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) taunet planecorr_msk chain start" >> "$LOG"

# ---- 前置检查：面计划必须已全量建好（含 frag_meta） -------------------------
for d in data/pcq_cache_pairs132k_pplanes data/pcq_cache_v2_pplanes; do
  if [ ! -f "$d/frag_meta.npy" ]; then
    echo "[chain] ABORT: $d 缺 frag_meta.npy（需 12-08 后重建）" >> "$LOG"
    exit 1
  fi
done

# ---- stage1: 训练 20k（watchdog + last.pt 续训） ---------------------------
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: planecorr_msk 20k start" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 120
    continue
  fi
  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) planecorr_msk training finished" >> "$LOG"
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
    --max-dtau-deg 60.0 --rounds 3 --dropout 0.0 \
    --steps 20000 --batch-size 256 --lr 1e-3 \
    --weight-decay 0.0 --warmup 1000 \
    --lambda-tau 20.0 --lambda-gap 1.0 \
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
      --rounds 0 3 --batch-size 512 --num-workers 8 \
      >> "$OUT_LOG" 2>&1
  $PY scripts/eval/eval_taunet_pcq.py \
      --ckpt "$OUT/last.pt" --ema --tag ema \
      --cache data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
      --plane-plans data/pcq_cache_v2_pplanes \
      --rounds 0 3 --batch-size 512 --num-workers 8 \
      >> "$OUT_LOG" 2>&1
  echo "[chain] $(date +%F_%H:%M) stage2: official eval done" >> "$LOG"
fi

echo "[chain] $(date +%F_%H:%M) taunet planecorr_msk chain all done" >> "$LOG"

