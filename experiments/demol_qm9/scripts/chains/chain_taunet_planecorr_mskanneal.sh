#!/bin/bash
# Chain: TauNet 面间角修正器 v4（planecorr_mskanneal）—— 2026-12-08 用户拍板
# 三合一（学长方案 + msk + DFT 裁判）：
#   ① DFT 定方向：修正方向固定 = DFT 系统偏好 −sign(wrap_p180 θ)（§53：
#      全部六类面型 DFT 都更共面 −4.0~−11.5°），模型只学步长幅度
#      sigmoid(head)∈[0,1]×限幅（--plane-dir-dft）；
#   ② 步长余弦退火：每轮限幅 60°→10° 随训练步数余弦退火
#      （--dtau-cap-end-deg 10.0，"先大修一下，再慢慢变小"）；
#   ③ msk：轨道 loss 只算 RDKit 输入样本（tau_sup_mask，§53 零和修复），
#      gap loss 不动保留 mix50 覆盖收益。
# 对照 = runs/taunet_planecorr_sgn（官方 181.07，修正零动作）。
# ⚠️ 相对 sgn 有三个变量（掩码/方向/退火，用户拍板合并）；若出收益，
# 归因需补单变量臂。预期判据：dtau_err 14.9°→~13°（系统性成分兑现），
# dtau_abs 显著 >0（方向固定+幅度可学，塌零均衡被破坏）。
# 裁判 = runs/pcq_lora_dft132k2x/best.pt（全 DFT 训练：DFT cache LoRA，
# 骨干 pretrain_qm9_m3d 多任务口径；用户新要求"评测只用 dft 训练的 demol"）。
#
# 配置（显式声明，红线 §35；与 taunet_planecorr_sgn config.json 逐项一致，
# 差异仅 --plane-dir-dft / --dtau-cap-end-deg 10.0 / tau_sup_mask 三处）：
#   数据   pairs132k train carve（行位次 1/50 切 val，val=2,643 分子对）
#          面计划 data/pcq_cache_pairs132k_pplanes（含 frag_meta，12-08 重建，
#          两域质量门，59,330 面间键）
#   模型   键图 transformer dim=256 x 4 层 x 4 头 ffn=2（~2.3M）；
#          键型 + 键长 RBF(16) + 端点原子类嵌入(16) / Fourier(4) 键角 bias /
#          SPD bias(cap 8) + same_plane 偏置；tau_proj 输入 11 维
#          [cos2θ,sin2θ 有符号,desc x8,is_plane]；幅度头 zero-init
#          （sigmoid(0)=0.5 起步 = 限幅一半）；rounds=3；gap 头 masked-mean+linear
#   训练   steps=20000 batch=256x2 卡（全局 512）lr=1e-3（线性 warmup 1000
#          -> 0）bf16 autocast，EMA 0.999，grad clip 1.0，wd 0，
#          lambda_tau=20 lambda_gap=1；--mix-dft-prob 0.5；
#          限幅余弦退火 60°->10°（cap(t)=10+50*(1+cos(pi*t/20000))/2）
#   评测   四臂 A/B/C/D + 轨道残差/地板，eval_every=500（raw，当前限幅）；
#          训练完 EMA/last 双读数 rounds 0..3 -> final_metrics.json（终态限幅 10°）；
#          stage2 官方口径 pcq_cache_v2 全量 73,257（EMA+last, rounds 0 3，
#          面计划 data/pcq_cache_v2_pplanes 单域质量门）；
#          stage3 修正器坐标级应用（EMA）：sanity（pairs val 轨道残差/RMSD/
#          手术自校验）+ correct -> data/pcq_cache_v2_planefix_mskanneal；
#          stage4 DFT 裁判评修正版 cache（基线 RDKit/planefix 读数见
#          runs/judge_dft132k2x.log，judge_dft132k2x.sh 先行）。
#
# Usage: tmux new-session -d -s taunet_pmska 'bash scripts/chains/chain_taunet_planecorr_mskanneal.sh'
# （启动前把 $LOG / $OUT_LOG 加进本机 alert_bridge 的 WATCHES！）
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
TR=~/yangsensen/venvs/demol/bin/torchrun
PY=~/yangsensen/venvs/demol/bin/python
export PYTHONPATH=$PWD   # eval_pcq_lora.py 无 sys.path 自举，需显式
LOG=runs/chain_taunet_planecorr_mskanneal.log
OUT=runs/taunet_planecorr_mskanneal
OUT_LOG=runs/taunet_planecorr_mskanneal.log
PORT=${PORT_TAUNET_PMSKA:-29589}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) taunet planecorr_mskanneal chain start" >> "$LOG"

# ---- 前置检查：面计划必须已全量建好（含 frag_meta） -------------------------
for d in data/pcq_cache_pairs132k_pplanes data/pcq_cache_v2_pplanes; do
  if [ ! -f "$d/frag_meta.npy" ]; then
    echo "[chain] ABORT: $d 缺 frag_meta.npy（需 12-08 后重建）" >> "$LOG"
    exit 1
  fi
done

# ---- stage1: 训练 20k（watchdog + last.pt 续训） ---------------------------
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: planecorr_mskanneal 20k start" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 120
    continue
  fi
  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) planecorr_mskanneal training finished" >> "$LOG"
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
    --max-dtau-deg 60.0 --dtau-cap-end-deg 10.0 --plane-dir-dft \
    --rounds 3 --dropout 0.0 \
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

# ---- stage3: 修正器坐标级应用（EMA；sanity + 修正版 cache） -----------------
if [ ! -f "$OUT/plane_corrector_sanity.json" ]; then
  echo "[chain] $(date +%F_%H:%M) stage3: plane corrector sanity start" >> "$LOG"
  $PY scripts/eval/apply_plane_corrector.py --mode sanity \
      --ckpt "$OUT/last.pt" --ema >> "$OUT_LOG" 2>&1
fi
FIX=data/pcq_cache_v2_planefix_mskanneal
if [ ! -d "$FIX" ]; then
  echo "[chain] $(date +%F_%H:%M) stage3: plane corrector correct start" >> "$LOG"
  $PY scripts/eval/apply_plane_corrector.py --mode correct \
      --ckpt "$OUT/last.pt" --ema \
      --cache data/pcq_cache_v2 --plans data/pcq_cache_v2_plans \
      --plane-plans data/pcq_cache_v2_pplanes \
      --out "$FIX" >> "$OUT_LOG" 2>&1
fi

# ---- stage4: DFT 裁判（pcq_lora_dft132k2x/best.pt）评修正版几何 -------------
if [ ! -f "$OUT/judge_dft.done" ]; then
  echo "[chain] $(date +%F_%H:%M) stage4: DFT judge on $FIX start" >> "$LOG"
  CUDA_VISIBLE_DEVICES=0 $PY scripts/eval/eval_pcq_lora.py \
      --ckpt runs/pcq_lora_dft132k2x/best.pt \
      --cache-dir "$FIX" --split val --batch-size 256 \
      >> "$OUT_LOG" 2>&1 \
    && touch "$OUT/judge_dft.done"
  echo "[chain] $(date +%F_%H:%M) stage4: DFT judge done" >> "$LOG"
fi

echo "[chain] $(date +%F_%H:%M) taunet planecorr_mskanneal chain all done" >> "$LOG"