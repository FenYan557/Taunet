#!/bin/bash
# Chain: TauNet 双图面间角修正器（taunet_dual_msk）—— 2026-12-08 用户拍板
# "加入原图（原子图）双图，修二面角（=面间角），双图同时更新，退火简单推一推
#  不要太小让它大胆修，tau 只负责修 rdk，用 demol 评测"。
# 基线 = planecorr_mskanneal（§55：面间角 + DFT 定方向 + msk + cap60→10，
# 官方 181.6，DFT 裁判修正 154.26）。本臂相对 mskanneal 只动两个变量：
#   ① 双图：atom_graph=True —— 键图 self-attn + 原子图 self-attn + 双向
#      cross-attn（关联偏置），两图逐层协同更新（_encode_dual，DeMol 式拓扑）；
#      gap/Δτ 头仍读键图（与单图同口径）。原子图给修正器原子中心环境/电子
#      上下文（位阻/氢键/穿空间共轭），补单键图丢掉的非键三维信息。
#   ② 大胆修：限幅余弦退火 60°→30°（--dtau-cap-end-deg 30，gentle，终态仍
#      允许 30° 大修；mskanneal 60→10 太保守，中段 B−A −11.3 > 终态 −8.5）。
# 保留：plane_tau=True（面间角商空间，躲 §48 手性噪声）、plane_dir_dft=True
#   （方向固定 −sign(wrap_p180 θ) 指向共面，幅度 sigmoid×cap 可学）、
#   msk（轨道 loss 只算 RDKit 输入，§53 零和修复）、mix50、atom-feat。
# 裁判 = runs/pcq_lora_dft132k2x/best.pt（全 DFT 训练 DeMol）。
# ⚠️ 相对 mskanneal 两变量（双图 / cap30），归因需注明；若出收益可拆单变量。
# 预期判据：val B−A 比 mskanneal −8.5 更大（大胆 cap）、DFT 裁判修正版
#   < 154.26（双图 + 大胆 cap 是否抬系统性收益上限）；官方绝对值能否逼近 178。
#
# 配置（显式声明，红线 §35；与 mskanneal config.json 逐项一致，差异仅
#   --atom-graph / --dtau-cap-end-deg 30.0 两处）：
#   数据   pairs132k train carve（val_mod 50，val=2,643 对）+ 面计划
#          data/pcq_cache_pairs132k_pplanes（59,330 面间键，两域质量门）
#   模型   键图+原子图双 transformer dim=256 x 4 层 x 4 头 ffn=2；
#          键型+键长 RBF(16)+端点原子类嵌入(16,atom_feat)+Fourier(4) 键角 bias
#          +SPD bias(cap8)+same_plane 偏置；原子图 SPD bias + 键↔原子 cross-attn；
#          tau_proj 输入 11 维 [cos2θ,sin2θ 有符号,desc x8,is_plane]；
#          幅度头 zero-init（sigmoid(0)=0.5 起步半幅）；rounds=3
#   训练   steps=20000 batch=256x2 卡（全局 512）lr=1e-3（warmup 1000 线性->0）
#          bf16，EMA 0.999，grad clip 1.0，wd 0，lambda_tau=20 lambda_gap=1，
#          mix-dft-prob 0.5，限幅余弦退火 60°->30°
#   评测   训练 eval_every=500 四臂 A/B/C/D + 轨道残差；终态 EMA/last rounds0..3
#          -> final_metrics.json（终态限幅 30°）；stage2 官方 pcq_cache_v2 全量
#          73,257（面计划 data/pcq_cache_v2_pplanes，EMA+last rounds 0 3）；
#          stage3 apply_plane_corrector sanity（轨道残差/RMSD/手术自校验）+
#          correct -> data/pcq_cache_v2_planefix_dual_msk；stage4 DFT 裁判评修正版
#          （基线 RDKit 158.27 / mskanneal 修 154.26 见 §55）。
#
# Usage: tmux new-session -d -s taunet_dual bash /home/donghui/yangsensen/chem-lora/demol_qm9/scripts/chains/chain_taunet_dual_msk.sh
# （启动前把 $LOG / $OUT_LOG 加进本机 alert_bridge WATCHES！）
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
TR=~/yangsensen/venvs/demol/bin/torchrun
PY=~/yangsensen/venvs/demol/bin/python
export PYTHONPATH=$PWD
LOG=runs/chain_taunet_dual_msk.log
OUT=runs/taunet_dual_msk
OUT_LOG=runs/taunet_dual_msk.log
PORT=${PORT_TAUNET_DUAL:-29590}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) taunet dual_msk chain start" >> "$LOG"

# ---- 前置检查：面计划必须已全量建好（含 frag_meta） -------------------------
for d in data/pcq_cache_pairs132k_pplanes data/pcq_cache_v2_pplanes; do
  if [ ! -f "$d/frag_meta.npy" ]; then
    echo "[chain] ABORT: $d 缺 frag_meta.npy" >> "$LOG"
    exit 1
  fi
done

# ---- stage1: 训练 20k（watchdog + last.pt 续训） ---------------------------
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: dual_msk 20k start" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 120
    continue
  fi
  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) dual_msk training finished" >> "$LOG"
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
    --max-dtau-deg 60.0 --dtau-cap-end-deg 30.0 --plane-dir-dft \
    --rounds 3 --dropout 0.0 \
    --steps 20000 --batch-size 256 --lr 1e-3 \
    --weight-decay 0.0 --warmup 1000 \
    --lambda-tau 20.0 --lambda-gap 1.0 \
    --mix-dft-prob 0.5 --atom-feat --atom-graph \
    --grad-clip 1.0 --ema-decay 0.999 --amp bf16 \
    --eval-every 500 --save-every 1000 --log-every 100 \
    --num-workers 16 --seed 42 \
    $CKPT >> "$OUT_LOG" 2>&1
  sleep 15
done

# ---- stage2: 官方口径补测（pcq_cache_v2 全量 73,257，面间角模式） ------------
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

# ---- stage3: 面间角修正器坐标级应用（EMA；sanity + 修正版 cache） ------------
if [ ! -f "$OUT/plane_corrector_sanity.json" ]; then
  echo "[chain] $(date +%F_%H:%M) stage3: plane corrector sanity start" >> "$LOG"
  $PY scripts/eval/apply_plane_corrector.py --mode sanity \
      --ckpt "$OUT/last.pt" --ema >> "$OUT_LOG" 2>&1
fi
FIX=data/pcq_cache_v2_planefix_dual_msk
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

echo "[chain] $(date +%F_%H:%M) taunet dual_msk chain all done" >> "$LOG"