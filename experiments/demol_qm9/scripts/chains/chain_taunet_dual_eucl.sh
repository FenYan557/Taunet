#!/bin/bash
# Chain: TauNet 双图 + 欧氏3D特征面间角修正器（taunet_dual_eucl）—— 12-08
# 用户拍板"②欧氏3D特征"破 idiosyncratic 信息墙（§56 讨论：模型对非共轭角
# "不知道要修"，根因是拓扑输入缺穿空间三维信息）。= taunet_dual_msk（§56，
# 官方178.91）基础上**只加一个变量 --eucl-feat**：原子图 self-attn 偏置加
# 欧氏距离 RBF（活动输入几何的穿空间原子对距离，0..5Å，16 基，proj zero-init），
# 补拓扑 SPD 看不到的非键三维上下文（位阻/氢键/穿空间共轭）。其余逐项同
# dual_msk：双图 atom_graph + 面间角 plane_tau + plane_dir_dft + msk + mix50
# + atom-feat + cap60→30 + dim256×4L×4头ffn2 + 20k步 batch256×2 lr1e-3
# warmup1000 λτ20λgap1 rounds3 EMA0.999 bf16 seed42 pairs132k+pplanes。
# ⚠️ 相对 dual_msk 单变量（eucl_feat），归因干净。判据：非共轭角 predicted-true
#   斜率是否抬起、val B−A 能否超 dual_msk −12.6、DFT 裁判几何修正能否 <154.13
#   （若几何质量真改善＝穿空间信息破了 idiosyncratic 墙；若只表示侧改善＝
#   欧氏特征仍是表示增强而非几何修正）。
# 裁判 = runs/pcq_lora_dft132k2x/best.pt（全 DFT 训练 DeMol）。
# Usage: tmux new-session -d -s taunet_eucl bash /home/donghui/yangsensen/chem-lora/demol_qm9/scripts/chains/chain_taunet_dual_eucl.sh
# （启动前把 $LOG / $OUT_LOG 加进本机 alert_bridge WATCHES！）
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
TR=~/yangsensen/venvs/demol/bin/torchrun
PY=~/yangsensen/venvs/demol/bin/python
export PYTHONPATH=$PWD
LOG=runs/chain_taunet_dual_eucl.log
OUT=runs/taunet_dual_eucl
OUT_LOG=runs/taunet_dual_eucl.log
PORT=${PORT_TAUNET_EUCL:-29591}
MAX_FAILS=6

mkdir -p runs
: >> "$LOG"
echo "[chain] $(date +%F_%H:%M) taunet dual_eucl chain start" >> "$LOG"

for d in data/pcq_cache_pairs132k_pplanes data/pcq_cache_v2_pplanes; do
  if [ ! -f "$d/frag_meta.npy" ]; then
    echo "[chain] ABORT: $d 缺 frag_meta.npy" >> "$LOG"
    exit 1
  fi
done

# ---- stage1: 训练 20k（watchdog + last.pt 续训） ---------------------------
FAILS=0
echo "[chain] $(date +%F_%H:%M) stage1: dual_eucl 20k start" >> "$LOG"
while true; do
  if pgrep -f "torchru[n].*${PORT}" > /dev/null; then
    FAILS=0
    sleep 120
    continue
  fi
  if [ -f "$OUT/final_metrics.json" ]; then
    echo "[chain] $(date +%F_%H:%M) dual_eucl training finished" >> "$LOG"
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
    --mix-dft-prob 0.5 --atom-feat --atom-graph --eucl-feat \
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
FIX=data/pcq_cache_v2_planefix_dual_eucl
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

echo "[chain] $(date +%F_%H:%M) taunet dual_eucl chain all done" >> "$LOG"