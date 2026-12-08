#!/bin/bash
# 冒烟：双图面间角 + DFT 定方向 + msk + cap60→30 退火 60 步，
# 验证双图前向/掩码/退火不崩、dtau_abs>0（塌零均衡破坏）。
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
TR=~/yangsensen/venvs/demol/bin/torchrun
export PYTHONPATH=$PWD
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
$TR --nproc_per_node=2 --master_port=29598 \
  scripts/train/run_taunet.py \
  --cache data/pcq_cache_pairs132k \
  --dftpos data/pcq/pairs132k_dftpos.npz \
  --plans data/pcq_cache_pairs132k_plans \
  --plane-plans data/pcq_cache_pairs132k_pplanes \
  --out-dir runs/taunet_dual_smoke \
  --val-mod 50 \
  --dim 256 --layers 4 --heads 4 --ffn-mult 2 \
  --rbf 16 --th-fourier 4 --spd-cap 8 \
  --max-dtau-deg 60.0 --dtau-cap-end-deg 30.0 --plane-dir-dft \
  --rounds 3 --steps 60 --batch-size 256 --lr 1e-3 \
  --warmup 1000 --lambda-tau 20.0 --lambda-gap 1.0 \
  --mix-dft-prob 0.5 --atom-feat --atom-graph \
  --grad-clip 1.0 --ema-decay 0.999 --amp bf16 \
  --eval-every 30 --save-every 1000 --log-every 10 \
  --num-workers 8 --seed 42 --smoke > runs/taunet_dual_smoke.log 2>&1
echo "[smoke] exit=$?" >> runs/taunet_dual_smoke.log