#!/bin/bash
# 冒烟：双图 + 欧氏3D特征 + 面间角 + msk + cap60→30，60 步验证欧氏偏置前向不崩。
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
TR=~/yangsensen/venvs/demol/bin/torchrun
export PYTHONPATH=$PWD
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
$TR --nproc_per_node=2 --master_port=29597 \
  scripts/train/run_taunet.py \
  --cache data/pcq_cache_pairs132k \
  --dftpos data/pcq/pairs132k_dftpos.npz \
  --plans data/pcq_cache_pairs132k_plans \
  --plane-plans data/pcq_cache_pairs132k_pplanes \
  --out-dir runs/taunet_eucl_smoke \
  --val-mod 50 \
  --dim 256 --layers 4 --heads 4 --ffn-mult 2 \
  --rbf 16 --th-fourier 4 --spd-cap 8 \
  --max-dtau-deg 60.0 --dtau-cap-end-deg 30.0 --plane-dir-dft \
  --rounds 3 --steps 60 --batch-size 256 --lr 1e-3 \
  --warmup 1000 --lambda-tau 20.0 --lambda-gap 1.0 \
  --mix-dft-prob 0.5 --atom-feat --atom-graph --eucl-feat \
  --grad-clip 1.0 --ema-decay 0.999 --amp bf16 \
  --eval-every 30 --save-every 1000 --log-every 10 \
  --num-workers 8 --seed 42 --smoke > runs/taunet_eucl_smoke.log 2>&1
echo "[smoke] exit=$?" >> runs/taunet_eucl_smoke.log