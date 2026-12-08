#!/bin/bash
# 冒烟：planecorr_mskanneal 新机制（DFT 定方向 + 余弦退火 + msk）60 步小样。
# 验收：无 NaN/Traceback；dtau_abs 显著 >0（方向固定头必须会动）；
# [train] 行带 cap=...deg 且从 ~60 退火到 ~10；[eval] 四臂正常打印。
cd ~/yangsensen/chem-lora/demol_qm9 || exit 1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
~/yangsensen/venvs/demol/bin/torchrun --nproc_per_node=2 --master_port=29599 \
  scripts/train/run_taunet.py \
  --cache data/pcq_cache_pairs132k \
  --dftpos data/pcq/pairs132k_dftpos.npz \
  --plans data/pcq_cache_pairs132k_plans \
  --plane-plans data/pcq_cache_pairs132k_pplanes \
  --out-dir runs/taunet_pmska_smoke \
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
  --num-workers 8 --seed 42 --smoke \
  > runs/taunet_pmska_smoke.log 2>&1
echo "[smoke] exit=$? $(date +%F_%H:%M)" >> runs/taunet_pmska_smoke.log