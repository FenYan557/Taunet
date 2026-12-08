#!/bin/bash
# 等 commercial 推理链结束后自动启动 SFT 正式训练。
# 用法: tmux new-session -d -s sftchain 'bash scripts/wait_and_sft.sh'
cd ~/yangsensen/chem-lora/demol_qm9

echo "[wait] 等待 commercial 会话结束..."
while tmux has-session -t commercial 2>/dev/null; do sleep 60; done

if grep -q "全部完成" runs/commercial_rest.log 2>/dev/null; then
  echo "[wait] commercial 正常完成，启动 SFT"
else
  echo "[wait] commercial 日志无完成标志，仍继续（人工事后检查）"
fi

rm -rf runs/pcq_sft_mix
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
~/yangsensen/venvs/demol/bin/torchrun --nproc_per_node=4 --master_port=29507 \
  scripts/run_pcq_finetune.py --preset paper --no-lora \
  --pretrained runs/pretrain_paper/ema_model.pt \
  --cache-dir data/pcq_cache_mix --out-dir runs/pcq_sft_mix \
  --set-train batch_size=128 --set-train total_steps=10000 \
  --set-train lr=5e-5 --set-train amp=bf16 --set-train eval_every=500 \
  --num-workers 8 >> runs/pcq_sft_mix.log 2>&1

echo "[wait] SFT 结束"
