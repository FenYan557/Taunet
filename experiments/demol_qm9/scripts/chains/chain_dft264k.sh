#!/bin/bash
# Ablation: same ROW budget as mix132k (132,396 mols x 2 conformers = 264,792
# rows) but all rows are DIFFERENT molecules with DFT conformations only.
# Separates "more molecules" from "dual conformation per molecule".
# Queues behind the running 210k mix LoRA (pgrep wait).
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python
TR=~/yangsensen/venvs/demol/bin/torchrun

echo "[chain] $(date +%H:%M:%S) waiting for running LoRA to finish..."
while pgrep -f "run_pcq_finetune.py" > /dev/null; do sleep 60; done

echo "[chain] $(date +%H:%M:%S) stage0: 264,792-mol subset (prefix of nested 280k)"
head -n 264793 subsets/pcq_chemb2_280k.csv > subsets/pcq_chemb2_264k.csv
N=$(($(wc -l < subsets/pcq_chemb2_264k.csv) - 1))
echo "[chain] 264k subset rows=$N"
if [ "$N" -ne 264792 ]; then echo "[chain] ABORT: subset $N != 264792"; exit 1; fi

echo "[chain] $(date +%H:%M:%S) stage1: DFT-only jsonl"
$PY scripts/build_pair_jsonl.py --emit-dft \
    --sdf data/pcq/pcqm4m-v2-train.sdf \
    --subset-csv subsets/pcq_chemb2_264k.csv \
    --out data/pcq/train_264k_dft.jsonl.gz \
    --sidecar data/pcq/pairs264k_dftpos_chk.npz --workers 48 \
    || { echo "[chain] ABORT stage1"; exit 1; }

echo "[chain] $(date +%H:%M:%S) stage2: preprocess cache"
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/pcq/train_264k_dft.jsonl.gz \
    --valid-jsonl data/pcq/valid_rdkit.jsonl.gz \
    --cache-dir data/pcq_cache_dft264k \
    || { echo "[chain] ABORT stage2"; exit 1; }

echo "[chain] $(date +%H:%M:%S) stage3: LoRA finetune (264k DFT-only)"
PYTORCH_ALLOC_CONF=expandable_segments:True \
    $TR --nproc_per_node=4 scripts/run_pcq_finetune.py \
    --preset paper --pretrained runs/pretrain_qm9_m3d/ema_model.pt \
    --cache-dir data/pcq_cache_dft264k --out-dir runs/pcq_lora_dft264k \
    --set-train batch_size=128 --set-train total_steps=20000 \
    --set-train amp=bf16 --set-train eval_every=500 --num-workers 8 \
    || { echo "[chain] ABORT stage3"; exit 1; }
echo "[chain] $(date +%H:%M:%S) all done"
