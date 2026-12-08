#!/bin/bash
# Ablation (design fix): 132k molecules, DFT conformation DUPLICATED x2 =
# 264,792 rows -- exactly the mix132k row budget and molecule set, but no
# RDKit conformation anywhere. Isolates "row doubling" from "DFT+RDKit
# pairing". DFT jsonl already exists (train_subset_140k.jsonl.gz), so no
# SDF rescan needed.
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python
TR=~/yangsensen/venvs/demol/bin/torchrun

echo "[chain] $(date +%H:%M:%S) stage2: duplicate DFT jsonl + preprocess"
$PY - <<'EOF'
import gzip
n = 0
with gzip.open("data/pcq/train_subset_dft132k2x.jsonl.gz", "wt") as out:
    for _ in range(2):
        with gzip.open("data/pcq/train_subset_140k.jsonl.gz", "rt") as fh:
            for line in fh:
                out.write(line)
                n += 1
print(f"{n} rows -> data/pcq/train_subset_dft132k2x.jsonl.gz")
EOF
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/pcq/train_subset_dft132k2x.jsonl.gz \
    --valid-jsonl data/pcq/valid_rdkit.jsonl.gz \
    --cache-dir data/pcq_cache_dft132k2x \
    || { echo "[chain] ABORT stage2"; exit 1; }

echo "[chain] $(date +%H:%M:%S) stage3: LoRA finetune (132k DFT x2)"
PYTORCH_ALLOC_CONF=expandable_segments:True \
    $TR --nproc_per_node=4 scripts/run_pcq_finetune.py \
    --preset paper --pretrained runs/pretrain_qm9_m3d/ema_model.pt \
    --cache-dir data/pcq_cache_dft132k2x --out-dir runs/pcq_lora_dft132k2x \
    --set-train batch_size=128 --set-train total_steps=20000 \
    --set-train amp=bf16 --set-train eval_every=500 --num-workers 8 \
    || { echo "[chain] ABORT stage3"; exit 1; }
echo "[chain] $(date +%H:%M:%S) all done"
