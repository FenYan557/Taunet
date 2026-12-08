#!/bin/bash
# Ablation cell 3: 132k molecules x 2 INDEPENDENT RDKit conformers (no DFT
# anywhere). Same molecules & ~same row budget as mix132k; isolates whether
# the second conformation must be DFT to help.
# Queues behind chain_dft264k (waits for its "all done").
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python
TR=~/yangsensen/venvs/demol/bin/torchrun

# wait for chain_dft132k2x (the run directly ahead in the queue)
echo "[chain] $(date +%H:%M:%S) waiting for chain_dft132k2x to finish..."
until grep -q "all done\|ABORT" runs/chain_dft132k2x.log 2>/dev/null; do sleep 120; done
if grep -q "ABORT" runs/chain_dft132k2x.log; then echo "[chain] ABORT: dft132k2x failed"; exit 1; fi
while pgrep -f "run_pcq_finetune.py" > /dev/null; do sleep 60; done

echo "[chain] $(date +%H:%M:%S) stage1: second RDKit conformer (seed 1000000)"
$PY scripts/build_pair_jsonl.py --seed-base 1000000 \
    --sdf data/pcq/pcqm4m-v2-train.sdf \
    --subset-csv data/pcq/subset132k_smiles.csv \
    --out data/pcq/train_132k_rdkit2.jsonl.gz \
    --sidecar data/pcq/pairs132k_dftpos_chk2.npz --workers 48 \
    || { echo "[chain] ABORT stage1"; exit 1; }

echo "[chain] $(date +%H:%M:%S) stage2: merge 2x RDKit + preprocess cache"
$PY - <<'EOF'
import gzip
n = 0
with gzip.open("data/pcq/train_subset_rdkit2x.jsonl.gz", "wt") as out:
    for src in ["data/pcq/pairs132k.jsonl.gz",
                "data/pcq/train_132k_rdkit2.jsonl.gz"]:
        with gzip.open(src, "rt") as fh:
            for line in fh:
                out.write(line)
                n += 1
print(f"{n} rows -> data/pcq/train_subset_rdkit2x.jsonl.gz")
EOF
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/pcq/train_subset_rdkit2x.jsonl.gz \
    --valid-jsonl data/pcq/valid_rdkit.jsonl.gz \
    --cache-dir data/pcq_cache_rdkit2x \
    || { echo "[chain] ABORT stage2"; exit 1; }

echo "[chain] $(date +%H:%M:%S) stage3: LoRA finetune (132k x 2 RDKit conf)"
PYTORCH_ALLOC_CONF=expandable_segments:True \
    $TR --nproc_per_node=4 scripts/run_pcq_finetune.py \
    --preset paper --pretrained runs/pretrain_qm9_m3d/ema_model.pt \
    --cache-dir data/pcq_cache_rdkit2x --out-dir runs/pcq_lora_rdkit2x \
    --set-train batch_size=128 --set-train total_steps=20000 \
    --set-train amp=bf16 --set-train eval_every=500 --num-workers 8 \
    || { echo "[chain] ABORT stage3"; exit 1; }
echo "[chain] $(date +%H:%M:%S) all done"
