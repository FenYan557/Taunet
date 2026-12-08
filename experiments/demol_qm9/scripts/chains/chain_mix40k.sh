#!/bin/bash
# Chain: 40k chemberta2 subset -> RDKit+DFT jsonl pair -> mix cache (80k)
#        -> LoRA finetune (config identical to runs/pcq_lora_mix_m3d: 133.7).
# Question: can only 40k molecules (mix) still reach ~133 meV?
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python
TR=~/yangsensen/venvs/demol/bin/torchrun

echo "[chain] $(date +%H:%M:%S) stage0: check 40k subset"
N=$(($(wc -l < subsets/pcq_chemb2_40k.csv) - 1))
echo "[chain] 40k subset rows=$N"
if [ "$N" -lt 35000 ]; then echo "[chain] ABORT: subset only $N rows"; exit 1; fi

echo "[chain] $(date +%H:%M:%S) stage1a: DFT-side jsonl (no embedding)"
$PY scripts/build_pair_jsonl.py --emit-dft \
    --sdf data/pcq/pcqm4m-v2-train.sdf \
    --subset-csv subsets/pcq_chemb2_40k.csv \
    --out data/pcq/train_40k_dft.jsonl.gz \
    --sidecar data/pcq/pairs40k_dftpos_chk.npz --workers 48 \
    || { echo "[chain] ABORT stage1a"; exit 1; }

echo "[chain] $(date +%H:%M:%S) stage1b: RDKit-side jsonl (ETKDG+MMFF)"
$PY scripts/build_pair_jsonl.py \
    --sdf data/pcq/pcqm4m-v2-train.sdf \
    --subset-csv subsets/pcq_chemb2_40k.csv \
    --out data/pcq/train_40k_rdkit.jsonl.gz \
    --sidecar data/pcq/pairs40k_dftpos.npz --workers 48 \
    || { echo "[chain] ABORT stage1b"; exit 1; }

echo "[chain] $(date +%H:%M:%S) stage2: merge + preprocess cache"
$PY - <<'EOF'
import gzip
n = 0
with gzip.open("data/pcq/train_subset_mix40k.jsonl.gz", "wt") as out:
    for src in ["data/pcq/train_40k_dft.jsonl.gz",
                "data/pcq/train_40k_rdkit.jsonl.gz"]:
        with gzip.open(src, "rt") as fh:
            for line in fh:
                out.write(line)
                n += 1
print(f"{n} rows -> data/pcq/train_subset_mix40k.jsonl.gz")
EOF
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/pcq/train_subset_mix40k.jsonl.gz \
    --valid-jsonl data/pcq/valid_rdkit.jsonl.gz \
    --cache-dir data/pcq_cache_mix40k \
    || { echo "[chain] ABORT stage2"; exit 1; }

echo "[chain] $(date +%H:%M:%S) stage3: LoRA finetune (40k mix)"
PYTORCH_ALLOC_CONF=expandable_segments:True \
    $TR --nproc_per_node=4 scripts/run_pcq_finetune.py \
    --preset paper --pretrained runs/pretrain_qm9_m3d/ema_model.pt \
    --cache-dir data/pcq_cache_mix40k --out-dir runs/pcq_lora_mix40k \
    --set-train batch_size=128 --set-train total_steps=20000 \
    --set-train amp=bf16 --set-train eval_every=500 --num-workers 8 \
    || { echo "[chain] ABORT stage3"; exit 1; }
echo "[chain] $(date +%H:%M:%S) all done"
