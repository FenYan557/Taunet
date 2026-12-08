#!/bin/bash
# 商用库推理管线的后半段：特征化 -> 推理 -> top100。
# stderr 重定向到 /dev/null：RDKit 键感知失败的 C++ 堆栈会刷屏拖慢进程。
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python

echo "=== 特征化 ==="
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/commercial/library_rdkit.jsonl.gz \
    --cache-dir data/commercial_cache --workers 8 \
    --batch 500 --batch-timeout 20 2>/dev/null

echo "=== 推理 ==="
$PY scripts/predict_pcq.py \
    --ckpt runs/pcq_lora_mix/best.pt \
    --cache-dir data/commercial_cache --split train \
    --out runs/commercial_pred.csv 2>/dev/null

echo "=== top100 min/max ==="
$PY - <<'EOF'
import csv

names = {}
with open("data/commercial/names.csv", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        names[int(row["idx"])] = (row["smiles"], row["name"])

preds = []
with open("runs/commercial_pred.csv", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        idx = int(row["subset_idx"])
        smi, name = names.get(idx, ("?", "?"))
        preds.append((float(row["gap_pred_ev"]), name, smi))

preds.sort()
print(f"predicted {len(preds)}; range {preds[0][0]:.3f} .. {preds[-1][0]:.3f} eV")

for tag, rows in (("min100", preds[:100]), ("max100", preds[-100:])):
    out = f"runs/commercial_gap_{tag}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "name", "smiles", "gap_pred_ev"])
        for r, (p, name, smi) in enumerate(rows, 1):
            w.writerow([r, name, smi, f"{p:.4f}"])
    print(f"[ok  ] {out}  ({rows[0][0]:.3f} .. {rows[-1][0]:.3f} eV)")
EOF

echo "=== 全部完成 ==="
