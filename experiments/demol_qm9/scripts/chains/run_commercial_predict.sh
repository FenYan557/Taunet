#!/bin/bash
# 商用分子库（三库合并去重版）gap 批量推理管线：
#   smi -> RDKit 构象 -> 特征化 -> 混合LoRA best.pt 推理 -> top100 min/max
# 用法: bash scripts/run_commercial_predict.sh 2>&1 | tee runs/commercial_predict.log
set -e
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python
SMI=/home/donghui/lichongrong/huangzhiyue/ep_agent_scraper/output/09_三库合并_去重唯一SMILES.smi

mkdir -p data/commercial

echo "=== [1/5] smi -> csv（保留名称映射）==="
$PY - "$SMI" <<'EOF'
import csv, io, sys

src = sys.argv[1]
n = 0
with io.open(src, encoding="utf-8-sig", errors="replace") as fh, \
     open("data/commercial/library.csv", "w", newline="", encoding="utf-8") as out, \
     open("data/commercial/names.csv", "w", newline="", encoding="utf-8") as names:
    w = csv.writer(out)
    wn = csv.writer(names)
    w.writerow(["idx", "smiles", "y"])
    wn.writerow(["idx", "smiles", "name"])
    for line in fh:
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        smi = parts[0].strip()
        name = parts[1].strip() if len(parts) > 1 else ""
        w.writerow([n, smi, 0.0])
        wn.writerow([n, smi, name])
        n += 1
print(f"{n} molecules")
EOF

echo "=== [2/5] RDKit 构象生成 ==="
$PY scripts/gen_pcq_valid_conformers.py \
    --smiles-file data/commercial/library.csv \
    --out data/commercial/library_rdkit.jsonl.gz \
    --workers 48

echo "=== [3/5] 特征化 ==="
$PY scripts/preprocess_pcq.py \
    --train-jsonl data/commercial/library_rdkit.jsonl.gz \
    --cache-dir data/commercial_cache

echo "=== [4/5] 推理（混合LoRA best.pt, 149.5 meV）==="
$PY scripts/predict_pcq.py \
    --ckpt runs/pcq_lora_mix/best.pt \
    --cache-dir data/commercial_cache --split train \
    --out runs/commercial_pred.csv

echo "=== [5/5] 排名 -> top100 min/max ==="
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
print(f"predicted {len(preds)} molecules; "
      f"gap range {preds[0][0]:.3f} .. {preds[-1][0]:.3f} eV")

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
