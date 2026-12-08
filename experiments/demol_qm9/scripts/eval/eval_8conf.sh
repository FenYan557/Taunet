#!/bin/bash
# 8-conformer valid evaluation pipeline:
#   1. split valid_rdkit_k8.jsonl.gz by conf_id into 8 jsonl files
#   2. featurize each into data/pcq_cache_valid_c{cid}
#   3. predict each with a checkpoint -> CSV (subset_idx, gap_pred)
#   4. join on subset_idx: per-conformer MAE spread + ensemble MAE
#
# usage: bash scripts/eval_8conf.sh <ckpt> <tag>
set -e
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python
CKPT=$1
TAG=$2

echo "=== [1/4] split by conf_id ==="
$PY - <<'EOF'
import gzip, json, os

src = "data/pcq/valid_rdkit_k8.jsonl.gz"
outs = {}
for cid in range(8):
    p = f"data/pcq/valid_rdkit_c{cid}.jsonl.gz"
    if not os.path.exists(p):
        outs[cid] = gzip.open(p, "wt")
n = 0
with gzip.open(src, "rt") as fh:
    for line in fh:
        if not outs:
            break
        cid = json.loads(line)["conf_id"]
        if cid in outs:
            outs[cid].write(line)
            n += 1
for w in outs.values():
    w.close()
print(f"split done, wrote {n}")
EOF

echo "=== [2/4] featurize 8 caches ==="
for cid in 0 1 2 3 4 5 6 7; do
  if [ ! -f data/pcq_cache_valid_c${cid}/cache_stats.json ]; then
    $PY scripts/preprocess_pcq.py \
        --train-jsonl data/pcq/valid_rdkit_c${cid}.jsonl.gz \
        --cache-dir data/pcq_cache_valid_c${cid} --workers 48
  fi
done

echo "=== [3/4] predict each conformer ==="
mkdir -p runs/conf_eval
for cid in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=0 $PY scripts/predict_pcq.py \
      --ckpt "$CKPT" --cache-dir data/pcq_cache_valid_c${cid} \
      --split train --out runs/conf_eval/pred_${TAG}_c${cid}.csv \
      --batch-size 256 --max-atoms 60
done

echo "=== [4/4] join + stats ==="
$PY - "$TAG" <<'EOF'
import sys
import csv
import numpy as np

tag = sys.argv[1]

# ground truth from valid_smiles.csv (idx, smiles, y)
gt = {}
with open("data/pcq/valid_smiles.csv") as fh:
    r = csv.DictReader(fh)
    cols = {c.lower(): c for c in r.fieldnames}
    icol, ycol = cols.get("idx"), cols.get("y", cols.get("gap"))
    for row in r:
        gt[int(row[icol])] = float(row[ycol])

preds = {}
for cid in range(8):
    with open(f"runs/conf_eval/pred_{tag}_c{cid}.csv") as fh:
        r = csv.DictReader(fh)
        preds[cid] = {int(row["subset_idx"]): float(row["gap_pred_ev"])
                      for row in r}

common = sorted(set(gt) & set.intersection(*[set(p) for p in preds.values()]))
print(f"n_common = {len(common)}")
y = np.array([gt[i] for i in common])
maes = []
for cid in range(8):
    p = np.array([preds[cid][i] for i in common])
    mae = float(np.abs(p - y).mean())
    maes.append(mae)
    print(f"  conf{cid}: MAE = {mae*1000:.1f} meV")
print(f"per-conf MAE: mean={np.mean(maes)*1000:.1f} "
      f"min={np.min(maes)*1000:.1f} max={np.max(maes)*1000:.1f} meV")
P = np.array([[preds[cid][i] for i in common] for cid in range(8)])
ens = P.mean(axis=0)
print(f"ENSEMBLE-8 MAE = {float(np.abs(ens - y).mean())*1000:.2f} meV")
# 运气成分: 单构象最好 vs 最差 的差距就是"随机选一个构象"的风险范围
EOF

echo "=== ALL DONE ==="
