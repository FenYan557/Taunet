#!/bin/bash
# 分块推理商用库：4 卡并行、每卡 batch 64、每块 2 万条、单块 15 分钟超时。
# 已存在的块自动跳过（可反复跑补齐失败块）。
# 用法: tmux new-session -d -s predict 'bash scripts/predict_chunks.sh'
cd ~/yangsensen/chem-lora/demol_qm9
PY=~/yangsensen/venvs/demol/bin/python
mkdir -p runs/commercial_chunks

TOTAL=251277
CHUNK=20000
NCHUNK=$(( (TOTAL + CHUNK - 1) / CHUNK ))

run_chunk() {
  local i=$1 gpu=$2
  local s=$((i * CHUNK))
  local out=runs/commercial_chunks/pred_$(printf %02d $i).csv
  [ -s "$out" ] && { echo "[skip] chunk $i 已存在"; return; }
  echo "=== chunk $i: skip=$s gpu=$gpu ==="
  CUDA_VISIBLE_DEVICES=$gpu PYTORCH_ALLOC_CONF=expandable_segments:True \
  timeout 900 $PY scripts/predict_pcq.py \
    --ckpt runs/pcq_lora_mix/best.pt \
    --cache-dir data/commercial_cache --split train \
    --skip $s --limit $CHUNK --batch-size 64 --max-atoms 60 \
    --out "$out" 2>&1 | tail -3
  if [ -s "$out" ]; then
    echo "[ok  ] chunk $i (gpu $gpu)"
  else
    echo "[warn] chunk $i 失败/超时，跳过（损失 $CHUNK 条）"
  fi
}

for i in $(seq 0 $((NCHUNK - 1))); do
  run_chunk $i $((i % 4)) &
  while [ "$(jobs -r | wc -l)" -ge 4 ]; do sleep 5; done
done
wait

echo "=== 合并 + top100 ==="
$PY - <<'EOF'
import csv, glob

names = {}
with open("data/commercial/names.csv", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        names[int(row["idx"])] = (row["smiles"], row["name"])

preds = []
for path in sorted(glob.glob("runs/commercial_chunks/pred_*.csv")):
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            smi, name = names.get(int(row["subset_idx"]), ("?", "?"))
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

echo "=== 推理全部完成 ==="
