"""Generate demol_qm9 config registry from _cfgdump.json (server runs/*/config.json dump).

Refresh pipeline:
  1) dump configs on server via sshx -> %TEMP%/cfgdump_raw.txt
  2) python m3d/parse_cfgdump.py %TEMP%/cfgdump_raw.txt demol_qm9/_cfgdump.json
  3) python m3d/make_config_registry.py
"""
import json
import io
import sys
import os

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUMP = os.path.join(ROOT, "demol_qm9", "_cfgdump.json")
OUT = os.path.join(ROOT, "demol_qm9", "配置速查表.md")

data = json.load(open(DUMP, encoding="utf-8"))


def g(row, *keys, default=""):
    for k in keys:
        if k in row and row[k] is not None:
            v = row[k]
            if isinstance(v, float) and v == int(v):
                v = int(v)
            return str(v)
    return default


def short(path):
    if not path:
        return ""
    return str(path).replace("/home/donghui/yangsensen/chem-lora/demol_qm9/", "")


lines = []
lines.append("# 配置速查表（自动生成，勿手改）")
lines.append("")
lines.append("唯一权威 = 服务器各 run 目录的 config.json。本表由 m3d/make_config_registry.py "
             "从服务器实时 dump 生成；引用任何实验配置前，若与记忆或叙述文档冲突，以本表为准。")
lines.append("红线：对照组配置以此表为准；新链条必须显式写出全部关键字段（experiment_log §35 教训）。")
lines.append("")
lines.append("| run | stage | n_layers | d_atom | targets | total_steps | lr | batch x accum | patience | cache | pretrained |")
lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")

for name, row in data:
    tgt = g(row, "target", "loss.prop_mode")
    ti = g(row, "loss.target_indices")
    if ti and ti not in ("None", ""):
        tgt = tgt + "[" + ti + "]"
    lora = row.get("lora")
    if isinstance(lora, dict):
        stage = g(row, "stage", default="?") + " / lora r=" + str(lora.get("rank"))
    else:
        stage = g(row, "stage", default="?")
    lines.append("| {} | {} | {} | {} | {} | {} | {} | {} x {} | {} | {} | {} |".format(
        name, stage,
        g(row, "model.n_layers"), g(row, "model.d_atom"),
        tgt, g(row, "train.total_steps"), g(row, "train.lr"),
        g(row, "train.batch_size"), g(row, "train.accum_steps", default="1"),
        g(row, "train.early_stop_patience", default="-"),
        short(g(row, "cache_dir")), short(g(row, "pretrained")),
    ))

lines.append("")
lines.append("## 备注")
lines.append("")
lines.append("- targets=all 的 run 是 11-29 之前的多任务 prop 头口径（QM9 12 性质；M3D 仅 4 列有效），"
             "引用其数字必须注明，与论文 prop=仅 gap 不一致。")
lines.append("- 完整字段见同目录 _cfgdump.json（每个 run 的全部扁平化配置）。")

open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("written:", OUT, "rows:", len(data))
