"""Server->Codex alert bridge.

Polls the training-server watchdog logs over SSH; when new alert-worthy
events appear (errors, OOM, restarts, stage completions), fires a local
`codex exec` task so the event surfaces as a Codex thread in the app.

State (file offsets) is kept in alert_bridge_state.json next to this script.
Run in background:  python alert_bridge.py
Stop: delete alert_bridge.stop next to this script.
"""
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SSHX = os.path.join(HERE, "sshx.py")
PY = r"E:\anconda\envs\deeplearn\python.exe"
STATE = os.path.join(HERE, "alert_bridge_state.json")
STOP = os.path.join(HERE, "alert_bridge.stop")
LOG = os.path.join(HERE, "alert_bridge.log")

POLL_S = 600

# remote file -> regex of alert-worthy lines
WATCHES = {
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_corrector_geo_torsion.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error|MAE|tau_mean|rmsd",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/corrector_geo_torsion.log":
        r"OutOfMemoryError|Traceback|\[eval ",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_corrector_geo_xyz.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error|MAE|tau_mean|rmsd",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/corrector_geo_xyz.log":
        r"OutOfMemoryError|Traceback|\[eval ",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_coupled_gate20k.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error|MAE",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/coupled_rdkit8_L8_gate20k.log":
        r"OutOfMemoryError|Traceback|val loss=",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_unified_gate20k.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error|MAE",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/unified_L8_gate20k.log":
        r"OutOfMemoryError|Traceback|val loss=|dtau_deg",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_unified_gate20k_pcq.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error|MAE",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/unified_L8_pcq_gate20k.log":
        r"OutOfMemoryError|Traceback|val loss=|dtau_deg",
    # TauNet τ 网机制探针（12-04，chain_taunet_probe.sh）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_taunet_probe.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/taunet_probe.log":
        r"OutOfMemoryError|Traceback|\[eval |\[final\]|tax_recovery",
    # TauNet detach+λ200 判决炉（12-04，chain_taunet_detach.sh，学长假设判决）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_taunet_detach.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/taunet_detach.log":
        r"OutOfMemoryError|Traceback|\[eval |\[final\]|tax_recovery",
    # TauNet von Mises 混合头判决炉（12-04，chain_taunet_vm.sh）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_taunet_vm.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/taunet_vm.log":
        r"OutOfMemoryError|Traceback|\[eval |\[final\]|tax_recovery|nll",
    # TauNet mix50+端点原子特征臂（12-04，chain_taunet_mix50atom.sh，拆变量：
    # 不 scale-up 只补 3D/原子通道，对照 = taunet_mix50 官方 257.6）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_taunet_mix50atom.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/taunet_mix50atom.log":
        r"OutOfMemoryError|Traceback|\[eval |\[final\]|\[eval-pcq\]|tax_recovery",
    # TauNet 面间角臂（12-08，chain_taunet_planetau.sh，τ 通道换拓扑划面
    # 面间角 [cos2θ,|sin2θ|]，对照 = taunet_mix50atom 178.2）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_taunet_planetau.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/taunet_planetau.log":
        r"OutOfMemoryError|Traceback|\[eval |\[final\]|\[eval-pcq\]|tax_recovery",
    # TauNet 纯 Δτ 修正器 + DeMol 裁判（12-08，chain_taunet_tauonly.sh，§50）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_taunet_tauonly.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/taunet_tauonly.log":
        r"OutOfMemoryError|Traceback|\[eval |\[final\]|\[apply\]|rmsd",
    # TauNet 面间角修正器（12-08，chain_taunet_planecorr.sh，§52：
    # 有向 θ 状态 + 轨道 loss + 同面偏置，rounds=3 λτ=20，对照 planetau 179.5）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_taunet_planecorr.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/taunet_planecorr.log":
        r"OutOfMemoryError|Traceback|\[eval |\[final\]|\[eval-pcq\]|orbit_floor",
    # TauNet 面间角修正器 v2（12-08，chain_taunet_planecorr_sgn.sh：
    # 唯一变量 = sin2θ 去 abs 有符号；§52 镜像盲平坦死因的修复验证）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_taunet_planecorr_sgn.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/taunet_planecorr_sgn.log":
        r"OutOfMemoryError|Traceback|\[eval |\[final\]|\[eval-pcq\]|orbit_floor",
    # TauNet 面间角修正器 v3（12-08，chain_taunet_planecorr_msk.sh：
    # 唯一变量 = 轨道 loss 掩码到 RDKit 输入样本 tau_sup_mask；§53 mix50 零和修复）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_taunet_planecorr_msk.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/taunet_planecorr_msk.log":
        r"OutOfMemoryError|Traceback|\[eval |\[final\]|\[eval-pcq\]|orbit_floor",
    # TauNet 面间角修正器 v4（12-08，chain_taunet_planecorr_mskanneal.sh：
    # 学长方案三合一 = DFT 定方向 + 限幅余弦退火 60->10° + msk 掩码；
    # 裁判换全 DFT 训练的 pcq_lora_dft132k2x；对照 sgn 181.07）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_taunet_planecorr_mskanneal.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/taunet_planecorr_mskanneal.log":
        r"OutOfMemoryError|Traceback|\[eval |\[final\]|\[eval-pcq\]|orbit_floor|\[apply-plane\]|MAE",
    # DFT 裁判基线（12-08，judge_dft132k2x.sh：pcq_lora_dft132k2x 重判
    # RDKit v2 vs §54 planefix，验证"打平"是否裁判口径假象）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/judge_dft132k2x.log":
        r"\[judge\]|OutOfMemoryError|Traceback|ABORT|Error|MAE",
    # Holdout 三方评测（12-08，chain_holdout_dft_judge.sh：同分子 DFT/RDKit/
    # RDKit+mskanneal修 三几何，DFT 裁判；holdout split 全 0 用 --split train）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/holdout_dft_judge.log":
        r"\[holdout\]|OutOfMemoryError|Traceback|ABORT|Error|MAE",
    # 双图 quad-τ + msk + cap30 臂（12-08，chain_taunet_dual_msk.sh）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_taunet_dual_msk.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/taunet_dual_msk.log":
        r"\[apply-plane\]|\[eval-pcq\]|OutOfMemoryError|Traceback|ABORT|Error|MAE|final",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/holdout_dual_msk.log":
        r"\[holdout-dual\]|OutOfMemoryError|Traceback|ABORT|Error|MAE",
    # 双图 + 欧氏3D特征臂（12-08，chain_taunet_dual_eucl.sh，§56 ②）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_taunet_dual_eucl.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/taunet_dual_eucl.log":
        r"\[apply-plane\]|\[eval-pcq\]|OutOfMemoryError|Traceback|ABORT|Error|MAE|final",
    # DeMol 4L @ pairs132k+mix50 受控臂（12-04，chain_demol4l_pairs132k.sh，
    # 同数据同配方对照 τ 网 mix50+atom 178.2；架构是唯一变量）
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_demol4l_mix50.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pretrain_pairs132k_demol4l_mix50.log":
        r"OutOfMemoryError|Traceback|val loss=|\[eval\] 零样本",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_pretrain_mix55.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|assert|Error|gap MAE",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pretrain_qm9_m3d_mix55.log":
        r"OutOfMemoryError|Traceback|val loss=",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pcq_lora_mix55_mix.log":
        r"OutOfMemoryError|Traceback|done\.|gap_mae=.*(0\.1[0-4])",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_pretrain_mix55v2.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error|gap MAE",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pretrain_qm9_m3d_mix55v2.log":
        r"OutOfMemoryError|Traceback|val loss=",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pcq_lora_mix55v2_mix.log":
        r"OutOfMemoryError|Traceback|done\.|gap_mae=.*(0\.1[0-4])",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_pretrain_gaponly.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error|gap MAE",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pretrain_qm9_m3d_gaponly.log":
        r"OutOfMemoryError|Traceback|val loss=",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pcq_lora_gaponly_mix.log":
        r"OutOfMemoryError|Traceback|done\.|gap_mae=.*(0\.1[0-4])",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_rdkit8_gaponly.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error|gap MAE|early-stop",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pretrain_rdkit8_gaponly.log":
        r"OutOfMemoryError|Traceback|early-stop|val loss=",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pcq_lora_rdkit8gap_rdkit.log":
        r"OutOfMemoryError|Traceback|done\.|gap_mae=.*(0\.1[0-4])",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_rdkit8_random.log":
        r"\[chain2\]",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pcq_lora_rdkit8_random.log":
        r"\[step \d+\] val|OutOfMemoryError|Traceback",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_rdkit8_sizes.log":
        r"\[chain3\]",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_rdkit8_mix.log":
        r"\[chain-mix\]",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pcq_lora_rdkit8_mix.log":
        r"\[step \d+\] val|OutOfMemoryError|Traceback",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_rdkit8_gaponly_L8_40k.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error|gap MAE|early-stop",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pretrain_rdkit8_gaponly_L8_40k.log":
        r"OutOfMemoryError|Traceback|early-stop|val loss=",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_lora_rdkit8gapL8_40k.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error|gap MAE|early-stop",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pcq_lora_rdkit8gapL8_40k_rdkit.log":
        r"OutOfMemoryError|Traceback|done\.|gap_mae|early-stop|未被覆盖的参数 ([3-9]|[1-9][0-9]+) 个",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_mix82_gaponly_L8.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error|gap MAE|early-stop",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pretrain_mix82_gaponly_L8.log":
        r"OutOfMemoryError|Traceback|early-stop|val loss=",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/chain_lora_mix82gapL8.log":
        r"\[chain\]|OutOfMemoryError|Traceback|ABORT|Error|gap MAE|early-stop",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pcq_lora_mix82gapL8_rdkit.log":
        r"OutOfMemoryError|Traceback|done\.|gap_mae|early-stop|未被覆盖的参数 ([3-9]|[1-9][0-9]+) 个",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pcq_lora_rdkit8_s40k.log":
        r"\[step \d+\] val|OutOfMemoryError|Traceback",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pcq_lora_rdkit8_s70k.log":
        r"\[step \d+\] val|OutOfMemoryError|Traceback",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pcq_lora_rdkit8_s210k.log":
        r"\[step \d+\] val|OutOfMemoryError|Traceback",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/pcq_lora_rdkit8_s280k.log":
        r"\[step \d+\] val|OutOfMemoryError|Traceback",
    "/home/donghui/yangsensen/chem-lora/demol_qm9/runs/alerts.log":
        r"\[alert\]",
}


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%F %H:%M')}] {msg}\n")


def load_state():
    try:
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(st):
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(st, f)


def fetch_new(path, offset):
    """Return (new_text, new_offset)."""
    cmd = (f'F={path}; S=$(stat -c %s $F 2>/dev/null || echo 0); '
           f'if [ "$S" -lt {offset} ]; then O=0; else O={offset}; fi; '
           f'echo __SIZE__$S; tail -c +$((O + 1)) $F 2>/dev/null')
    r = subprocess.run([PY, SSHX, cmd], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=120)
    out = r.stdout
    m = re.search(r"__SIZE__(\d+)", out)
    if not m:
        return "", offset
    size = int(m.group(1))
    text = out[m.end():]
    # strip sshx decorations
    text = re.sub(r"\[\s*\d+s\]\s*", "", text)
    text = text.replace("[rc=0]", "")
    return text, size


def fire_codex(events):
    body = "\n".join(events)[:3000]
    prompt = (
        "服务器训练看门狗有新事件（172.21.1.101 上的 DeMol RDKit8 预训练/LoRA 接力管线）。\n"
        "以下是新增日志行：\n\n" + body + "\n\n"
        "请用一两句话向用户汇报这些事件（是否有报错、进度如何、下一步是什么）。"
        "如果需要检查细节，可以用 E:\\anconda\\envs\\deeplearn\\python.exe 运行 "
        "E:\\deeplearn\\创新创业\\Chem-dbscan\\m3d\\sshx.py '<远程命令>' 查看服务器日志。"
        "不要做修改性操作，只汇报。"
    )
    r = subprocess.run(
        ["codex", "exec", "--sandbox", "read-only", prompt],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=r"E:\deeplearn\创新创业\Chem-dbscan", timeout=1800)
    log(f"fired codex exec, rc={r.returncode}, tail={r.stdout[-200:]!r}")


def main():
    log("bridge start")
    state = load_state()
    while not os.path.exists(STOP):
        events = []
        for path, pat in WATCHES.items():
            off = state.get(path)
            if off is None:
                # first sight: only watch future bytes
                _, size = fetch_new(path, 0)
                state[path] = size
                continue
            text, size = fetch_new(path, off)
            state[path] = size
            for line in text.splitlines():
                line = line.strip()
                if line and re.search(pat, line):
                    events.append(f"{os.path.basename(path)}: {line}")
        save_state(state)
        if events:
            log(f"{len(events)} events")
            try:
                fire_codex(events)
            except Exception as e:
                log(f"fire failed: {e}")
        time.sleep(POLL_S)
    log("bridge stop")


if __name__ == "__main__":
    main()
