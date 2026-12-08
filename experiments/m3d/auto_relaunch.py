"""Wait for the training server, then relaunch the r8gap chain.

Polls SSH every 2 min; once the server answers, starts the tmux chain
(the chain itself resumes from last.pt and skips finished stages).
Logs to auto_relaunch.log. Stop: create auto_relaunch.stop next to this file.
"""
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SSHX = os.path.join(HERE, "sshx.py")
PY = r"E:\anconda\envs\deeplearn\python.exe"
LOG = os.path.join(HERE, "auto_relaunch.log")
STOP = os.path.join(HERE, "auto_relaunch.stop")

CHAIN_CMD = ("cd ~/yangsensen/chem-lora/demol_qm9 && "
             "tmux new -d -s r8gap 'bash scripts/chain_rdkit8_gaponly.sh' "
             "&& echo launched || tmux ls")


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def ssh(cmd, timeout=40):
    r = subprocess.run([PY, SSHX, cmd], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    return r.returncode == 0, (r.stdout or "") + (r.stderr or "")


def main():
    log("auto_relaunch start")
    while not os.path.exists(STOP):
        ok, out = ssh("echo alive")
        if ok and "alive" in out:
            log("server is back, launching chain")
            time.sleep(10)
            ok2, out2 = ssh(CHAIN_CMD, timeout=60)
            log(f"launch rc_ok={ok2} out={out2[-300:]!r}")
            return
        log("still down")
        time.sleep(120)
    log("stopped by stop file")


if __name__ == "__main__":
    main()
