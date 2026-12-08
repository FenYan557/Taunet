# -*- coding: utf-8 -*-
"""SSH runner for the M3D pretraining job (long-lived commands, live output).

  python m3d/sshx.py "<remote command>"
  python m3d/sshx.py --bg "<remote command>"     # nohup + log, returns immediately

Unlike tools_ssh_tail.py this has no 120s exec timeout, so it can tail a
training run or wait on an install.
"""
import os
import sys
import time

import paramiko

# 实例可换（平台重启后外部端口/节点可能变）：用 M3D_SSH_HOST/PORT/USER 覆盖
HOST = os.environ.get("M3D_SSH_HOST", "172.21.1.101")
PORT = int(os.environ.get("M3D_SSH_PORT", "20237"))
USER = os.environ.get("M3D_SSH_USER", "donghui")
try:
    from secret import PW
except ImportError:
    PW = os.environ.get("M3D_SSH_PW", "")


def client():
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, port=PORT, username=USER, password=PW, timeout=30)
    return cli


def main() -> None:
    args = [a for a in sys.argv[1:] if a]
    bg = "--bg" in args
    args = [a for a in args if a != "--bg"]
    cmd = args[0]
    log = args[1] if len(args) > 1 else "~/m3d_bg.log"
    cli = client()
    if bg:
        _, out, _ = cli.exec_command("echo %s" % log)
        logpath = out.read().decode().strip()
        wrapped = ("nohup bash -lc %s > %s 2>&1 & echo started pid=$!"
                   % ("'" + cmd.replace("'", "'\\''") + "'", logpath))
        _, out, err = cli.exec_command(wrapped, timeout=60)
        print(out.read().decode("utf-8", "replace"), end="")
        e = err.read().decode("utf-8", "replace")
        if e.strip():
            print("[stderr]", e, file=sys.stderr)
        cli.close()
        return
    _, out, err = cli.exec_command(cmd, get_pty=False)
    t0 = time.time()
    for line in iter(out.readline, ""):
        print("[%6.0fs] %s" % (time.time() - t0, line), end="", flush=True)
    rc = out.channel.recv_exit_status()
    e = err.read().decode("utf-8", "replace")
    if e.strip():
        print("[stderr]\n" + e, file=sys.stderr)
    print("[rc=%d]" % rc)
    cli.close()


if __name__ == "__main__":
    main()
