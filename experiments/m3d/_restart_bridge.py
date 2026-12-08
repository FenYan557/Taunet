import os
import signal
import subprocess
import sys

import psutil

me = os.getpid()
killed = []
for p in psutil.process_iter(["pid", "name", "cmdline"]):
    if p.pid == me:
        continue
    cmd = " ".join(p.info["cmdline"] or [])
    if "alert_bridge" in cmd and "python" in p.info["name"].lower():
        p.send_signal(signal.SIGTERM)
        killed.append(p.pid)
print("killed:", killed)

log = open(os.path.join(os.path.dirname(__file__), "alert_bridge.restart.log"), "ab")
proc = subprocess.Popen(
    [sys.executable, os.path.join(os.path.dirname(__file__), "alert_bridge.py")],
    stdout=log, stderr=subprocess.STDOUT,
    cwd=os.path.dirname(__file__),
    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0),
)
print("started:", proc.pid)
