# -*- coding: utf-8 -*-
"""SFTP download helper.

  python m3d/sftp_get.py <remote_abs_path> <local_file>
"""
import os
import sys

import paramiko

# 实例可换：M3D_SSH_HOST/PORT/USER 覆盖
HOST = os.environ.get("M3D_SSH_HOST", "172.21.1.101")
PORT = int(os.environ.get("M3D_SSH_PORT", "20237"))
USER = os.environ.get("M3D_SSH_USER", "donghui")
try:
    from secret import PW
except ImportError:
    PW = os.environ.get("M3D_SSH_PW", "")


def main() -> None:
    remote, local = sys.argv[1], sys.argv[2]
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, port=PORT, username=USER, password=PW, timeout=30)
    sftp = cli.open_sftp()
    sftp.get(remote, local)
    sftp.close()
    cli.close()
    print(f"downloaded {remote} -> {local} ({os.path.getsize(local)} bytes)")


if __name__ == "__main__":
    main()
