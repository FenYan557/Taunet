#!/usr/bin/env python
"""plane_audit npz 后处理：镜像盲口径（无符号面间角差）。

p180 折叠只商掉"面转 180°"，没商掉镜像（+θ 与 −θ 是 gap 简并的镜像
构象）。镜像盲度量 = 无符号面间角 |θ|（∈[0,90]）之差。
"""
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "data/pcq/plane_audit_full.npz"
d = np.load(path)
ipb = d["ipb_rec"]
th_r, th_d = ipb[:, 4], ipb[:, 5]


def wrap_p180(x):
    return (x + 90.0) % 180.0 - 90.0


u_r = np.abs(wrap_p180(th_r))
u_d = np.abs(wrap_p180(th_d))
mb = np.abs(u_r - u_d)
p180 = ipb[:, 6]

print("n =", len(ipb))
print("p180 diff    mean %.1f p50 %.1f p90 %.1f"
      % (p180.mean(), np.percentile(p180, 50), np.percentile(p180, 90)))
print("mirror-blind mean %.1f p50 %.1f p90 %.1f"
      % (mb.mean(), np.percentile(mb, 50), np.percentile(mb, 90)))
tw = (u_r > 20) & (u_d > 20)
print("twisted both(|u|>20): n=%d  p180 mean %.1f  mirror-blind mean %.1f"
      % (tw.sum(), p180[tw].mean(), mb[tw].mean()))
edges = [0, 5, 10, 20, 30, 45, 60, 90.001]
print("mirror-blind hist", np.histogram(mb, bins=edges)[0].tolist())
print("p180         hist", np.histogram(p180, bins=edges)[0].tolist())
