"""两项损失 + 四臂机制判决矩阵。"""

from __future__ import annotations

import numpy as np
import torch

from .config import TauNetConfig
from .geom import angle_wrap, shuffle_tau


def tau_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: TauNetConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """|Δgap|(meV) + λτ·|Δτ_cum − 真值|（rad，wrap，quad mask）。"""
    l_gap = (out["gap"] - batch["gap"]).abs().mean()
    m = batch["quad_mask"].float()
    d = angle_wrap(out["dtau_cum"] - batch["dtau_target"])
    l_tau = (d.abs() * m).sum() / m.sum().clamp(min=1.0)
    loss = l_gap + cfg.lambda_tau * l_tau
    return loss, {"l_gap": float(l_gap.item()), "l_tau": float(l_tau.item())}


@torch.no_grad()
def eval_arms(
    model,
    loader,
    device,
    rounds: int,
    max_batches: int = 0,
    amp: bool = True,
    shuffle_seed: int = 1234,
) -> dict[str, float]:
    """四臂判决矩阵 + Δτ 留出精度，单遍 loader 全算完。

    A = rounds0/RDKit（T0 基线）；B = roundsR/RDKit（机制主臂）；
    C = rounds0/DFT（oracle）；D = rounds0/τ shuffle（τ 敏感度）。
    """
    was_training = model.training
    model.eval()
    tot = {k: 0.0 for k in "ABCD"}
    cnt = {k: 0 for k in "ABCD"}
    dt_err, dt_abs, nq = 0.0, 0.0, 0.0
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        g = torch.Generator(device=device).manual_seed(shuffle_seed + bi)
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            out_a = model(batch, rounds=0)
            out_b = model(batch, rounds=rounds)
            out_c = model(batch, rounds=0, geom_pos=batch["pos_dft"],
                          tau0=batch["tau_cs_dft"])
            tau_shuf = shuffle_tau(batch["tau_cs"], batch["quad_mask"], generator=g)
            out_d = model(batch, rounds=0, tau0=tau_shuf)
        y = batch["gap"].float()
        for k, out in zip("ABCD", (out_a, out_b, out_c, out_d)):
            tot[k] += (out["gap"].float() - y).abs().sum().item()
            cnt[k] += y.numel()
        d = angle_wrap(out_b["dtau_cum"].float() - batch["dtau_target"])
        m = batch["quad_mask"].float()
        dt_err += (d.abs() * m).sum().item()
        dt_abs += out_b["dtau_cum"].float().abs().mul(m).sum().item()
        nq += m.sum().item()
    if was_training:
        model.train()
    res = {f"arm_{k}_mae": tot[k] / max(cnt[k], 1) for k in "ABCD"}
    res["dtau_err_deg"] = float(np.degrees(dt_err / max(nq, 1)))
    res["dtau_abs_deg"] = float(np.degrees(dt_abs / max(nq, 1)))
    a, b_, c_ = res["arm_A_mae"], res["arm_B_mae"], res["arm_C_mae"]
    res["tax_recovery"] = (b_ - a) / (c_ - a) if abs(c_ - a) > 1e-6 else 0.0
    return res
