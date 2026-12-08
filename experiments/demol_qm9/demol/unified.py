"""Uni-Mol+ 式一体化训练管线（设计见 `UniMol化改造设计.md`，12-03）。

与 coupled.py 的关系：数据 / 课程 / 几何监督整套复用（CoupledDataset、
sample_curriculum、aa_mask_from_pos、batch_internal_coords、手术计划），
本质差别只有一个——**修正器不再是独立模块**：Δτ 头长在骨干末层 atom 表示上
（model.py `refine_head`，zero-init），R 轮共享权重迭代，四损失打在
**最后一轮修正之后**的几何上（闭环：prop 梯度经 pos_R 直达 Δτ 头）。

轮循环语义（R=3，对齐设计文档"pos_R -> 四损失"）：

    pos_0 ──forward──> Δτ_0 ──apply──> pos_1 ──forward──> Δτ_1 ──apply──>
    pos_2 ──forward──> Δτ_2 ──apply──> pos_3 ──forward──> 四损失

即 R 个修正前向（无 mask/noise 增强）+ 1 个终态前向（带 mask/noise，
四损失全算）。几何监督每轮都有（τ 对 DFT 内坐标，退火 geom_w0→geom_w1）。
与 Uni-Mol+ 的两处刻意差异：① 修正走 Δτ + Rodrigues（它们走 Δxyz 自由坐标，
§28/§38 双证伪裸坐标回归）；② 轮间坐标**不 detach**（默认），prop 梯度
穿透全部 R 轮——耦合 v2 红线"最后一轮到 gap loss 的通路必须活着"的强化版
（Uni-Mol+ 自己在 3D bias 上是 dist.detach() 的，我们不学这一条）。
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn

from .corrector import apply_corrections, batch_internal_coords
from .coupled import (
    CurriculumConfig,
    aa_mask_from_pos,
    sample_curriculum,
)
from .trainer import Trainer

__all__ = [
    "accumulate_delta_cond",
    "refine_forward",
    "UnifiedTrainer",
]


# --------------------------------------------------------------------------
# 轮循环（训练 / 评估共用）
# --------------------------------------------------------------------------
def accumulate_delta_cond(
    dtau: torch.Tensor,
    quads: torch.Tensor,
    quad_mask: torch.Tensor,
    n_atoms: int,
    prev: torch.Tensor | None = None,
) -> torch.Tensor:
    """每原子累计已施加 Δτ 的 (sin,cos)（quad 四原子各记一份），detach。

    这是"操作记录"（下轮输入特征），不是梯度通路——detach 是有意的。
    padding quad 被 mask 清零；dtau=0 时贡献 (0,1)，zero-init 投影保证
    起步不可见（model.py `delta_cond_proj`）。
    """
    b, q = dtau.shape
    sc = torch.stack([torch.sin(dtau), torch.cos(dtau)], dim=-1)  # (B,Q,2)
    sc = sc * quad_mask.unsqueeze(-1).to(sc.dtype)
    acc = dtau.new_zeros(b, n_atoms, 2)
    for i in range(4):
        idx = quads[..., i].clamp_min(0).unsqueeze(-1).expand(b, q, 2)
        acc.scatter_add_(1, idx, sc)
    if prev is not None:
        acc = acc + prev
    return acc.detach()


def refine_forward(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    plan: dict[str, torch.Tensor],
    n_rounds: int,
    *,
    delta_cond: bool = False,
    detach_inter_rounds: bool = False,
    final_mask_ratio: float = 0.0,
    final_coord_noise: float = 0.0,
):
    """R 轮修正 + 终态前向。返回 ``(out_final, pos_rounds, dtau_rounds)``。

    - 修正轮的前向不带 mask/noise（修正通路尽量接近推理分布）；
      终态前向带 ``final_*`` 增强（四损失的训练任务需要）。
    - 轮间默认不 detach（全程可微）；显存吃紧再开 ``detach_inter_rounds``
      （砍跨轮梯度，末轮 prop->pos->Δτ 通路保持活着）。
    - ``n_rounds=0`` -> 原始构象直读（T0 消融臂，修正头不参与）。
    - batch 里多余键（targets 等）model.forward 不读，原样透传无碍。
    """
    atom_mask = batch["atom_mask"].bool()
    bond_gt = batch["bond_gt"].bool()
    pos = batch["pos"].float()
    cond = None
    pos_rounds: list[torch.Tensor] = []
    dtau_rounds: list[torch.Tensor] = []
    for r in range(n_rounds):
        aa = aa_mask_from_pos(pos, bond_gt, atom_mask)
        feats = {**batch, "pos": pos, "aa_mask": aa,
                 "refine_quads": plan["quads"],
                 "refine_quad_mask": plan["quad_mask"]}
        if cond is not None:
            feats["delta_cond"] = cond
        out_r = model(feats, mask_ratio=0.0, coord_noise=0.0)
        dtau = out_r["dtau"].float()
        pos = apply_corrections(pos, plan, {"dtau": dtau}, atom_mask)
        pos_rounds.append(pos)
        dtau_rounds.append(dtau)
        if delta_cond:
            cond = accumulate_delta_cond(
                dtau, plan["quads"], plan["quad_mask"], pos.shape[1], cond)
        if detach_inter_rounds and r < n_rounds - 1:
            pos = pos.detach()
    aa = aa_mask_from_pos(pos, bond_gt, atom_mask)
    feats = {**batch, "pos": pos, "aa_mask": aa}
    if cond is not None:
        # 终态前向同样带上修正记录（Δ 条件化在训练/推理两侧协议一致）
        feats["delta_cond"] = cond
    out = model(feats, mask_ratio=final_mask_ratio,
                coord_noise=final_coord_noise)
    return out, pos_rounds, dtau_rounds


def _masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """逐元素 MSE，mask 广播到 pred 形状（分母 = 有效元素数）。"""
    m = mask.to(pred.dtype)
    while m.dim() < pred.dim():
        m = m.unsqueeze(-1)
    m = m.expand_as(pred)
    return ((pred - target).square() * m).sum() / m.sum().clamp_min(1.0)


# --------------------------------------------------------------------------
# 一体化 Trainer
# --------------------------------------------------------------------------
class UnifiedTrainer(Trainer):
    """Trainer + Uni-Mol+ 式一体化修正（修正头在骨干内部，无独立模块）。

    相对基类的改动：数据走 CoupledDataset（rdkit8 + DFT + 手术计划，
     loaders 用 coupled.build_coupled_loaders 建）；train_step = 课程采样 ->
    R 轮 refine_forward -> 终态四损失 + 每轮几何辅助损失（退火
    geom_w0->geom_w1）；evaluate 同协议（无课程、无噪声）并输出每轮
    |Δτ| 诊断。optimizer/EMA/checkpoint 全部走基类（修正头就是骨干的
    一部分，天然被覆盖——这正是本方案相对耦合版的结构红利）。
    """

    def __init__(
        self,
        model,
        train_cfg,
        loss_cfg=None,
        standardizer=None,
        target_names=None,
        *,
        curriculum: CurriculumConfig | None = None,
        n_rounds: int = 3,
        geom_w0: float = 1.0,
        geom_w1: float = 0.2,
        delta_cond: bool = False,
        detach_inter_rounds: bool = False,
        ddp_find_unused: bool = False,
        device="cuda",
        ddp: bool = False,
        rank: int = 0,
        local_rank: int = 0,
        world_size: int = 1,
    ):
        if not getattr(model.cfg, "refine_head", False):
            raise ValueError(
                "UnifiedTrainer 要求 DeMolConfig.refine_head=True"
                "（Δτ 头在骨干内部；run_unified_pretrain.py 会显式打开）")
        if getattr(train_cfg, "pair_distill_w", 0.0) > 0:
            raise ValueError(
                "一体化管线不支持 pair_distill（EMA 教师分支未接入轮循环），"
                "请保持 pair_distill_w=0")
        self.curriculum = curriculum or CurriculumConfig()
        self.n_rounds = n_rounds
        self.geom_w0 = geom_w0
        self.geom_w1 = geom_w1
        self.delta_cond = delta_cond
        self.detach_inter_rounds = detach_inter_rounds
        super().__init__(
            model, train_cfg, loss_cfg, standardizer, target_names,
            ddp_find_unused, device, ddp, rank, local_rank, world_size,
        )

    # -- setup ------------------------------------------------------------
    def to_device(self, batch: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for k, v in batch.items():
            if isinstance(v, dict):      # 嵌套的 plan
                out[k] = {kk: vv.to(self.device, non_blocking=True)
                          for kk, vv in v.items()}
            else:
                out[k] = v.to(self.device, non_blocking=True)
        return out

    # -- 几何辅助损失 -------------------------------------------------------
    def _geom_weight(self) -> float:
        """线性退火 geom_w0 -> geom_w1（随 self.step 占总步数比例）。"""
        t = min(1.0, self.step / max(1, self.cfg.total_steps))
        return self.geom_w0 + (self.geom_w1 - self.geom_w0) * t

    def _geometry_loss(
        self,
        pos_rounds: list[torch.Tensor],
        pos_dft: torch.Tensor,
        plan: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """每轮 τ 对 DFT 内坐标的 (cos,sin) MSE（免缠绕；标签侧 detach）。

        只留 tau 项（torsions_only 结论，§38：r/θ 监督信号≈0）。
        """
        with torch.no_grad():
            lab = batch_internal_coords(pos_dft, plan)
        total = pos_dft.new_zeros((), dtype=pos_rounds[-1].dtype)
        for pr in pos_rounds:
            ic = batch_internal_coords(pr, plan)
            total = total + _masked_mse(ic["tau"], lab["tau"], plan["quad_mask"])
        return total / len(pos_rounds)

    # -- steps ------------------------------------------------------------
    def train_step(
        self,
        batch: dict[str, Any],
        accum_scale: float = 1.0,
        do_update: bool = True,
    ) -> dict[str, float]:
        self.model.train()
        batch = self.to_device(batch)
        plan = batch.pop("plan")
        pos_dft = batch.pop("pos_dft").float()
        batch = {**batch, "targets": self.normalize_targets(batch["targets"])}
        atom_mask = batch["atom_mask"].bool()

        # 课程采样含 SVD，不进 autocast（fp32）
        batch["pos"] = sample_curriculum(
            batch["pos"].float(), pos_dft, atom_mask, self.curriculum)

        with torch.autocast(
            self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None
        ):
            out, pos_rounds, dtau_rounds = refine_forward(
                self.model, batch, plan, self.n_rounds,
                delta_cond=self.delta_cond,
                detach_inter_rounds=self.detach_inter_rounds,
                final_mask_ratio=self.cfg.mask_ratio,
                final_coord_noise=self.cfg.coord_noise,
            )
            loss, parts = self.criterion(out, batch)
            w_geom = self._geom_weight()
            if pos_rounds:
                geom = self._geometry_loss(pos_rounds, pos_dft, plan)
                loss = loss + w_geom * geom
                parts["geom"] = float(geom.detach())
                with torch.no_grad():
                    qm = plan["quad_mask"]
                    parts["dtau_deg"] = float(
                        torch.rad2deg(dtau_rounds[-1][qm].abs().mean()))
            else:
                parts["geom"] = 0.0
                parts["dtau_deg"] = 0.0
            parts["w_geom"] = w_geom

        self.scaler.scale(loss * accum_scale).backward()
        if not do_update:
            parts["lr"] = self.scheduler.get_last_lr()[0]
            return parts

        if self.cfg.grad_clip > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.cfg.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        if self.ema is not None:
            self.ema.update(self.raw_model)
        self.step += 1
        parts["lr"] = self.scheduler.get_last_lr()[0]
        return parts

    @torch.no_grad()
    def evaluate(
        self, loader: Iterable[dict[str, Any]], use_ema: bool = True
    ) -> dict[str, Any]:
        """评估 = 推理协议（无课程、无噪声、R 轮修正），附每轮 |Δτ| 诊断。"""
        swap = use_ema and self.ema is not None
        if swap:
            self.ema.copy_to(self.raw_model)
        try:
            self.model.eval()
            loss_sum, loss_n = 0.0, 0
            coord_sq, coord_n = 0.0, 0
            dtau_sum = [0.0] * self.n_rounds
            dtau_cnt = 0
            preds: list[np.ndarray] = []
            gts: list[np.ndarray] = []
            for batch in loader:
                batch = self.to_device(batch)
                plan = batch.pop("plan")
                # eval 不需要 DFT 标签；PCQ valid 选择集没有 DFT 几何
                # （pos_dft 是零占位或不存在），容忍缺省
                batch.pop("pos_dft", None)
                raw_targets = batch["targets"]
                norm = self.normalize_targets(raw_targets)
                batch = {**batch, "targets": norm}
                atom_mask = batch["atom_mask"].bool()
                out, _, dtau_rounds = refine_forward(
                    self.model, batch, plan, self.n_rounds,
                    delta_cond=self.delta_cond,
                )
                qm = plan["quad_mask"]
                for r, dr in enumerate(dtau_rounds):
                    dtau_sum[r] += float(dr[qm].abs().sum())
                dtau_cnt += int(qm.sum())
                loss, _ = self.criterion(out, batch)
                n_b = batch["targets"].shape[0]
                loss_sum += float(loss) * n_b
                loss_n += n_b
                pred = out["prop"].float()
                if self.standardizer is not None:
                    pred = self.standardizer.denormalize(pred)
                preds.append(pred.cpu().numpy())
                # gt 必须留原始单位（pred 已反归一化）——之前误存归一化值，
                # val gap_mae 打印恒为 ~mean(gap)（~5400 meV 假象，12-03 抓获）
                gts.append(raw_targets.float().cpu().numpy())
                diff = (out["coord_pred"] - out["coord_target"]).pow(2).sum(-1)
                coord_sq += float((diff * atom_mask).sum())
                coord_n += int(atom_mask.sum())
        finally:
            if swap:
                self.ema.restore(self.raw_model)

        pred = np.concatenate(preds, axis=0)
        gt = np.concatenate(gts, axis=0)
        # prop 头 12 列宽 × target_indices 选列（耦合 gate20k 的列错位教训：
        # 不选列 mae[0] 是 mu 却被打印成 gap_mae）
        ti = list(getattr(self.criterion.cfg, "target_indices", ()) or ())
        if ti and gt.shape[1] > len(ti):
            pred = pred[:, ti]
            gt = gt[:, ti]
        mae = np.abs(pred - gt).mean(axis=0)
        names = list(self.target_names) if self.target_names else self._target_names(gt.shape[1])
        return {
            "loss": loss_sum / max(1, loss_n),
            "mae": {name: float(mae[i]) for i, name in enumerate(names)},
            "mae_vector": mae.tolist(),
            "coord_rmse": math.sqrt(coord_sq / max(1, coord_n)),
            "dtau_deg_per_round": [
                math.degrees(s / max(1, dtau_cnt)) for s in dtau_sum],
            "n": int(gt.shape[0]),
        }

    # -- checkpoints ------------------------------------------------------
    def _extra_checkpoint_state(self) -> dict[str, Any]:
        return {
            "curriculum": asdict(self.curriculum),
            "n_rounds": self.n_rounds,
            "geom_w0": self.geom_w0,
            "geom_w1": self.geom_w1,
            "delta_cond": self.delta_cond,
            "detach_inter_rounds": self.detach_inter_rounds,
        }

    def _load_extra_checkpoint_state(self, payload: dict[str, Any]) -> None:
        # 训练侧超参以 chain 脚本显式声明为准（红线 §35），这里只校验一致性
        for key in ("n_rounds", "delta_cond"):
            if key in payload and payload[key] != getattr(self, key):
                raise ValueError(
                    f"checkpoint 的 {key}={payload[key]} 与本次启动 "
                    f"{getattr(self, key)} 不一致——按红线显式对齐后再 resume")
