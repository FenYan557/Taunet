"""模型配置：显式声明全部关键字段（不允许只写 preset 名）。

默认值 = 全量双图档（对齐 DeMol L12 规模：d768×12L×8头 ffn×1 ≈ 172M）。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict


@dataclass
class TauNetConfig:
    # 骨干
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 8
    ffn_mult: int = 1
    dropout: float = 0.0
    # 词表 / 特征
    n_atom_types: int = 14         # 元素类（H C N O F OTHER B Si P S Cl Br I Se）
    n_bond_types: int = 5          # 0=pad/unk, 1..4 = SINGLE/DOUBLE/TRIPLE/AROMATIC
    n_rbf: int = 16                # 键长 RBF 基数
    rbf_min: float = 0.8           # 键长编码范围 Å
    rbf_max: float = 2.0
    n_th_fourier: int = 4          # 键角 θ Fourier 频率数
    spd_cap: int = 8               # SPD 偏置截断（>=cap 共用一档）
    # 修正机制
    max_dtau_deg: float = 60.0     # 每轮每根可旋转键限幅
    rounds: int = 1                # 训练期闭环轮数（0 = 纯表示臂）
    detach_dtau_gap: bool = False  # True = gap loss 不回传修正头
    # 损失
    lambda_tau: float = 20.0       # Δτ 辅助损失权重（meV/rad）

    @property
    def max_dtau(self) -> float:
        return math.radians(self.max_dtau_deg)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)
