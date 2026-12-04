"""TauNet：内坐标 + 双图 + 闭环 τ 修正的分子性质模型（独立全量版）。"""

from .config import TauNetConfig
from .model import TauNet
from .data import TauDataset, tau_collate
from .loss import tau_loss, eval_arms

__all__ = [
    "TauNetConfig",
    "TauNet",
    "TauDataset",
    "tau_collate",
    "tau_loss",
    "eval_arms",
]

__version__ = "0.1.0"
