"""CAGF-Reg 模型架构包。"""

from .model import (
    CBAM1D,
    CAGFReg,
    ClassificationHead,
    ESM2LoRAEncoder,
    LocalConvAttentionTrunk,
    RegressionHead,
)

__all__ = [
    "CBAM1D",
    "LocalConvAttentionTrunk",
    "RegressionHead",
    "ClassificationHead",
    "ESM2LoRAEncoder",
    "CAGFReg",
]
