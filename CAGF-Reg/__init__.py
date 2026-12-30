"""CAGF-Reg model architecture package."""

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
