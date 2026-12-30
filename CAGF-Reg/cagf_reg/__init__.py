"""CAGF-Reg model architecture subpackage."""

from .cbam import CBAM1D
from .trunk import LocalConvAttentionTrunk
from .regression_head import RegressionHead
from .classification_head import ClassificationHead
from .encoder import ESM2LoRAEncoder
from .model import CAGFReg

__all__ = [
    "CBAM1D",
    "LocalConvAttentionTrunk",
    "RegressionHead",
    "ClassificationHead",
    "ESM2LoRAEncoder",
    "CAGFReg",
]
