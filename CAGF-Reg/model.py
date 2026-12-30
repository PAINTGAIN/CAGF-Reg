"""CAGF-Reg model architecture.

"""

from cagf_reg.cbam import CBAM1D
from cagf_reg.trunk import LocalConvAttentionTrunk
from cagf_reg.regression_head import RegressionHead
from cagf_reg.classification_head import ClassificationHead
from cagf_reg.encoder import ESM2LoRAEncoder
from cagf_reg.model import CAGFReg

__all__ = [
    "CBAM1D",
    "LocalConvAttentionTrunk",
    "RegressionHead",
    "ClassificationHead",
    "ESM2LoRAEncoder",
    "CAGFReg",
]
