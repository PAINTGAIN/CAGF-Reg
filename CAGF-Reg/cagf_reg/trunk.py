"""Shared local convolutional attention trunk"""

import torch
import torch.nn as nn

from .cbam import CBAM1D


class LocalConvAttentionTrunk(nn.Module):
    """Shared local convolutional attention trunk.

    Upstream feature extraction module common to the regression branch and the classification branch:
    Two one-dimensional convolutional blocks extract local features from the encoder output, and each convolutional block is followed by CBAM and a normalization layer.
    """

    def __init__(
        self,
        hidden_size: int,
        mid_channels: int,
        out_channels: int,
        conv_kernel_size: int,
        pool_kernel_size: int,
        pool_stride: int,
        group_norm_groups: int,
        cbam_reduction_ratio: int,
        cbam_spatial_kernel_size: int,
        adaptive_output_size: int,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.conv = nn.Sequential(
            nn.Conv1d(hidden_size, mid_channels, kernel_size=conv_kernel_size, padding=conv_kernel_size // 2),
            nn.ReLU(),
            CBAM1D(mid_channels, cbam_reduction_ratio, cbam_spatial_kernel_size),
            nn.GroupNorm(group_norm_groups, mid_channels),
            nn.AvgPool1d(kernel_size=pool_kernel_size, stride=pool_stride),
            nn.Conv1d(mid_channels, out_channels, kernel_size=conv_kernel_size, padding=conv_kernel_size // 2),
            nn.ReLU(),
            CBAM1D(out_channels, cbam_reduction_ratio, cbam_spatial_kernel_size),
            nn.GroupNorm(group_norm_groups, out_channels),
            nn.AdaptiveAvgPool1d(adaptive_output_size),
        )

    def forward(self, token_representations: torch.Tensor) -> torch.Tensor:
        x = token_representations.transpose(1, 2)
        x = self.conv(x)
        return x.flatten(1)
