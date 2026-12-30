"""One-dimensional convolutional block attention module (CBAM1D)."""

import torch
import torch.nn as nn


class CBAM1D(nn.Module):
    """One-dimensional convolutional block attention module (channel attention + spatial attention)."""

    def __init__(self, channels: int, reduction_ratio: int, kernel_size: int) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        hidden_channels = max(channels // reduction_ratio, 1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden_channels, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_channels, channels, bias=False),
        )
        self.sigmoid_channel = nn.Sigmoid()
        self.conv_spatial = nn.Conv1d(
            2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False
        )
        self.sigmoid_spatial = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel attention
        avg = self.avg_pool(x).squeeze(-1)
        max_ = self.max_pool(x).squeeze(-1)
        attn = self.mlp(avg) + self.mlp(max_)
        attn = self.sigmoid_channel(attn).unsqueeze(-1)
        x = x * attn

        # Spatial attention
        avg = torch.mean(x, dim=1, keepdim=True)
        max_, _ = torch.max(x, dim=1, keepdim=True)
        spatial = torch.cat([avg, max_], dim=1)
        spatial_attn = self.sigmoid_spatial(self.conv_spatial(spatial))
        return x * spatial_attn
