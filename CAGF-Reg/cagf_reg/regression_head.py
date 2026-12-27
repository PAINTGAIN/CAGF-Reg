"""任务专用的回归头"""

import torch
import torch.nn as nn


class RegressionHead(nn.Module):
    """将共享特征向量映射为标量温度预测值。"""

    def __init__(self, in_features: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.ReLU(),
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, shared_features: torch.Tensor) -> torch.Tensor:
        return self.mlp(shared_features).squeeze(-1)
