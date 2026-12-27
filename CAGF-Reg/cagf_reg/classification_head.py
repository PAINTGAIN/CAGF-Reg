"""任务专用的温度区间分类头"""

import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    """将共享特征向量映射为温度区间 logits。"""

    def __init__(self, in_features: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        hidden_features = in_features // 2
        self.classifier_mlp = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_features, num_classes),
        )

    def forward(self, shared_features: torch.Tensor) -> torch.Tensor:
        return self.classifier_mlp(shared_features)
