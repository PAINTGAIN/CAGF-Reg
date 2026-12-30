"""CAGF-Reg top-level model: encoder + shared trunk + regression head + classification head"""

import torch
import torch.nn as nn

from .encoder import ESM2LoRAEncoder
from .trunk import LocalConvAttentionTrunk
from .regression_head import RegressionHead
from .classification_head import ClassificationHead


class CAGFReg(nn.Module):
    """CAGF-Reg: classification-assisted regression network.

    Forward data flow::

        input_ids, attention_mask
            -> ESM2LoRAEncoder           token representations
            -> LocalConvAttentionTrunk   shared features
            -> RegressionHead            scalar temperature prediction
            -> ClassificationHead        temperature interval logits

    The regression branch and the classification branch share the same LocalConvAttentionTrunk;
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int,
        lora_r: int,
        lora_alpha: int,
        lora_dropout: float,
        target_modules,
        trunk_mid_channels: int,
        trunk_out_channels: int,
        conv_kernel_size: int,
        pool_kernel_size: int,
        pool_stride: int,
        group_norm_groups: int,
        cbam_reduction_ratio: int,
        cbam_spatial_kernel_size: int,
        adaptive_output_size: int,
        reg_hidden_size,
        reg_dropout: float,
        cls_dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = ESM2LoRAEncoder(
            model_name=model_name,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
        )
        hidden_size = self.encoder.hidden_size
        self.trunk = LocalConvAttentionTrunk(
            hidden_size=hidden_size,
            mid_channels=trunk_mid_channels,
            out_channels=trunk_out_channels,
            conv_kernel_size=conv_kernel_size,
            pool_kernel_size=pool_kernel_size,
            pool_stride=pool_stride,
            group_norm_groups=group_norm_groups,
            cbam_reduction_ratio=cbam_reduction_ratio,
            cbam_spatial_kernel_size=cbam_spatial_kernel_size,
            adaptive_output_size=adaptive_output_size,
        )
        self.regression_head = RegressionHead(
            in_features=trunk_out_channels,
            hidden_size=hidden_size if reg_hidden_size is None else reg_hidden_size,
            dropout=reg_dropout,
        )
        self.classification_head = ClassificationHead(
            in_features=trunk_out_channels,
            num_classes=num_classes,
            dropout=cls_dropout,
        )

    def configure_stage(self, stage: int) -> list:

        if stage not in (1, 2):
            raise ValueError(f"stage must be 1 or 2, got {stage!r}")


        for param in self.parameters():
            param.requires_grad = False

        if stage == 1:

            for name, param in self.encoder.esm.named_parameters():
                if "lora" in name.lower():
                    param.requires_grad = True
            modules = (self.trunk, self.regression_head)
        else:

            modules = (self.trunk, self.regression_head, self.classification_head)

        for module in modules:
            for param in module.parameters():
                param.requires_grad = True

        return [(name, param) for name, param in self.named_parameters() if param.requires_grad]

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        token_representations = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.trunk(token_representations)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        shared_features = self.encode(input_ids, attention_mask)
        temperature_prediction = self.regression_head(shared_features)
        interval_logits = self.classification_head(shared_features)
        return temperature_prediction, interval_logits

    def predict_temperature(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:

        shared_features = self.encode(input_ids, attention_mask)
        return self.regression_head(shared_features)
