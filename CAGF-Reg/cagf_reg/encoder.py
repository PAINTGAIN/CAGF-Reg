"""ESM-2 protein language model encoder with LoRA adapters"""

import torch
import torch.nn as nn
from transformers import AutoModel
from peft import LoraConfig, TaskType, get_peft_model


class ESM2LoRAEncoder(nn.Module):
    """ESM-2 encoder with LoRA adapters.
    Injects LoRA adapters into the attention projection layers and returns the last-layer contextual token representations.
    """

    def __init__(
        self,
        model_name: str,
        lora_r: int,
        lora_alpha: int,
        lora_dropout: float,
        target_modules,
    ) -> None:
        super().__init__()
        base_model = AutoModel.from_pretrained(model_name)
        lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            inference_mode=False,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(target_modules),
        )
        self.esm = get_peft_model(base_model, lora_config)
        self.hidden_size = self.esm.config.hidden_size

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state
