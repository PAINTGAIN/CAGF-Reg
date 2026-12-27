"""带 LoRA 适配器的 ESM-2 蛋白质语言模型编码器"""

import torch
import torch.nn as nn
from transformers import AutoModel
from peft import LoraConfig, TaskType, get_peft_model


class ESM2LoRAEncoder(nn.Module):
    """带 LoRA 适配器的 ESM-2 编码器。
    在注意力投影层上注入 LoRA 适配器，返回最后一层上下文 token 表示。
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
