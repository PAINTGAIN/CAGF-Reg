# CAGF-Reg — 模型架构与数据集

**CAGF-Reg** 是一个面向酶最适催化温度预测的分类辅助回归模型，基于预训练蛋白质语言模型 ESM-2（结合 LoRA 适配）与共享卷积注意力主干构建。


## 概述

CAGF-Reg 由以下模块组成：

1. **ESM-2 + LoRA 编码器**：将氨基酸序列编码为上下文相关的 token 表示；
2. **局部卷积注意力主干**：两个带 CBAM 注意力与归一化的一维卷积块，输出池化后的局部特征向量；
3. **回归头**：基于共享特征预测最适催化温度；
4. **分类头**：基于同一共享特征预测温度区间 logits。

模型的核心结构特点是：**回归分支与分类分支共享同一个卷积注意力主干**。两个任务头接收同一份池化共享特征，从而在特征层面将两个任务耦合起来。

---

## 目录结构

```
CAGF-Reg-architecture/
├── CAGF-Reg_model_architecture.png
├── README.md
├── requirements.txt
├── model.py                       # 顶层入口，统一导出全部模型类
├── __init__.py                    # 包导出
├── data/
│   └── cleaned_enzyme_topts_v1.fasta
└── cagf_reg/
    ├── __init__.py                # 子包导出
    ├── encoder.py                 # ESM2LoRAEncoder：ESM-2 + LoRA 编码器
    ├── cbam.py                    # CBAM1D：一维卷积块注意力模块
    ├── trunk.py                   # LocalConvAttentionTrunk：共享局部卷积注意力主干
    ├── regression_head.py         # RegressionHead：回归头
    ├── classification_head.py     # ClassificationHead：分类头
    └── model.py                   # CAGFReg：顶层模型组装与阶段控制
```

---

## 数据集
FASTA 标题行包含 UniProt 标识以及两个温度注释：

```text
>UniprotID ogt=54;topt=70
```

- `ogt`：酶来源生物的最适生长温度；
- `topt`：酶的最适功能温度；
- 当 `ogt` 缺失时，以 `nan` 表示，例如 `>UniprotID ogt=nan;topt=45`。

文件采用标准 FASTA 格式，可直接使用 Biopython 等工具读取。每条序列的 `topt` 注释给出了该酶的最适催化温度标签。

---

## 模型架构

![CAGF-Reg model architecture](CAGF-Reg_model_architecture.png)

---

## 模块说明

| 模块 | 文件 | 作用 | 输入 → 输出 |
|---|---|---|---|
| `ESM2LoRAEncoder` | `cagf_reg/encoder.py` | 带 LoRA 适配器的 ESM-2 编码器 | `input_ids (B,L)`、`attention_mask (B,L)` → `(B,L,D)` |
| `CBAM1D` | `cagf_reg/cbam.py` | 一维通道注意力与空间注意力模块 | `(B,C,L)` → `(B,C,L)` |
| `LocalConvAttentionTrunk` | `cagf_reg/trunk.py` | 共享局部特征提取主干（两个 Conv1D + CBAM 块） | `(B,L,D)` → `(B,C)` |
| `RegressionHead` | `cagf_reg/regression_head.py` | 任务专用回归 MLP | `(B,C)` → `(B,)` |
| `ClassificationHead` | `cagf_reg/classification_head.py` | 任务专用分类 MLP | `(B,C)` → `(B,K)` |
| `CAGFReg` | `cagf_reg/model.py` | 完整模型 | `input_ids (B,L)`、`attention_mask (B,L)` → `(温度预测 (B,), 区间logits (B,K))` |

---

## 两阶段渐进冻结策略

| 阶段 | 保持冻结 | 设为可训练 | 分支使用 |
|---|---|---|---|
| **Stage I** | ESM-2 预训练主干（以及未启用的分类头） | LoRA 适配器、共享局部卷积注意力主干、回归头 | 回归分支参与学习 |
| **Stage II** | ESM-2 主干及全部 LoRA 适配器 | 共享局部卷积注意力主干、回归头、分类头 | 回归与辅助分类联合训练；分类梯度经共享主干回传 |
| **推理** | 全部参数仅做前向 | — | 回归分支；`predict_temperature()` 计算温度预测 |

Stage I 结束后，模型权重延续至 Stage II。Stage II 训练完成后，推理阶段调用 `predict_temperature()`；`forward()` 返回 `(temperature_prediction, interval_logits)`。

### 接口示例

```python
import torch
from cagf_reg.model import CAGFReg

# 按所需的网络结构创建完整前向模型
model = CAGFReg(...)

# Stage I：开启 LoRA、共享主干和回归头
trainable_stage1 = model.configure_stage(1)
print([name for name, _ in trainable_stage1])

# Stage II：先切换到第二阶段冻结规则，再建立该阶段优化器
trainable_stage2 = model.configure_stage(2)
print([name for name, _ in trainable_stage2])

# 推理：调用回归路径预测温度
model.eval()
with torch.no_grad():
    temperature = model.predict_temperature(input_ids, attention_mask)
```
