## Overview

CAGF-Reg consists of the following modules:

1. **ESM-2 + LoRA encoder**: Encodes amino acid sequences into context-dependent token representations;
2. **Local convolutional attention trunk**: Two one-dimensional convolutional blocks with CBAM attention and normalization, outputting pooled local feature vectors;
3. **Regression head**: Predicts the optimal catalytic temperature based on shared features;
4. **Classification head**: Predicts temperature interval logits based on the same shared features.

The core structural characteristic of the model is: **the regression branch and the classification branch share the same convolutional attention trunk**. The two task heads receive the same pooled shared features, thereby coupling the two tasks at the feature level.

---

## Directory Structure

```
CAGF-Reg-architecture/
├── CAGF-Reg_model_architecture.png
├── README.md
├── requirements.txt
├── model.py                       # Top-level entry point, uniformly exporting all model classes
├── __init__.py                    # Package exports
├── data/
│   └── cleaned_enzyme_topts_v1.fasta
└── cagf_reg/
    ├── __init__.py                # Subpackage exports
    ├── encoder.py                 # ESM2LoRAEncoder: ESM-2 + LoRA encoder
    ├── cbam.py                    # CBAM1D: One-dimensional convolutional block attention module
    ├── trunk.py                   # LocalConvAttentionTrunk: Shared local convolutional attention trunk
    ├── regression_head.py         # RegressionHead: Regression head
    ├── classification_head.py     # ClassificationHead: Classification head
    └── model.py                   # CAGFReg: Top-level model assembly and stage control
```

---

## Dataset

```text
>UniprotID ogt=54;topt=70
```
- `topt`: the optimal catalytic temperature of the enzyme;

The file is in the standard FASTA format and can be read directly using tools such as Biopython. The `topt` annotation of each sequence provides the optimal catalytic temperature label of the enzyme.

---

## Model Architecture

![CAGF-Reg model architecture](CAGF-Reg_model_architecture.png)

---

## Module Description

| Module | File | Function | Input → Output |
|---|---|---|---|
| `ESM2LoRAEncoder` | `cagf_reg/encoder.py` | ESM-2 encoder with LoRA adapters | `input_ids (B,L)`, `attention_mask (B,L)` → `(B,L,D)` |
| `CBAM1D` | `cagf_reg/cbam.py` | One-dimensional channel attention and spatial attention module | `(B,C,L)` → `(B,C,L)` |
| `LocalConvAttentionTrunk` | `cagf_reg/trunk.py` | Shared local feature extraction trunk (two Conv1D + CBAM blocks) | `(B,L,D)` → `(B,C)` |
| `RegressionHead` | `cagf_reg/regression_head.py` | Task-specific regression MLP | `(B,C)` → `(B,)` |
| `ClassificationHead` | `cagf_reg/classification_head.py` | Task-specific classification MLP | `(B,C)` → `(B,K)` |
| `CAGFReg` | `cagf_reg/model.py` | Complete model | `input_ids (B,L)`, `attention_mask (B,L)` → `(temperature prediction (B,), interval logits (B,K))` |

---

## Two-Stage Gradual Freezing Strategy

| Stage | Kept Frozen | Set as Trainable | Branch Usage |
|---|---|---|---|
| **Stage I** | ESM-2 pretrained backbone (and the inactive classification head) | LoRA adapters, shared local convolutional attention trunk, regression head | Regression branch participates in learning |
| **Stage II** | ESM-2 backbone and all LoRA adapters | Shared local convolutional attention trunk, regression head, classification head | Regression and auxiliary classification are trained jointly; classification gradients are backpropagated through the shared trunk |
| **Inference** | All parameters only perform forward propagation | — | Regression branch; `predict_temperature()` computes the temperature prediction |

After Stage I ends, the model weights carry over to Stage II. After Stage II training is complete, the inference stage calls `predict_temperature()`; `forward()` returns `(temperature_prediction, interval_logits)`.

### Interface Example

```python
import torch
from cagf_reg.model import CAGFReg

# Create a complete forward model according to the required network structure
model = CAGFReg(...)

# Stage I: Enable LoRA, the shared trunk, and the regression head
trainable_stage1 = model.configure_stage(1)
print([name for name, _ in trainable_stage1])

# Stage II: First switch to the second-stage freezing rules, then create the optimizer for this stage
trainable_stage2 = model.configure_stage(2)
print([name for name, _ in trainable_stage2])

# Inference: Call the regression path to predict temperature
model.eval()
with torch.no_grad():
    temperature = model.predict_temperature(input_ids, attention_mask)
```
