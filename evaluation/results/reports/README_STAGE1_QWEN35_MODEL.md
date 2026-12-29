---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
tags:
  - deepfake-detection
  - qwen3.5
  - lora
  - stage1
---

# VRAG-DFD Stage1 Qwen3.5-2B（LoRA adapter，2026-12-25）

Stage-1 视觉对齐 LoRA 权重：在 `Qwen/Qwen3.5-2B`（post-trained，非 Base）上，用 FF++ c23 cap8 1:1 平衡数据训练短问答（`Verdict: REAL/FAKE`），不使用 RAG/F-CoT。

## 训练配置

- 基座：`Qwen/Qwen3.5-2B`
- 数据：`stage1_train_cap8_bal.jsonl`（8,464 条：4,232 real + 4,232 fake，FF++ c23，cap8 后下采样到 1:1）
- 3 epoch，lr 5e-5，LoRA r=128 / α=256 / all-linear（LLM+ViT+Aligner），bs 1 × GA 8，`max_pixels=1003520`，`enable_thinking=false`
- 训练框架：ms-swift 4.6.2 + transformers 5.20.2 + peft 0.21.3（独立 venv）
- 训练用时：6h15m；train_loss 0.0476，token_acc 0.9896；可训练参数 186.7M（7.78%）
- adapter：`adapter_model.safetensors`（713MB）

## 评估（short-QA，每集 480 帧，无 RAG）

| 测试集 | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---:|---:|---:|---:|---:|
| FF++ test480 | 0.9750 | 0.9792 | 0.9708 | 0.9934 | 1.0000 |
| CDF-v1 | 0.5854 | 0.7958 | 0.3750 | 0.6759 | 0.6961 |
| CDF-v2 | 0.5896 | 0.6375 | 0.5417 | 0.6412 | 0.6432 |
| DFDC | 0.6125 | 0.6125 | 0.6125 | 0.7148 | 0.7483 |
| WDF | 0.5667 | 0.7833 | 0.3500 | 0.6278 | 0.6022 |
| **Macro(5)** | **0.6658** | **0.7617** | **0.5700** | **0.7306** | **0.7380** |

说明：外部四集泛化仍弱（CDF/WDF 偏 FAKE），瓶颈在 Stage1 数据配方（8.5k cap8_bal、无 Albumentations、全帧训练 vs 外部人脸裁块），不是基座。Qwen3.5-2B 零样本五集接近随机（FF++ Frame AUC 0.60）。

## 使用（LoRA）

```python
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

base = Qwen3_5ForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base, "Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-lora-20261225")
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B")
```

推理时 `apply_chat_template(..., enable_thinking=False)`，系统提示使用 `prompts_stage1.txt`。

## 文件

- `adapter_model.safetensors`, `adapter_config.json`：LoRA adapter
- `args.json`, `trainer_state.json`, `additional_config.json`：训练参数与状态
- `results/`：五测试集预测 jsonl、指标 json、评估报告
