---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
tags:
  - deepfake-detection
  - qwen3.5
  - lora
  - stage1
  - albumentations
  - face-crop-augmentation
---

# VRAG-DFD Stage1 Qwen3.5-2B full-85k + Albumentations + 裁块视角（续训版，2026-12-26）

Stage-1 视觉对齐 LoRA 权重：从 `full85k+aug 1:1` 的 Stage1 adapter（`VRAG-DFD-Stage1-Qwen3.5-2B-full85k-aug-bal-20261226`）继续训练，加入模拟外部人脸裁块视角的增强。

## 数据与增强

- 平衡集：全量 FF++ 85,131 帧增强后抽 16,920 real + 随机 16,920 fake = 33,840 条 1:1（seed 42）
- 每条样本 50/50 分流（seed 20261226）：
  - **裁块视角（17,068 条）**：中心区域随机裁块（短边 20%–42%，中心 jitter ±12%/±10%）→ 缩放到 224 或 256 → `HorizontalFlip(p=0.5)` + `ImageCompression(quality_range=(30,95), p=0.6)` + `HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.5)`，JPEG Q95
  - **全帧视角（16,772 条）**：沿用全帧增强图（HFlip/压缩/HSV）
- 说明：外部四集（CDF-v1/v2、DFDC、WDF）均为 224×224/256×256 人脸裁块，而原 FF++ 为 1920×1080/1280×720 整帧；裁块视角用于模拟这一域差异。未使用任何外部数据集图片参与训练。

## 训练配置

- 基座：`Qwen/Qwen3.5-2B`
- 初始化：`checkpoint-4230`（full85k+aug 1:1 adapter）
- LoRA r=128 / α=256 / all-linear（LLM + ViT + Aligner），`freeze_vit=false`、`freeze_aligner=false`
- 1 epoch（4,230 步），**lr 2e-5**（续训用较低学习率），bs 1 × GA 8，`max_pixels=1003520`，`max_length=2048`，`enable_thinking=false`
- 用时 4h43m，train_loss 0.0492；可训练参数 186.7M（7.78%）；adapter 713MB

## 评估（short-QA，每集 480 帧，无 RAG）

| 测试集 | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---:|---:|---:|---:|---:|
| FF++ test480 | 0.9729 | 0.9708 | 0.9750 | 0.9970 | 1.0000 |
| CDF-v1 | 0.6271 | 0.7833 | 0.4708 | 0.7212 | 0.7445 |
| CDF-v2 | 0.6021 | 0.4542 | 0.7500 | 0.6932 | 0.6964 |
| DFDC | 0.6438 | 0.4250 | 0.8625 | 0.7618 | 0.8368 |
| WDF | 0.5979 | 0.5583 | 0.6375 | 0.6566 | 0.6543 |
| **Macro(5)** | **0.6887** | **0.6383** | **0.7392** | **0.7660** | **0.7864** |

对比（Macro）：无裁块 full85k+aug 1:1 为 Acc 0.6750 / Frame AUC 0.7378 / Video AUC 0.7658；cap8_bal 为 0.6658 / 0.7306 / 0.7380；Stage1 v2 3B 为 0.6554 / 0.7169 / 0.7367；DefakerOne2 为 0.9267 / 0.9535 / 0.9637。裁块续训在 CDF-v1、CDF-v2、DFDC 上提升明显，FF++ 保持 0.973/0.997，WDF 的 Video AUC 下降但 REAL recall 更平衡（.308→.638）。

## 使用（LoRA）

```python
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

base = Qwen3_5ForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base, "Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-full85k-aug-bal-crop-20261226")
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B")
```

推理 `apply_chat_template(..., enable_thinking=False)`，系统提示用 `prompts_stage1.txt`。

## 文件

- `adapter_model.safetensors`、`adapter_config.json`、`additional_config.json`
- `args.json`、`trainer_state.json`、`training_args.bin`
- `results/`：五测试集预测 jsonl、指标 json
- `README.md`
