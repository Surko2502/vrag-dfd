---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
tags:
  - deepfake-detection
  - qwen3.5
  - lora
  - stage1
  - albumentations
---

# VRAG-DFD Stage1 Qwen3.5-2B full-85k + Albumentations 1:1 平衡版（2026-12-26）

Stage-1 视觉对齐 LoRA 权重：在 `Qwen/Qwen3.5-2B` 上，用 FF++ 全量 85,131 帧（补全缺失帧后）做 Albumentations 增强并 1:1 平衡采样到 33,840 条，短问答训练 `Verdict: REAL/FAKE`。

## 数据与增强

- 原始数据：`stage1_train.jsonl`，85,131 条（真实 16,920 / 伪造 68,211，FF++ c23，约 1:4，2,665 个视频、699 源、32 帧/视频）
  - 云端原本仅保留 37,792 帧；缺失 47,339 帧从重新下载的 FF++ C23 zip（17.9GB，sha256 `914870ed...`）中抽取，0 错误
- 增强（Albumentations 2.0.8，离线生成 1 张/样本，JPEG 质量 95）：
  - `HorizontalFlip(p=0.5)`
  - `ImageCompression(quality_range=(30,95), p=0.6)`
  - `HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.5)`
- 平衡采样：全部 16,920 real + 随机 16,920 fake（seed=42）= **33,840 条 1:1**
  - 说明：同数据不做平衡（自然 1:4、1 epoch）会坍缩为全判 FAKE（FF++ Acc 0.500 / Frame AUC 0.488）；1:1 为修复坍缩的务实设置，不是论文原始分布（论文 Stage-1 为 FF++ 自然 1:4）

## 训练配置

- 基座：`Qwen/Qwen3.5-2B`；LoRA r=128 / α=256 / all-linear（LLM + ViT + Aligner），`freeze_vit=false`、`freeze_aligner=false`
- 1 epoch（4,230 步），lr 5e-5，bs 1 × GA 8，`max_pixels=1003520`，`max_length=2048`，`enable_thinking=false`
- 框架：ms-swift 4.6.2 + transformers 5.20.2 + peft 0.21.3（独立 venv `/root/swift462_venv`）
- 用时 4h38m，train_loss 0.0582；可训练参数 186.7M（7.78%）；adapter 713MB

## 评估（short-QA，每集 480 帧，无 RAG）

| 测试集 | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---:|---:|---:|---:|---:|
| FF++ test480 | 0.9563 | 0.9667 | 0.9458 | 0.9907 | 0.9950 |
| CDF-v1 | 0.5667 | 0.8292 | 0.3042 | 0.6587 | 0.6698 |
| CDF-v2 | 0.5958 | 0.6083 | 0.5833 | 0.6358 | 0.6488 |
| DFDC | 0.6500 | 0.7708 | 0.5292 | 0.7292 | 0.8003 |
| WDF | 0.6062 | 0.9042 | 0.3083 | 0.6744 | 0.7152 |
| **Macro(5)** | **0.6750** | **0.8158** | **0.5342** | **0.7378** | **0.7658** |

对比（Macro）：cap8_bal 版 Acc 0.6658 / Frame AUC 0.7306 / Video AUC 0.7380；Stage1 v2 3B 0.6554 / 0.7169 / 0.7367；DefakerOne2 0.9267 / 0.9535 / 0.9637。全量+增强+平衡在 DFDC/WDF 上提升（DFDC Video AUC .748→.800，WDF Video AUC .602→.715），但外部泛化仍远弱于 DefakerOne2，CDF-v1/WDF 仍偏 FAKE。

## 使用（LoRA）

```python
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

base = Qwen3_5ForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base, "Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-full85k-aug-bal-20261226")
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B")
```

推理 `apply_chat_template(..., enable_thinking=False)`，系统提示用 `prompts_stage1.txt`。

## 文件

- `adapter_model.safetensors`、`adapter_config.json`、`additional_config.json`
- `args.json`、`trainer_state.json`、`training_args.bin`
- `results/`：五测试集预测 jsonl、指标 json
- `README.md`
