---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
tags:
  - deepfake-detection
  - qwen3.5
  - lora
  - stage1
  - domain-adaptation
  - external-finetune
---

# VRAG-DFD Stage1 Qwen3.5-2B 外部 1000 对微调 5 epoch 版（2026-12-28）

从 1 epoch 外部域微调 adapter 继续训练 5 个 epoch，仍使用 CDF-v1 / CDF-v2 / DFDC / WDF 四个外部数据集测试集外的 1,000 对 real/fake 图片（2,000 张，1,000 real + 1,000 fake）。

> 注意：这是外部域训练集上的域适配实验，不是严格零样本跨数据集协议；所有训练视频均排除测试视频/官方 testing list，与测试集 `video_id` 重叠为 0。

## 数据（与 1 epoch 版完全一致）

| 数据集 | 选图来源 | 视频数 | 尺寸 | 测试集排除 |
|---|---|---:|---|---|
| CDF-v1 | 官方 `Celeb-DF-v1.zip`，每视频 1 帧 | 500 个不同视频（real 250 / fake 250） | 256×256 | 官方 testing list 100 + manifest 100 |
| CDF-v2 | 官方 `Celeb-DF-v2.zip`，每视频 1 帧，与 CDF-v1 视频不相交 | 500 个不同视频（real 250 / fake 250） | 256×256 | 官方 testing list 518 + manifest 418 |
| DFDC | HF `Shironx/DFDC_Opencv_Face_Crops` 非测试 npz，每视频 2 帧 | 250 个视频（real 125 / fake 125） | 224×224 | 48 个测试视频 |
| WDF | HF `xingjunm/WildDeepfake` `real_train` / `fake_train` 分片 | 97 个视频（real 47 / fake 50） | 224×224 | 43 个测试视频 |

- 合计 1,000 对 = 2,000 张（1000 REAL / 1000 FAKE），全部可读、无缺失、测试视频重叠 0。
- DFDC 原始 float32 `[0,1]` 已按 `*255` 转 uint8。

## 训练配置

- 初始化：1 epoch 外部微调版 adapter（`Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-ext1000-ft-20261228`，checkpoint-250）
- 基座：`Qwen/Qwen3.5-2B`；LoRA r=128 / α=256 / all-linear，`freeze_vit=false`、`freeze_aligner=false`
- **再训练 5 epoch（1,250 步）**，lr **1e-5**，bs 2 × GA 4（有效 batch 8），warmup_ratio 0.05，weight_decay 0.01
- `max_length=2048`，`max_pixels=1003520`，`enable_thinking=false`，system prompt `prompts_stage1.txt`
- 每个 epoch 保存 checkpoint（250/500/750/1000/1250）
- 运行时间：**52 分 47 秒**（2.53 s/it），train_loss **0.01169**，显存峰值 7.5GB；adapter 713MB

## 评估（short-QA，完整 480 帧 × 5 集，无 RAG）

| 测试集 | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC | 解析失败 |
|---|---:|---:|---:|---:|---:|---:|
| FF++ 480 | 0.9354 | 0.8875 | 0.9833 | 0.9881 | 0.9881 | 0 |
| CDF-v1 480 | 0.8771 | 0.9167 | 0.8375 | 0.9359 | 0.9610 | 0 |
| CDF-v2 480 | 0.8667 | 0.8292 | 0.9042 | 0.9406 | 0.9452 | 0 |
| DFDC 480 | 0.7625 | 0.9125 | 0.6125 | 0.8694 | 0.9531 | 0 |
| WDF 480 | 0.7146 | 0.5667 | 0.8625 | 0.7964 | 0.8348 | 0 |
| **Macro(5)** | **0.8313** | **0.8225** | **0.8400** | **0.9061** | **0.9364** | - |
| **Macro(外部4)** | **0.8052** | - | - | **0.8856** | **0.9235** | - |

### 与之前版本对比（同一测试集、同一评估脚本）

| 版本 | Macro Acc | Macro Frame AUC | Macro Video AUC | 外部4 Acc | 外部4 Frame AUC | 外部4 Video AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage1 3 epoch（无外部微调） | 0.6988 | 0.7632 | 0.7885 | 0.6313 | 0.7046 | 0.7360 |
| 外部 1000 对微调 1 epoch | 0.7921 | 0.8738 | 0.9142 | 0.7516 | 0.8437 | 0.8937 |
| **外部 1000 对微调 5 epoch** | **0.8313** | **0.9061** | **0.9364** | **0.8052** | **0.8856** | **0.9235** |

- 相比 1 epoch：Macro Acc **+3.9 pt**、Frame AUC **+3.2 pt**、Video AUC **+2.2 pt**；外部 4 集 Acc **+5.4 pt**、Frame AUC **+4.2 pt**、Video AUC **+3.0 pt**。
- 分集：DFDC 提升最大（Acc +7.7 pt，Frame AUC +7.6 pt），CDF-v2 +6.9 / +4.0，CDF-v1 +4.6 / +2.5，WDF +2.3 / +2.7。
- 代价：FF++ 同分布继续下降（Acc 0.9542 → 0.9354，Frame AUC 0.9944 → 0.9881，Video AUC 0.9962 → 0.9881），体现外部域适配的域偏移/遗忘。
- 全部 5 集解析失败 0。

## 使用（LoRA）

```python
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

base = Qwen3_5ForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(
    base, "Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-ext1000-ft-5ep-20261228"
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B")
```

推理时 `apply_chat_template(..., enable_thinking=False)`，system prompt 使用 `prompts_stage1.txt`。

## 文件

- `adapter_model.safetensors`、`adapter_config.json`、`additional_config.json`
- `args.json`、`trainer_state.json`、`training_args.bin`
- `results/`：五测试集预测 jsonl、指标 json、评估摘要
- `README.md`
