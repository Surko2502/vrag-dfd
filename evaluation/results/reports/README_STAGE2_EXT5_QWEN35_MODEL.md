---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
tags:
  - deepfake-detection
  - qwen3.5
  - lora
  - stage2
  - domain-adaptation
  - external-finetune
  - fcot
---

# VRAG-DFD Stage2 Ext5（在 Stage2 mixed 基础上，外部四集 F-CoT 单独继续微调 5 epoch，2026-12-29）

在 Stage2 mixed 最终 adapter（checkpoint-17376）基础上，只用外部四集 F-CoT 2,000 条继续微调 5 epoch，用于进一步做外部域适配。

## 数据

- `fcot_qwen35_plus_ext2000.jsonl`：CDF-v1 / CDF-v2 / DFDC / WDF 各 500 条（各 250 REAL + 250 FAKE），Qwen3-VL-Plus 重新生成的 RAG F-CoT，CLIP-LoRA top-5 报告；已排除测试视频
- 5 epoch = 5,000 步（2,000 条 / 有效 batch 2）

## 训练配置

- 初始化：Stage2 mixed 最终 adapter（`Surko2609/VRAG-DFD-Stage2-Mixed-FCoT-Qwen3.5-2B-20261229`，checkpoint-17376）
- 基座：`Qwen/Qwen3.5-2B`，LoRA r=128 / α=256 / all-linear
- `freeze_vit=true`，`freeze_aligner=false`，gradient checkpointing，max_length=4608，max_pixels=1003520
- 5 epoch，lr **1e-5**，bs 1 × GA 2，warmup_ratio 0.05，weight_decay 0.01
- 每 1,000 步保存 checkpoint（最终 checkpoint-5000）
- 运行时间：**1 小时 57 分 40 秒**（1.41 s/it）

## 评估（RAG + F-CoT，CLIP-LoRA top-5，完整 480 帧 × 5 集）

vLLM 生成（max_tokens=2048）+ teacher-forcing 重算 P(Fake)；解析失败全部为 0。

| 测试集 | n | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---:|---:|---:|---:|---:|---:|
| FF++ | 480 | 0.9458 | 0.9125 | 0.9792 | 0.9764 | 0.9825 |
| CDF-v1 | 480 | 0.8896 | 0.8875 | 0.8917 | 0.9112 | 0.9720 |
| CDF-v2 | 480 | 0.7917 | 0.6375 | 0.9458 | 0.8863 | 0.8886 |
| DFDC | 480 | 0.6667 | 0.8792 | 0.4542 | 0.6771 | 0.8819 |
| WDF | 480 | 0.7250 | 0.6583 | 0.7917 | 0.7399 | 0.8022 |
| **Macro(5)** | - | **0.8038** | - | - | **0.8382** | **0.9054** |
| **Macro(外部4)** | - | **0.7682** | - | - | **0.8036** | **0.8862** |

### 对比（完整 480 帧 × 5 集，RAG F-CoT）

| 模型 | Macro Acc | Macro Frame AUC | Macro Video AUC | 外部4 Acc | 外部4 Frame AUC | 外部4 Video AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage1 5ep 外部微调（无 RAG） | 0.8313 | 0.9061 | 0.9364 | 0.8052 | 0.8856 | 0.9235 |
| Stage2 mixed | 0.7708 | 0.8237 | 0.8947 | 0.7312 | 0.7882 | 0.8720 |
| **Stage2 ext5（本模型）** | **0.8038** | **0.8382** | **0.9054** | **0.7682** | **0.8036** | **0.8862** |

- 相比 Stage2 mixed：Macro Acc **+3.3 pt**、Frame AUC **+1.45 pt**、Video AUC **+1.07 pt**；外部 4 集 Acc **+3.7 pt**、Frame AUC **+1.54 pt**、Video AUC **+1.42 pt**
- FF++ 也同步提升：Acc 0.9292 → 0.9458，Frame AUC 0.9659 → 0.9764；Video AUC 0.9856 → 0.9825 微降
- CDF-v1 提升最明显（Acc 0.7958 → 0.8896，Frame AUC 0.8336 → 0.9112）；DFDC Video AUC 0.7969 → 0.8819，但 Frame Acc/AUC 仍偏低；WDF Video AUC 0.8609 → 0.8022 有所下降
- 与无 RAG 的 Stage1 5ep 相比，RAG F-CoT 仍有差距（Macro Acc -2.75 pt，Frame AUC -6.79 pt，Video AUC -3.1 pt），但外部 4 集差距已缩小到约 3.7 / 8.2 / 3.7 pt

## 使用（LoRA）

```python
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

base = Qwen3_5ForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(
    base, "Surko2609/VRAG-DFD-Stage2-Ext5-FCoT-Qwen3.5-2B-20261229"
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B")
```

推理使用 `prompts.txt`，`enable_thinking=False`。

## 文件

- `adapter_model.safetensors`、`adapter_config.json`、`additional_config.json`、`args.json`、`trainer_state.json`、`training_args.bin`
- `results/`：5 集 rescored 预测 jsonl、指标 json、评估摘要
- `README.md`
