---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
tags:
  - deepfake-detection
  - qwen3.5
  - lora
  - stage2
  - rag
  - clip-lora
---

# VRAG-DFD Stage2 pilot（Qwen3.5-2B + CLIP-LoRA 报告，2026-12-27）

Stage-2 取证 F-CoT SFT 的 pilot LoRA adapter：从 Stage1（full85k+Aug+裁块续训）adapter 初始化，用 CLIP-LoRA top-5 检索报告的 2,558 条 1:1 数据训练。

## 训练配置

- 基座：`Qwen/Qwen3.5-2B`
- 初始化：`Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-full85k-aug-bal-crop-20261226` 的 `checkpoint-4230`
- 数据：`rag_finetune_data_cap8_clip_lora_bal.jsonl`（2,558 条：1,279 real + 1,279 fake；CLIP-LoRA KB `ffpp_sowaiba_clip_lora` top-5 报告，排除自身）
- 配置：ms-swift 4.6.2，LoRA r=128 / α=256 / all-linear，`--freeze_vit true`、`--freeze_aligner false`，2 epoch（2,558 步），lr 3e-5，bs 1 × GA 2，max_length 4096，max_pixels 1003520，`enable_thinking=false`，system prompt `prompts.txt`
- 运行时：59m24s，train_loss 0.5982，token_acc 0.8685，显存峰值 20.7GB；adapter 713MB

## 评估

### RAG + CLIP-LoRA 协议（FF++ 40 帧分层子集：20 fake 跨 4 种方法 + 20 real；因 transformers 下 Qwen3.5 生成慢，完整 480 帧未跑）

| 指标 | 本 pilot（CLIP-LoRA 报告） | 旧 Stage2 v2 pilot 3B（Effort 报告，同 40 帧 id） |
|---|---:|---:|
| Acc | 0.8500 | 0.8250 |
| FAKE recall | 0.9500 | 0.9500 |
| REAL recall | 0.7500 | 0.7000 |
| Frame AUC (P_fake) | 0.7000 | 0.8250 |
| 三段式格式 / `<verdict>` 合规 | 40/40 | — |
| 平均输出长度 | 3,691 字符 | — |

说明：本 pilot 的 Acc/召回与旧 3B Stage2 v2 pilot 相当或略好，连续 P(Fake) 的帧 AUC 偏低（0.70 vs 0.825），可能是输出更长/概率校准差异或子集波动。完整 480 帧 RAG 评估与外部四集评估待后续（需更快的 vLLM/SGLang 推理环境）。

## 使用（LoRA）

```python
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

base = Qwen3_5ForConditionalGeneration.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "Surko2609/VRAG-DFD-Stage2-CLIP-LoRA-Qwen3.5-2B-pilot-20261227")
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B")
```

推理 `apply_chat_template(..., enable_thinking=False)`，system prompt 用 `prompts.txt`。

## 文件

- `adapter_model.safetensors`、`adapter_config.json`、`additional_config.json`
- `args.json`、`trainer_state.json`、`training_args.bin`
- `results/qwen35_s2pilot_rag_sub40.jsonl`（40 帧 RAG 预测）
- `README.md`
