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

# VRAG-DFD Stage2 全量（Qwen3.5-2B + CLIP-LoRA 报告，2026-12-27）

Stage-2 取证 F-CoT SFT 的完整版 LoRA adapter：从 Stage1（full85k + Albumentations + 裁块续训）adapter 初始化，用 CLIP-LoRA top-5 检索报告的 10,880 条 1:1 数据训练 2 epoch。

## 训练配置

- 基座：`Qwen/Qwen3.5-2B`
- 初始化：`Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-full85k-aug-bal-crop-20261226`（`checkpoint-4230`）
- 数据：`rag_finetune_data_cap8_clip_lora_full_bal.jsonl`（10,880 条：5,440 real + 5,440 fake；CLIP-LoRA KB `ffpp_sowaiba_clip_lora` top-5 报告，排除自身；数据仓库 `Surko2609/VRAG-DFD-Stage2-CLIP-LoRA-20261226`）
- 配置：ms-swift 4.6.2，LoRA r=128 / α=256 / all-linear，`--freeze_vit true`，`--freeze_aligner false`，2 epoch（10,880 步），lr 3e-5，bs 1 × GA 2，max_length 4096，max_pixels 1003520，`enable_thinking=false`，system prompt `prompts.txt`
- 运行时：4h 08m 34s，train_loss 0.3993，末段 token_acc ≈ 0.91–0.94，显存峰值 21.3GB；adapter 713MB

## 评估（RAG + F-CoT，CLIP-LoRA 原始 top-5 检索，无 reranker / 无自适应 k）

`y_pred = P(Fake)` 取自 teacher-forcing 在 `<verdict>` 决策 token 位置的 Real/Fake 归一化概率（修复了初次评估取到 CoT 前段 token 的 bug）；Acc/FAKE/REAL recall 按 `<verdict>` 文本解析。

| 测试集 | n | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC | `<verdict>` 合规 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FF++ | 480 | 0.8896 | 0.9917 | 0.7875 | 0.8718 | 0.9962 | 478/480 |
| CDF-v1 | 120 | 0.6583 | 0.9333 | 0.3833 | 0.7561 | 0.8229 | 120/120 |
| CDF-v2 | 120 | 0.6583 | 0.7333 | 0.5833 | 0.6669 | 0.6972 | 119/120 |
| DFDC | 120 | 0.6417 | 0.6667 | 0.6167 | 0.6414 | 0.7188 | 119/120 |
| WDF | 120 | 0.7917 | 0.9000 | 0.6833 | 0.7656 | 0.8000 | 119/120 |
| FF++ 40 帧分层子集 | 40 | 0.9250 | 1.0000 | 0.8500 | 0.9175 | 0.9175 | 40/40 |

对比：
- 旧 Stage2 v2 pilot 3B（FF++ 480，Effort 报告）：Acc 0.7958 / FAKE 0.9292 / REAL 0.6625 / Frame AUC 0.8386 / Video AUC 0.9738
- 本模型 pilot（2,558 条）：40 帧子集 Acc 0.8500 / Frame AUC 0.7775
- 外部 4 集为各 120 帧分层子集（60 real + 60 fake）；完整 480 帧外部评估未跑。CDF-v1 REAL recall 仍偏低（0.383），外部泛化仍明显弱于 DefakerOne2。

## 使用（LoRA）

```python
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

base = Qwen3_5ForConditionalGeneration.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "Surko2609/VRAG-DFD-Stage2-CLIP-LoRA-Qwen3.5-2B-full-20261227")
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B")
```

推理 `apply_chat_template(..., enable_thinking=False)`，system prompt 用 `prompts.txt`，user prompt 为 `<image>` + `[Retrieval Report (RAG Context)]`（CLIP-LoRA top-5）。

## 文件

- `adapter_model.safetensors`、`adapter_config.json`、`additional_config.json`
- `args.json`、`trainer_state.json`、`training_args.bin`
- `results/`：重算后的预测 jsonl（`*_rescored.jsonl`）、`s2full_rescored_metrics.json`、`s2full_rescored_summary.txt`
- `README.md`
