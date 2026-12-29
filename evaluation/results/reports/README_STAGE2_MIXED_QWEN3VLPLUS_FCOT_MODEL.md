---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
tags:
  - deepfake-detection
  - qwen3.5
  - lora
  - stage2
  - rag
  - fcot
  - qwen3-vl-plus
---

# VRAG-DFD Stage2 Mixed F-CoT（Qwen3.5-2B，Qwen3-VL-Plus 自生成 F-CoT + 短问答回放，2026-12-29）

从 Stage1 5 epoch 外部微调 adapter 初始化的 Stage2 全量混合训练 adapter：使用 Qwen3-VL-Plus 重新生成的 F-CoT 数据（FF++ + 外部四集）并混入短问答回放，以在训练 RAG F-CoT 的同时保留 Stage1 的视觉能力与外部域能力。

## 训练数据（17,376 条，1:1 平衡）

| 子集 | 条数 | REAL / FAKE | 说明 |
|---|---:|---|---|
| 新 F-CoT（FF++ 1:1 平衡） | 10,816 | 5,408 / 5,408 | Qwen3-VL-Plus 重新生成，CLIP-LoRA top-5 报告，替代作者 gold assistant |
| 新 F-CoT（外部四集） | 2,000 | 1,000 / 1,000 | CDF-v1/CDF-v2/DFDC/WDF 各 500 张测试集外训练图 |
| FF++ 短问答回放 | 2,560 | 1,280 / 1,280 | 阶段一短问答格式 |
| 外部四集短问答回放 | 2,000 | 1,000 / 1,000 | 与外部 F-CoT 同批图片 |
| **合计** | **17,376** | **8,688 / 8,688** | 每条带 per-sample system prompt（F-CoT 用 `prompts.txt`，短问答用 `prompts_stage1.txt`） |

- F-CoT 生成模型：`qwen3-vl-plus`；计划 6,719 张 FF++ 唯一图中有 40 张被内容审核拒绝，实际生成 6,679 张；外部 2,000 张全部成功。
- 外部 2,000 张中有 541 条 top-5 检索多数票与真标签冲突，生成答案已要求识别并拒绝检索噪声。

## 训练配置

- 基座：`Qwen/Qwen3.5-2B`
- 初始化：Stage1 5 epoch 外部微调 adapter（`Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-ext1000-ft-5ep-20261228`）
- LoRA r=128 / α=256 / all-linear，`freeze_vit=true`，`freeze_aligner=false`，gradient checkpointing
- 2 epoch（17,376 步），lr **2e-5**，bs 1 × GA 2，`max_length=4608`，`max_pixels=1003520`，`enable_thinking=false`
- 运行时间：**7 小时 17 分**（1.51 s/it），最终 checkpoint-17376（adapter 713MB）
- 每 8,688 步保存 checkpoint（epoch 1 / epoch 2）

## 评估（RAG + F-CoT，CLIP-LoRA top-5，完整 480 帧 × 5 集）

vLLM 生成 + teacher-forcing 在 `<verdict>` 位置重算 P(Fake)；初始 max_tokens=1024 时有 127/2400 条 `<verdict>` 被截断，已用 max_tokens=2048 补跑这些样本并重新 rescore，最终解析失败 0。

| 测试集 | n | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC | 解析失败 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FF++ | 480 | 0.9292 | 0.9208 | 0.9375 | 0.9659 | 0.9856 | 0 |
| CDF-v1 | 480 | 0.7958 | 0.8500 | 0.7417 | 0.8336 | 0.9435 | 0 |
| CDF-v2 | 480 | 0.7458 | 0.5792 | 0.9125 | 0.8776 | 0.8866 | 0 |
| DFDC | 480 | 0.6438 | 0.8750 | 0.4125 | 0.6588 | 0.7969 | 0 |
| WDF | 480 | 0.7396 | 0.6708 | 0.8083 | 0.7826 | 0.8609 | 0 |
| **Macro(5)** | - | **0.7708** | - | - | **0.8237** | **0.8947** | - |
| **Macro(外部4)** | - | **0.7312** | - | - | **0.7882** | **0.8720** | - |

### 对比（同为完整 480 帧 × 5 集）

| 模型 | Macro Acc | Macro Frame AUC | Macro Video AUC | 外部4 Acc | 外部4 Frame AUC | 外部4 Video AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage1 5 epoch 外部微调（无 RAG） | 0.8313 | 0.9061 | 0.9364 | 0.8052 | 0.8856 | 0.9235 |
| **Stage2 Mixed（本模型，RAG F-CoT）** | **0.7708** | **0.8237** | **0.8947** | **0.7312** | **0.7882** | **0.8720** |
| 旧 Stage2 全量（作者 gold，FF++ 480 + 外部 120） | - | - | - | - | 外部120约0.643 | 外部120约0.686 |

- 相比旧 Stage2 全量，本模型在 FF++ 480 上 Acc 从 0.8917 提升到 0.9292，Frame AUC 从 0.8876 提升到 0.9659（新 F-CoT + 混合回放有效缓解了旧 Stage2 对 FF++ 的退化）。
- 与 Stage1 5 epoch 无 RAG 相比，Stage2 RAG F-CoT 仍有约 6 pt Acc / 8 pt Frame AUC 的下降，外部四集尤其 DFDC 仍偏弱（RAG 报告噪声与跨域检索质量限制）。
- 全部 5 集解析失败 0；评估使用完整 480 帧（240 real / 240 fake），FF++ 按 100 视频分组，外部按 manifest video_id 分组。

## 使用（LoRA）

```python
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

base = Qwen3_5ForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(
    base, "Surko2609/VRAG-DFD-Stage2-Mixed-FCoT-Qwen3.5-2B-20261229"
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B")
```

推理时 `apply_chat_template(..., enable_thinking=False)`，system prompt 用 `prompts.txt`，user 为 `<image>` + CLIP-LoRA top-5 `[Retrieval Report (RAG Context)]`。

## 文件

- `adapter_model.safetensors`、`adapter_config.json`、`additional_config.json`
- `args.json`、`trainer_state.json`、`training_args.bin`
- `results/`：5 集 rescored 预测 jsonl、指标 json、评估摘要
- `README.md`
