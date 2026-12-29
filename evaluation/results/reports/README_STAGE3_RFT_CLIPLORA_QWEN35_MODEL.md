---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
tags:
  - deepfake-detection
  - qwen3.5
  - lora
  - stage3
  - rft
  - rag
  - clip-lora
---

# VRAG-DFD Stage3 RFT（Qwen3.5-2B + CLIP-LoRA 报告，2026-12-28）

Stage-3 拒绝采样微调（Rejection Sampling Fine-Tuning, RFT）的 LoRA adapter：从 Stage2 全量 adapter 继续，基于 Stage2 模型对 RAG prompt 的 N=4 自采样候选，筛选“三段式格式完整 + `<verdict>` 判对 + 无循环”的回答构造 RFT SFT 数据，并混合同批图片的 Stage1 视觉短问答。

## RFT 流程

- Prompt 集：2,560 条平衡 FF++ c23 图片（1,280 real + 1,280 fake，四种伪造各 320，已剔除 20 个测试源），用 CLIP-LoRA KB（`ffpp_sowaiba_clip_lora`）生成 top-5 RAG 报告；检索冲突 67 条、模糊 292 条
- 采样：Stage2 全量模型（vLLM 0.31，temperature=0.8，top_p=0.95，max_tokens=1024，N=4/条，seed=42），共 10,240 条候选；耗时 5,250s（~87min，~1,400 tok/s）
- 过滤：要求包含 `<Preliminary Visual Analysis>` / `<RAG Reference Information Analysis>` / `<Fusion, Reasoning, and Decision>` + 单个 `<verdict>` 且与真标签一致、无循环/退化；每条 prompt 取最短有效回答
  - 2,541/2,560 prompt 至少有 1 条有效回答（99.3%）；valid_count 分布：4 条 2,053、3 条 299、2 条 144、1 条 45
  - 冲突样本 65 条（有有效回答）在 SFT 中重复 ×2
- SFT 混合：RFT CoT 2,606 条（含冲突 ×2）+ Stage1 视觉短问答 2,560 条（用同批图片与 Stage1 训练 prompt 模板）= **5,166 条**（real 2,551 / fake 2,615）

## 训练配置

- 基座：`Qwen/Qwen3.5-2B`；初始化：Stage2 全量 adapter（`Surko2609/VRAG-DFD-Stage2-CLIP-LoRA-Qwen3.5-2B-full-20261227`）
- LoRA r=128 / α=256 / all-linear，`--freeze_vit true`，`--freeze_aligner false`
- 1 epoch（2,583 步），lr 1e-5，bs 1 × GA 2，max_length 4096，max_pixels 1003520，`enable_thinking=false`
- 训练数据每条带 system 消息（RFT 用 `prompts.txt`，Stage1 视觉用 `prompts_stage1.txt`）
- 用时 2h 27m 14s，train_loss 0.1596，token_acc 0.9309，显存峰值 22.4GB；adapter 713MB

## 评估（RAG + CLIP-LoRA top-5；vLLM 生成 + teacher-forcing 在 `<verdict>` 重算 P(Fake)）

| 测试集 | 模型 | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC | 解析失败 |
|---|---|---:|---:|---:|---:|---:|---:|
| FF++ 480 | Stage2 full | 0.8917 | 0.9917 | 0.7917 | 0.8876 | 0.9962 | 5 |
| | **Stage3 RFT** | 0.8646 | 0.9917 | 0.7375 | **0.9638** | **0.9962** | **0** |
| CDF-v1 120 | Stage2 full | 0.6583 | 0.9167 | 0.4000 | 0.6583 | 0.6991 | 1 |
| | **Stage3 RFT** | 0.6583 | 0.9167 | 0.4000 | **0.6717** | **0.7289** | **0** |
| CDF-v2 120 | Stage2 full | 0.6000 | 0.7500 | 0.4500 | 0.5917 | 0.5917 | 1 |
| | **Stage3 RFT** | **0.6250** | 0.7500 | **0.5000** | **0.6339** | **0.6339** | **0** |
| DFDC 120 | Stage2 full | 0.6333 | 0.6667 | 0.6000 | 0.6231 | 0.6823 | 4 |
| | **Stage3 RFT** | **0.6417** | 0.6333 | **0.6500** | **0.6825** | **0.7222** | **0** |
| WDF 120 | Stage2 full | 0.7083 | 0.8167 | 0.6000 | 0.6975 | 0.7696 | 2 |
| | **Stage3 RFT** | **0.7250** | **0.8333** | **0.6167** | **0.7364** | 0.7457 | **0** |

- RFT 全面提升 Frame AUC（FF++ +7.6 pt、CDF-v1 +1.3、CDF-v2 +4.2、DFDC +5.9、WDF +3.9）并消除全部格式解析失败（13/960 → 0/960）；FF++ 硬阈值 Acc 略降（REAL recall .792→.738），WDF Video AUC 略降。
- 冲突样本分析（检索 top-5 多数票错误）：FF++ 冲突 69 条，Stage2 Acc .348 / 盲从 .652 → RFT Acc .246 / 盲从 .754（变差）；CDF-v1 32 条两者相同（.094/.906）；CDF-v2 43 条两者相同（.372/.628）；DFDC 41 条 .268→.220；WDF 39 条 .410→.436。说明本次 RFT 主要改善了排序置信度和格式，**未稳定改善冲突样本的批判性拒绝**。

## 使用（LoRA）

```python
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel
base = Qwen3_5ForConditionalGeneration.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "Surko2609/VRAG-DFD-Stage3-CLIP-LoRA-Qwen3.5-2B-RFT-20261228")
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B")
```

推理 `apply_chat_template(..., enable_thinking=False)`，system prompt 用 `prompts.txt`，user prompt 为 `<image>` + CLIP-LoRA top-5 `[Retrieval Report (RAG Context)]`。

## 文件

- `adapter_model.safetensors`、`adapter_config.json`、`additional_config.json`
- `args.json`、`trainer_state.json`、`training_args.bin`
- `results/`：vLLM 评估摘要、指标 json、RFT 与 Stage2 的重算预测 jsonl、冲突样本分析
- `README.md`
