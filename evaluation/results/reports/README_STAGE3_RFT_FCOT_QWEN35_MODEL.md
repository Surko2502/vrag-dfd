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
  - fcot
---

# VRAG-DFD Stage3 RFT（Qwen3.5-2B，Stage2 ext5 自采样，2026-12-29）

Stage-3 RFT（Rejection Sampling Fine-Tuning）LoRA adapter：从 Stage2 ext5 初始化，对 1,500 个 RAG F-CoT prompt 做 N=4 自采样，筛选三段闭合且 `<verdict>` 判对、无循环的回答，混入 F-CoT 锚定数据与短问答回放做 1 epoch SFT。

## RFT 流程

- Prompt 池：**1,500 条**（FF++ 1,000 + 外部四集 500；750 REAL / 750 FAKE；冲突样本 312 条，其中外部 245、FF++ 67）
- 采样：Stage2 ext5 merged，vLLM temperature=0.8，top_p=0.95，max_tokens=1280，N=4，chunk=32，耗时约 38 分钟；共 6,000 条候选
- 过滤：要求三段标签完整闭合 + 唯一 `<verdict>` 与真标签一致 + 长度/循环/退化检查；每条 prompt 取最短有效回答
  - 1,477/1,500 prompts 至少有 1 条有效回答（98.5%）
  - 有效候选 5,757 条；每条有效条数：4→1,371、3→70、2→27、1→9、0→23
  - 冲突样本有效 297 条，在 SFT 中重复 ×2
  - 过滤后 RFT CoT 1,477 条 → 冲突加权后 **1,774 条**
- 混合 SFT（8,054 条，REAL 4,021 / FAKE 4,033）：
  - RFT CoT：1,774
  - 外部四集 F-CoT 锚定：2,000
  - FF++ F-CoT 锚定：1,000
  - 外部四集短问答回放：2,000
  - FF++ 短问答回放：1,280

## 训练配置

- 基座：`Qwen/Qwen3.5-2B`；初始化：Stage2 ext5 checkpoint-5000（`Surko2609/VRAG-DFD-Stage2-Ext5-FCoT-Qwen3.5-2B-20261229`）
- LoRA r=128 / α=256 / all-linear，`freeze_vit=true`，`freeze_aligner=false`，gradient checkpointing
- 1 epoch（4,027 步），lr 1e-5，bs 1 × GA 2，max_length 4608，max_pixels 1003520，`enable_thinking=false`
- 用时 **1 小时 38 分 47 秒**（1.47 s/it），最终 checkpoint-4027，adapter 713MB

## 评估（RAG + F-CoT，CLIP-LoRA top-5，完整 480 帧 × 5 集）

vLLM 生成（max_tokens=2048，chunk=32）+ teacher-forcing 在 `<verdict>` 位置重算 P(Fake)；解析失败 0。

| 测试集 | n | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC | 解析失败 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FF++ | 480 | 0.9479 | 0.9375 | 0.9583 | 0.9720 | 0.9888 | 0 |
| CDF-v1 | 480 | 0.8729 | 0.8583 | 0.8875 | 0.9055 | 0.9741 | 0 |
| CDF-v2 | 480 | 0.8042 | 0.6583 | 0.9500 | 0.9026 | 0.9010 | 0 |
| DFDC | 480 | 0.7042 | 0.8958 | 0.5125 | 0.7091 | 0.9427 | 0 |
| WDF | 480 | 0.7104 | 0.6042 | 0.8167 | 0.7641 | 0.8304 | 0 |
| **Macro(5)** | - | **0.8079** | - | - | **0.8507** | **0.9274** | - |
| **Macro(外部4)** | - | **0.7729** | - | - | **0.8203** | **0.9121** | - |

### 对比 Stage2 ext5

| 模型 | Macro Acc | Macro Frame AUC | Macro Video AUC | 外部4 Acc | 外部4 Frame AUC | 外部4 Video AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage2 ext5 | 0.8038 | 0.8382 | 0.9054 | 0.7682 | 0.8036 | 0.8862 |
| **Stage3 RFT（本模型）** | **0.8079** | **0.8507** | **0.9274** | **0.7729** | **0.8203** | **0.9121** |

- 相比 Stage2 ext5：Macro Acc +0.41 pt、Frame AUC +1.25 pt、Video AUC **+2.20 pt**；外部 4 集 Acc +0.47 pt、Frame AUC +1.67 pt、Video AUC **+2.59 pt**
- 分集变化：DFDC 提升最大（Acc 0.6667→0.7042，Frame AUC 0.6771→0.7091，Video AUC 0.8819→0.9427）；CDF-v2 Frame AUC +1.63 pt；WDF Frame AUC +2.42 pt；FF++ Frame AUC 微降 0.44 pt、Video AUC +0.63 pt；CDF-v1 Acc -1.67 pt、Frame AUC -0.57 pt
- 与 Stage1 5ep（无 RAG）相比仍有差距（Stage1 Macro Acc 0.8313 / Frame 0.9061 / Video 0.9364），但 Stage3 RFT 的 Macro Video AUC 已接近 Stage1 5ep

## 补充评估（2026-12-29）：短问答回放与冲突子集

### 短问答（无 RAG，完整 480 帧 × 5 集，vLLM 生成 + teacher-forcing 重算 P(Fake)）

| 测试集 | n | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC | 解析失败 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FF++ | 480 | 0.9521 | 0.9583 | 0.9458 | 0.9920 | 0.9925 | 0 |
| CDF-v1 | 480 | 0.9021 | 0.8833 | 0.9208 | 0.9647 | 0.9779 | 0 |
| CDF-v2 | 480 | 0.8562 | 0.7625 | 0.9500 | 0.9509 | 0.9510 | 0 |
| DFDC | 480 | 0.7958 | 0.9083 | 0.6833 | 0.9087 | 0.9792 | 0 |
| WDF | 480 | 0.6937 | 0.5625 | 0.8250 | 0.7900 | 0.8348 | 0 |
| **Macro(5)** | - | **0.8400** | - | - | **0.9213** | **0.9471** | - |
| **Macro(外部4)** | - | **0.8119** | - | - | **0.9036** | **0.9357** | - |

- 对比 Stage1 5ep 短问答（Macro Acc 0.8313 / Frame 0.9061 / Video 0.9364；外部 4 集 0.8052 / 0.8856 / 0.9235）：Stage3 RFT 短问答全面略高（Macro Acc +0.87 pt、Frame AUC +1.52 pt、Video AUC +1.07 pt），说明短问答回放没有发生视觉能力坍缩，且视觉能力得到恢复/提升。
- 与 Stage1 5ep 分集对比：FF++/CDF-v1/DFDC 均提升；CDF-v2 Acc 略降 0.35 pt 但 Frame/Video AUC 更高；WDF 略低（Acc -2.09 pt，Frame -0.64 pt，Video 持平）。

### 冲突子集统计（完整 480 帧 × 5 集，按 top-5 参考注记多数票与真标签不一致定义冲突）

全量 2,400 帧中可判冲突 666 条、非冲突 1,734 条（方法同 P2 冲突审计：从 RAG 报告注记文本推断参考标签，≥3 多数票；解析失败 0）：

| 模型 | 冲突样本 n | 冲突 Acc | 冲突盲从错误多数票率 | 非冲突 Acc |
|---|---:|---:|---:|---:|
| Stage2 ext5 | 666 | 0.6276 | 0.3724 | 0.8714 |
| Stage3 RFT | 666 | **0.6307** | **0.3693** | **0.8760** |

- 总体：冲突 Acc 仅 +0.31 pt，盲从率仅 -0.31 pt；而非冲突 Acc +0.46 pt；说明本次 RFT 主要提升非冲突样本与整体排序/置信度，**未显著改善检索冲突样本的批判性拒绝**。
- 分集冲突 Acc（Stage2 ext5 → Stage3 RFT）：FF++ 0.8551→0.8406（-1.45 pt）、CDF-v1 0.7357→0.7143（-2.14 pt）、CDF-v2 0.5172→0.5345（+1.73 pt）、DFDC 0.6748→0.7117（+3.69 pt）、WDF 0.4667→0.4417（-2.50 pt）
- 产物：`evaluation/results/metrics/qwen35_stage3_rft_shortqa_metrics.json`、`qwen35_stage3_rft_conflict_subset_stats.json`（报告见同名 txt）

## 使用（LoRA）

```python
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

base = Qwen3_5ForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(
    base, "Surko2609/VRAG-DFD-Stage3-RFT-FCoT-Qwen3.5-2B-20261229"
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B")
```

推理使用 `prompts.txt`，`enable_thinking=False`。

## 文件

- `adapter_model.safetensors`、`adapter_config.json`、`additional_config.json`、`args.json`、`trainer_state.json`、`training_args.bin`
- `results/`：5 集 rescored 预测 jsonl、指标 json、评估摘要、RFT 构建统计
- `README.md`
