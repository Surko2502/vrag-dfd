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

# VRAG-DFD Stage3 Full RFT（Qwen3.5-2B，全量 8,679 prompts，2026-12-30）

Stage-3 全量 RFT：从 Stage3 RFT checkpoint-4027 初始化，对全部 8,679 条有效 F-CoT 唯一图 prompt 做 N=4 自采样，过滤正确 CoT，冲突样本 ×2、类别 1:1 过采样后混入短问答回放，做 1 epoch SFT。

## 结论

**未超过 Stage3 RFT（1,500-prompt 版）的 RAG 指标，不替换当前最佳模型；短问答略高。** Stage3 RFT（Macro Acc 0.8079 / Frame AUC 0.8507 / Video AUC 0.9274）仍为当前最佳 RAG 模型，也是演示系统所指向的模型。

## RFT 流程

- Prompt 池：**8,679 条**（FF++ unique 6,679 + 外部四集 2,000）
  - 标签：REAL 2,271 / FAKE 6,408
  - 冲突标记来自 P2 全量冲突审计 `conflict_registry.jsonl`：**1,082 条冲突**（REAL 303 / FAKE 779）
- 采样：Stage3 RFT checkpoint-4027 合并模型（`/root/autodl-tmp/models/stage3_rft_fcot_merged`），vLLM N=4，temperature=0.8，top_p=0.95，max_tokens=1280，chunk=32；耗时约 **3 小时 20 分钟**（00:01–03:21），候选 34,716 条
- 过滤：三段闭合 + 唯一 `<verdict>` 判对 + 无循环/退化，每条取最短有效
  - 8,613 / 8,679 prompts 至少 1 条有效（99.24%）；有效候选 33,759 条
  - 有效条数分布：4→8,129、3→331、2→97、1→56、0→66
  - 有效样本中冲突 1,037 条，冲突样本 SFT 中重复 ×2 → 9,650 条
  - 1:1 平衡：FAKE 7,083、REAL 2,567 唯一（加冲突重复后），REAL 过采样到 7,083 → RFT 行 **14,166**
- 短问答回放：外部 2,000 + FF++ 1,280 = 3,280
- 混合 SFT：**17,446 条**（REAL 8,723 / FAKE 8,723）

## 训练配置

- 初始化：Stage3 RFT FoCT checkpoint-4027
- Qwen3.5-2B，LoRA r128 / α256 / all-linear，`freeze_vit=true`，`freeze_aligner=false`，gradient checkpointing
- 1 epoch，**8,723 步**，lr 1e-5，bs 1 × GA 2，max_length 4608，max_pixels 1003520，`enable_thinking=false`
- 用时 **3 小时 32 分 23 秒**（1.46 s/it），最终 checkpoint-8723

## 评估

### RAG F-CoT（完整 480 帧 × 5 集，vLLM max_tokens=2048 + teacher-forcing rescore）

| 测试集 | n | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC | 解析失败 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FF++ | 480 | 0.9458 | 0.9542 | 0.9375 | 0.9665 | 0.9938 | 0 |
| CDF-v1 | 480 | 0.8750 | 0.8917 | 0.8583 | 0.8978 | 0.9571 | 0 |
| CDF-v2 | 480 | 0.7937 | 0.6458 | 0.9417 | 0.9036 | 0.9032 | 0 |
| DFDC | 480 | 0.7042 | 0.8542 | 0.5542 | 0.7140 | 0.9097 | 0 |
| WDF | 480 | 0.7000 | 0.6000 | 0.8000 | 0.7555 | 0.8370 | 0 |
| **Macro(5)** | - | **0.8037** | - | - | **0.8475** | **0.9202** | - |
| **Macro(外部4)** | - | **0.7682** | - | - | **0.8177** | **0.9018** | - |

对比 Stage3 RFT：

| 模型 | Macro Acc | Macro Frame AUC | Macro Video AUC | 外部4 Acc | 外部4 Frame AUC | 外部4 Video AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage3 RFT（1,500 prompts） | 0.8079 | 0.8507 | 0.9274 | 0.7729 | 0.8203 | 0.9121 |
| Stage3 Full RFT（8,679 prompts） | 0.8037 | 0.8475 | 0.9202 | 0.7682 | 0.8177 | 0.9018 |
| 差值 | -0.42 pt | -0.32 pt | -0.72 pt | -0.47 pt | -0.26 pt | -1.03 pt |

- 分集变化（Stage3 RFT → Full RFT）：FF++ Acc 0.9479→0.9458，Frame AUC 0.9720→0.9665，Video AUC 0.9888→0.9938；CDF-v1 Acc -0.79 pt；CDF-v2 Acc -1.05 pt、Frame AUC +0.10 pt；DFDC 持平；WDF Acc -0.40 pt、Frame AUC -0.86 pt、Video AUC +0.66 pt。
- 解析失败 0。

### 短问答（无 RAG，完整 480 帧 × 5 集）

| 测试集 | n | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---:|---:|---:|---:|---:|---:|
| FF++ | 480 | 0.9479 | 0.9583 | 0.9375 | 0.9896 | 0.9956 |
| CDF-v1 | 480 | 0.9208 | 0.9042 | 0.9375 | 0.9722 | 0.9847 |
| CDF-v2 | 480 | 0.8708 | 0.7875 | 0.9542 | 0.9574 | 0.9577 |
| DFDC | 480 | 0.7937 | 0.9125 | 0.6750 | 0.9069 | 0.9705 |
| WDF | 480 | 0.6854 | 0.5833 | 0.7875 | 0.8018 | 0.8304 |
| **Macro(5)** | - | **0.8437** | - | - | **0.9256** | **0.9478** |
| **Macro(外部4)** | - | **0.8177** | - | - | **0.9096** | **0.9358** |

- 对比 Stage3 RFT 短问答（0.8400 / 0.9213 / 0.9471）：Full RFT 略高（Macro Acc +0.37 pt、Frame AUC +0.43 pt、Video AUC +0.07 pt），无视觉能力坍缩。

### 冲突子集统计（full480×5，可判冲突 666 / 非冲突 1,734）

| 模型 | 冲突 Acc | 冲突盲从错误多数票率 | 非冲突 Acc |
|---|---:|---:|---:|
| Stage3 RFT | 0.6307 | 0.3693 | 0.8760 |
| Stage3 Full RFT | 0.6231 | 0.3769 | 0.8731 |

- 冲突子集略降（-0.76 pt Acc，盲从率 +0.76 pt）；FF++ 冲突 Acc 0.8406→0.7681 下降明显；CDF-v1 +1.43 pt，其余基本持平/略降。
- 说明：在更多 prompt 上做 RFT + 高比例 REAL 过采样并没有提升冲突拒绝，反而略退化；Stage3 RFT 1,500-prompt 版仍是当前最佳 RAG/冲突折中。

## 失败/经验总结

- 全量 RFT 在 8,679 prompts 上有效率高（99.24%）、训练稳定、短问答略升，但 RAG 未超过较小 prompt 池版本；
- 可能原因：更全的 prompt 覆盖 + 冲突 ×2 + REAL 大幅过采样（2.8×）稀释了决策边界；全量数据更多样但冲突样本绝对量只从 312 增至 1,082，且 1:1 平衡把 REAL 重复约 2.8 次；
- 当前建议：保留 Stage3 RFT 作为最终 RAG 模型（演示系统也指向它）；全量 RFT 作为消融/对照归档。

## 产物

- 报告：本文件
- 指标：`evaluation/results/metrics/qwen35_stage3_full_rft_*.json/txt`、`qwen35_stage3_full_vs_rft_conflict_stats.txt`
- 私有 HF 模型：`Surko2609/VRAG-DFD-Stage3-Full-RFT-FCoT-Qwen3.5-2B-20261230`
- 云端 adapter：`/dev/shm/stage3_full_out/stage3_full_rft_qwen35/v0-20261230-032155/checkpoint-8723`
