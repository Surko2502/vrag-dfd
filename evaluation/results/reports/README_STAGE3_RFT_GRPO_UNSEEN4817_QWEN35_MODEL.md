---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
tags:
  - deepfake-detection
  - qwen3.5
  - lora
  - stage3
  - rft
  - grpo
  - rag
  - fcot
---

# VRAG-DFD Stage3 RFT + GRPO（Qwen3.5-2B，unseen 4,817 prompts，2027-01-02）

Stage-3 GRPO 对照实验：从 Stage3 RFT checkpoint-4027 初始化，在未见数据构建的 4,817 条 F-CoT 图 prompt 上使用项目原始 VRAG-DFD 奖励函数做 GRPO。

## 结论

**与 Stage3 RFT / Full RFT 基本持平，没有明显提升，不替换当前最佳模型。** 当前最佳 RAG 模型仍为 Stage3 RFT（Macro Acc 0.8079 / Frame AUC 0.8507 / Video AUC 0.9274）。

## GRPO 训练

- 初始化：Stage3 RFT FoCT checkpoint-4027（adapter）
- 数据集：`/dev/shm/stage3_grpo/grpo_stage3_unseen_4817.jsonl`，4,817 条（带 RAG context 的 F-CoT prompt）
- 奖励：`final_meta_reward`（权重 1.0）+ `multi_format`（权重 0.25），使用 `grpo_original_rewards_plugin.py`
- 训练配置：Qwen3.5-2B，LoRA r128 / α256 / all-linear，`freeze_vit=true`，`freeze_aligner=false`，gradient checkpointing
- GRPO：N=4 generations，temperature 1.0，max_completion 1024，max_length 4608，max_pixels 1003520，beta 0.001，lr 1e-6，bs 1 × GA 4，1 epoch
- 步数：4,817/4,817；用时 13 小时 40 分 49 秒；最终 train_loss 0.002969；最终 checkpoint-4817
- 训练结束后自动评估：RAG vLLM max_tokens=2048 + teacher-forcing rescore；短问答 max_tokens=16 + rescore

## 评估结果

### RAG F-CoT（完整 480 帧 × 5 集）

| 测试集 | n | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC | 解析失败 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FF++ | 480 | 0.9521 | 0.9375 | 0.9667 | 0.9794 | 0.9906 | 0 |
| CDF-v1 | 480 | 0.8729 | 0.8667 | 0.8792 | 0.8978 | 0.9754 | 0 |
| CDF-v2 | 480 | 0.8021 | 0.6583 | 0.9458 | 0.8947 | 0.8976 | 0 |
| DFDC | 480 | 0.6917 | 0.8792 | 0.5042 | 0.6975 | 0.9167 | 0 |
| WDF | 480 | 0.7146 | 0.6000 | 0.8292 | 0.7649 | 0.8326 | 0 |
| **Macro(5)** | - | **0.8067** | - | - | **0.8469** | **0.9226** | - |
| **Macro(外部4)** | - | **0.7703** | - | - | **0.8137** | **0.9056** | - |

### 短问答（无 RAG，完整 480 帧 × 5 集）

| 测试集 | n | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---:|---:|---:|---:|---:|---:|
| FF++ | 480 | 0.9521 | 0.9583 | 0.9458 | 0.9920 | 0.9925 |
| CDF-v1 | 480 | 0.9021 | 0.8833 | 0.9208 | 0.9644 | 0.9779 |
| CDF-v2 | 480 | 0.8583 | 0.7667 | 0.9500 | 0.9506 | 0.9508 |
| DFDC | 480 | 0.7958 | 0.9083 | 0.6833 | 0.9082 | 0.9792 |
| WDF | 480 | 0.6937 | 0.5625 | 0.8250 | 0.7891 | 0.8391 |
| **Macro(5)** | - | **0.8404** | - | - | **0.9209** | **0.9479** |
| **Macro(外部4)** | - | **0.8125** | - | - | **0.9031** | **0.9367** |

### 与 Stage3 Full RFT 对比

| 模型 | RAG Macro Acc | RAG Frame AUC | RAG Video AUC | ShortQA Macro Acc | ShortQA Frame AUC | ShortQA Video AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage3 Full RFT | 0.8037 | 0.8475 | 0.9202 | 0.8437 | 0.9256 | 0.9478 |
| Stage3 RFT + GRPO (unseen 4,817) | 0.8067 | 0.8469 | 0.9226 | 0.8404 | 0.9209 | 0.9479 |
| 差值 | +0.30 pt | -0.06 pt | +0.24 pt | -0.33 pt | -0.47 pt | +0.01 pt |

### Conflict 子集（Stage3 RFT vs Stage3 RFT+GRPO）

| 指标 | Stage3 RFT | Stage3 RFT + GRPO |
|---|---:|---:|
| conflict n | 666 | 666 |
| conflict Acc | 0.6307 | 0.6261 |
| follow wrong RAG majority | 0.3693 | 0.3739 |
| non-conflict n | 1,734 | 1,734 |
| non-conflict Acc | 0.8760 | 0.8760 |
| parse errors | 0 | 0 |

分数据集 conflict Acc：FF++ 0.8406 → 0.8696；CDF-v1 0.7143 → 0.7071；CDF-v2 0.5345 → 0.5345；DFDC 0.7117 → 0.6810；WDF 0.4417 → 0.4500。

## 文件

- `adapter_model.safetensors` / `adapter_config.json` / `additional_config.json` / `args.json` / `trainer_state.json` / `training_args.bin`：LoRA adapter
- `results/s3grpounseen_*_rescored.jsonl`：RAG 逐样本评估结果（5 集）
- `results/s3grpounseensq_*_rescored.jsonl`：短问答逐样本评估结果（5 集）
- `results/stage3_rft_grpo_unseen_metrics.json`、`..._shortqa_metrics.json`：指标 JSON
- `results/stage3_rft_grpo_unseen_vs_rft_conflict_subset_stats.json/.txt`：冲突子集统计
- `results/stage3_rft_grpo_unseen_eval_summary.txt`、`..._shortqa_eval_summary.txt`、`stage3_rft_grpo_unseen_eval_chain.log`
- `results/stage3_rft_grpo_unseen4817_train.sh`、`watch_eval_stage3_rft_grpo_unseen.sh`：训练/评估脚本
- 私有 HF 仓库：`Surko2609/VRAG-DFD-Stage3-RFT-GRPO-Unseen4817-Qwen3.5-2B-20270102`
