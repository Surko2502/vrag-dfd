# Stage3 DPO 对照实验（Qwen3.5-2B / Stage2 ext5 初始化，2026-12-29）

## 结论

**DPO 对照组失败，不采用。** 短问答基本保持，但 RAG F-CoT 生成出现严重退化：大量样本循环重复 `Fusion, Reasoning, and Decision>` 标签直到 max_tokens，无法输出 `<verdict>`（2,400 条中 1,639 条解析失败），RAG 指标崩溃。Stage3 RFT（Macro Acc 0.8079 / Frame AUC 0.8507 / Video AUC 0.9274）仍为当前最佳 RAG 模型。

## 偏好数据构造（1,774 对）

- 来源：Stage2 ext5 对 1,500 prompts × N=4 的 6,000 条候选；有效候选 5,757 条
- 自然偏好对仅 106 个 prompt（157 对 wrong-verdict + 9 对坏格式），规模太小
- 对其余“4 条全正确”的 prompt，构造 synthetic verdict-flip 负例：把 chosen 的 `<verdict>` 翻转（Fake ↔ Real），共 1,608 对
- 冲突样本对重复 ×2：总计 1,774 对；FAKE 893 / REAL 881；冲突对 594
- 格式：`messages=[system, user, assistant(chosen)]` + `rejected_response`

## 训练配置

- 起点：Stage2 ext5 checkpoint-5000；`--adapters` 与 `--ref_adapters` 均指向同一 adapter
- `swift rlhf --rlhf_type dpo`，beta 0.1，sigmoid loss，无额外 SFT/RPO 项
- LoRA r128/α256，`freeze_vit=true`，gradient checkpointing，max_length 4096
- lr 1e-5，bs1×GA2，1 epoch（887 步）
- 用时 **52 分 41 秒**（3.56 s/it），显存峰值 22.15GB，train_loss 0.1232
- 最终 adapter：`/dev/shm/stage3_dpo_out/stage3_dpo_qwen35_ext_fcot/v0-20261229-210608/checkpoint-887`（未上传为可用模型）

## 评估结果

### RAG F-CoT（完整 480 帧 × 5 集，vLLM max_tokens=2048 + rescore）

| 测试集 | Acc | Frame AUC | Video AUC | 解析失败 |
|---|---:|---:|---:|---:|
| FF++ | 0.5104 | 0.2005 | 0.0956 | 319 |
| CDF-v1 | 0.5146 | 0.2287 | 0.2211 | 307 |
| CDF-v2 | 0.5042 | 0.1386 | 0.1190 | 273 |
| DFDC | 0.5021 | 0.3678 | 0.2344 | 412 |
| WDF | 0.5000 | 0.3085 | 0.3967 | 328 |
| **Macro(5)** | **0.5063** | **0.2488** | **0.2134** | **1,639/2,400** |

- 失败模式：模型在第三段输出中反复生成 `Fusion, Reasoning, and Decision>` 标签直到 token 上限，缺少闭合 `<verdict>`；剩余可解析样本几乎全判 REAL（FAKE recall 0.004–0.029）
- 冲突子集统计（Stage3 RFT → DPO）：冲突 Acc 0.6307 → 0.1442，非冲突 Acc 0.8760 → 0.3529（受解析崩溃影响，不具解释力）

### 短问答（无 RAG，完整 480 帧 × 5 集）

| 测试集 | Acc | Frame AUC | Video AUC |
|---|---:|---:|---:|
| FF++ | 0.9479 | 0.9904 | 0.9881 |
| CDF-v1 | 0.9000 | 0.9655 | 0.9758 |
| CDF-v2 | 0.8854 | 0.9652 | 0.9642 |
| DFDC | 0.7500 | 0.8677 | 0.9184 |
| WDF | 0.7000 | 0.7841 | 0.8152 |
| **Macro(5)** | **0.8367** | **0.9146** | **0.9323** |
| **Macro(外部4)** | **0.8089** | **0.8956** | **0.9184** |

- 对比 Stage3 RFT 短问答（0.8400 / 0.9213 / 0.9471）：DPO 仅略低（Acc -0.33 pt，Video AUC -1.48 pt），视觉短问答能力基本保留，问题集中在长文本 RAG 生成退化。

## 失败原因分析（推测，未逐一验证）

1. 偏好对中 1,608/1,774 是 synthetic verdict-flip 负例：chosen/rejected 99% token 相同，仅 `<verdict>` 不同，DPO 只学到局部的 verdict token 偏好，容易破坏长序列生成稳定性；
2. 没有任何 SFT/RPO anchor（`rpo_alpha` 未开），policy 从 Stage2 ext5 偏移过大；
3. lr 1e-5、beta 0.1 在 1,774 对上去拟合，train_loss 降到 0.123，输出 EOS/闭合标签行为被破坏；
4. 自然偏好对只有 106 个 prompt，负例多样性不足。

## 后续若要重试 DPO 的建议

- 只使用自然偏好对（或重新从 Stage2 ext5 采样更多/更高温的候选，专门覆盖冲突样本）；
- 开启 SFT/RPO 锚定（`--rpo_alpha 0.5–1.0`）并降低学习率（2e-6–5e-6）、提高 beta（0.2–0.3）；
- 在偏好数据中混合短 F-CoT / 短问答锚定，避免长输出格式漂移；
- 小步数（200–300 步）保存多 checkpoint 并单独做解析错误率监控。

## 产物

- 指标：`evaluation/results/metrics/qwen35_stage3_dpo_rag_metrics.json`、`qwen35_stage3_dpo_shortqa_metrics.json`、`qwen35_stage3_dpo_vs_rft_conflict_stats.txt`、`qwen35_stage3_dpo_build_stats.json`
- 预测（云端）：`/root/autodl-tmp/r5_work/eval_out/s3dpo_*`、`s3dposq_*`
- 报告：本文件
