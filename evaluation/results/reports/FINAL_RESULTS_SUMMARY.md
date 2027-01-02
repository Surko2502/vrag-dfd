# VRAG-LLM-DFD 最终实验结果汇总（2027-01-02）

> 本文件汇总当前 GitHub 仓库中的主结果、对照、消融、投毒、忠实度与演示系统状态；细节报告见 `evaluation/results/reports/` 下对应 README。

## 0. 结论摘要（Executive Summary）

1. **主检测模型**：`Stage3 RFT FoCT (checkpoint-4027)` 为综合最佳 RAG 模型，Macro Acc / Frame AUC / Video AUC = **0.8079 / 0.8507 / 0.9274**；外部四集 **0.7729 / 0.8203 / 0.9121**。Full RFT（0.8037/0.8475/0.9202）、GRPO（0.8067/0.8469/0.9226）及 DPO（格式崩溃）均未超过 Stage3 RFT。
2. **外部基线对照**：同一项目裁剪图、同一五集协议下，KFD (LVLM-DFD) Macro AUC 0.8085/0.8466、X2-DFD 0.8232/0.8609、M2F2-Det 0.7263/0.7506，均低于 Stage3 RFT 的 0.8507/0.9274；但基线未做 DeepfakeBench 严格对齐预处理，M2F2 官方 EfficientNet-B4 detector-only 权重未验证，只能作相对对照。
3. **重排/自适应**：固定 top-5 基线 Macro Acc/Frame/Video = 0.8079/0.8507/0.9274；rr-v1+自适应将 Acc 提至 0.8150（+0.71 pt）但 Video AUC 降至 0.9181；只 rerank 固定 top-5 的 Frame AUC 最高 0.8610。生产建议按域配置（FF++ 可用 rerank+adaptive，外部保守固定 top-5）。
4. **投毒**：Clean Acc 0.8562；语料标签翻转 5% 影响很小（ΔAcc -0.42 pt）；**证据投毒最危险**（top-k 60% 翻转 Acc→0.50、ASR≈1.0）；threshold/consistency 防御有限；查询扰动使 Acc 降 4.4–12.5 pt。
5. **忠实度（修正输入后 LLM-as-a-Judge，GPT-6）**：160 条分层样本、A/B 两轮 0 错误；A/B 平均二次加权 κ=0.5566。均值：visual 3.419/3.400、rag_citation 4.631/4.581、conflict 3.994/4.056、verdict 3.231/3.875、hallucination 2.700/3.219。当前短板为 **hallucination** 与 **verdict_consistency**；快速引用约束 prompt mitigation 经 judge 复评未显示稳定提升（Judge A 小幅+0.03~+0.04，Judge B 多数下降），后续需引用校验后处理或定向监督训练。
6. **演示系统**：已切换并跑通 Stage3 RFT+GRPO 合并模型 + CLIP-LoRA 固定 top-5（修复 `max_tokens=512→2048` 截断导致的 `UNPARSED`）；主检测表仍以 Stage3 RFT 为最佳。
7. **交付物**：代码/报告/指标/逐样本基线分数/投毒结果/LLM judge 修正结果均已入 GitHub；模型权重与大数据资产在私有 HF 仓库（见 `PROGRESS.md` 第 3 节）。

---

## 1. 数据与评估协议

- 五个测试集各 480 帧：FF++、Celeb-DF v1、Celeb-DF v2、DFDC、WDF；每集 240 REAL / 240 FAKE。
- 统一指标：Acc / FAKE recall / REAL recall / Frame AUC / Video AUC；RAG 任务使用 `<verdict>` 解析 + teacher-forcing P(Fake) rescore。
- 五集 Macro 为五个数据集等权平均；外部四集 Macro 不含 FF++。
- 主 RAG 模型：Qwen3.5-2B（`Qwen/Qwen3.5-2B`），CLIP-LoRA top-5 检索报告。

## 2. 主模型检测结果

### 2.1 RAG F-CoT（完整 480×5）

| 阶段/模型 | Macro Acc | Frame AUC | Video AUC | 外部4 Acc / Frame / Video |
|---|---:|---:|---:|---:|
| Stage2 mixed | 0.7708 | 0.8237 | 0.8947 | 0.7312 / 0.7882 / 0.8720 |
| Stage2 ext5 | 0.8038 | 0.8382 | 0.9054 | 0.7682 / 0.8036 / 0.8862 |
| **Stage3 RFT (1,500 prompts，最佳综合)** | **0.8079** | **0.8507** | **0.9274** | **0.7729 / 0.8203 / 0.9121** |
| Stage3 Full RFT (8,679 prompts) | 0.8037 | 0.8475 | 0.9202 | 0.7682 / 0.8177 / 0.9018 |
| Stage3 RFT + GRPO (unseen 4,817) | 0.8067 | 0.8469 | 0.9226 | 0.7703 / 0.8137 / 0.9056 |
| Stage3 DPO 对照（失败，不采用） | 0.5063 | 0.2488 | 0.2134 | 0.5052 / 0.2609 / 0.2428 |

Stage3 RFT 分集（Acc / Frame AUC / Video AUC）：FF++ 0.9479/0.9720/0.9888；CDF-v1 0.8729/0.9055/0.9741；CDF-v2 0.8042/0.9026/0.9010；DFDC 0.7042/0.7091/0.9427；WDF 0.7104/0.7641/0.8304。

Stage3 RFT+GRPO (unseen 4,817) 分集：FF++ 0.9521/0.9794/0.9906；CDF-v1 0.8729/0.8978/0.9754；CDF-v2 0.8021/0.8947/0.8976；DFDC 0.6917/0.6975/0.9167；WDF 0.7146/0.7649/0.8326。

### 2.2 短问答（无 RAG，完整 480×5）

| 模型 | Macro Acc | Frame AUC | Video AUC |
|---|---:|---:|---:|
| Stage1 外部 5ep | 0.8313 | 0.9061 | 0.9364 |
| Stage3 RFT | 0.8400 | 0.9213 | 0.9471 |
| Stage3 Full RFT | 0.8437 | 0.9256 | 0.9478 |
| Stage3 RFT + GRPO | 0.8404 | 0.9209 | 0.9479 |

### 2.3 冲突子集（full480×5，冲突 n=666 / 非冲突 n=1,734）

| 模型 | 冲突 Acc | 盲从错误多数票率 | 非冲突 Acc |
|---|---:|---:|---:|
| Stage3 RFT | **0.6307** | **0.3693** | 0.8760 |
| Stage3 Full RFT | 0.6231 | 0.3769 | - |
| Stage3 RFT + GRPO | 0.6261 | 0.3739 | 0.8760 |

## 3. 检索重排序与自适应 top-k（Stage3 RFT 下游）

| 配置 | Macro Acc | Macro Frame AUC | Macro Video AUC | 外部4 Acc / Frame / Video |
|---|---:|---:|---:|---:|
| 基线固定 top-5（相似度） | 0.8079 | 0.8507 | **0.9274** | 0.7729 / 0.8203 / 0.9121 |
| 只 rerank 固定 top-5（rr-v1） | 0.8092 | **0.8610** | 0.9200 | 0.7719 / 0.8312 / 0.9024 |
| rr-v1 + 自适应 top-k（FF++ rr+adaptive，外部 adaptive） | **0.8150** | 0.8465 | 0.9181 | **0.7791** / 0.8128 / 0.8998 |

- 自适应 top-k 平均参考数约 3.46（较 5.0 减少约 31%）。
- 注意：DFDC Video AUC 在集成版下下降 6.42 pt；FF++ 同域下 rr-v1+adaptive 三项提升。
- 报告：`README_RERANK_ADAPTIVE_DOWNSTREAM_EVAL.md`。

## 4. 外部可解释检测器基线对照（仅检测分数，不评解释）

统一使用项目现有五集 224 人脸裁剪图；未严格复现 DeepfakeBench 人脸对齐/关键点裁剪；M2F2 官方 detector-only EfficientNet-B4 权重未验证。

| 方法 | Macro Acc | Macro Frame AUC | Macro Video AUC | 外部4 Frame / Video AUC |
|---|---:|---:|---:|---:|
| M2F2-Det（HF full ckpt densenet121 分支） | 0.6529 | 0.7263 | 0.7506 | 0.6698 / 0.6933 |
| KFD / LVLM-DFD（classifier 分支） | 0.7242 | 0.8085 | 0.8466 | 0.7814 / 0.8197 |
| χ²-DFD / X2-DFD（LoRA + blending/diffusion 双专家） | 0.6221 | 0.8232 | 0.8609 | 0.7916 / 0.8308 |

分集 Frame/Video AUC：

| 数据集 | M2F2 | KFD | X2-DFD |
|---|---:|---:|---:|
| FF++ | 0.9523 / 0.9800 | 0.9168 / 0.9544 | 0.9497 / 0.9812 |
| CDF-v1 | 0.6721 / 0.6969 | 0.8851 / 0.9204 | 0.8357 / 0.8642 |
| CDF-v2 | 0.6635 / 0.6666 | 0.8030 / 0.8127 | 0.7953 / 0.8072 |
| DFDC | 0.7111 / 0.7726 | 0.7101 / 0.7500 | 0.7551 / 0.8715 |
| WDF | 0.6324 / 0.6370 | 0.7275 / 0.7957 | 0.7803 / 0.7804 |

- X2-DFD 强烈偏向 FAKE（DFDC 480/480 判 FAKE），0.5 阈值 Acc 偏低但 AUC 较高；AUC 是更主要指标。
- 详细报告：`README_BASELINES_M2F2_KFD_X2_5SETS.md`；逐样本分数：`evaluation/results/preds/baselines_m2f2_kfd_x2_20270101/`。

## 5. 检索投毒实验（poison-v1）

设置：`knowledge_base/ffpp_sowaiba_clip_lora`，FF++ 480 查询，top-5 count 投票；3 seeds（42/43/44）平均；防御 none/threshold(tau=0.6，另补 tau=0.5)/consistency。

- Clean Acc（none）：**0.8562**。
- 语料标签翻转（0.1%–5%）：影响小；5% real→fake 时 ΔAcc 仅 **-0.42 pt**，top-k poison hit rate 2.19%。
- 证据翻转最危险：top-k 翻转 60% 即 Acc **0.5000**、ASR **1.0000**；翻转 40% 时 ΔAcc -3.12 pt；threshold 基本无效，consistency 60% 时部分缓解（Acc 0.5979 / ASR 0.7847）。
- 查询扰动（160 平衡子集）：JPEG/blur/noise 使 Acc 下降约 4.4–12.5 pt；noise rate=0.7 最严重（Acc 0.6937，ΔAcc -12.5 pt，ASR fake→real 0.575）；threshold tau=0.6 进一步降至 0.6188。
- tau=0.6 阈值会伤 clean Acc（0.7896；67/480 查询 top-5 全被过滤）；tau=0.5 clean Acc 0.8542，较合理。
- 报告：`POISON_REPORT.md`；完整结果：`poisoning/results/poison-v1/summary_all.json`、`summary_all.jsonl`、`summary_threshold_tau05.json`、`representative/`。

## 6. 解释忠实度评估（faith-v1，LLM-as-a-Judge，修正输入后已完成）

- 口径：**LLM-as-a-Judge（Codex 使用模型记录为 GPT-6），不是人工标注**；`human_annotators=0`，人工 Cohen's κ 为 null。
- 样本：从 GRPO 五集 2,400 条输出中按“verdict 正确/错误 × RAG 正确/错误”4 格各 40 条，共 160 条；使用实际 GRPO 评估输入（每条固定 5 条 Reference）重建（FF++ 21 / CDF-v1 31 / CDF-v2 29 / DFDC 39 / WDF 40）。此前误用 `rerank_eval_inputs`（部分只有 3/6 条 Reference）产生的旧 judge 分数已作废并从仓库移除。
- 两轮独立 judge prompt（A/B）各 160 条、0 错误；A/B 平均二次加权 κ=**0.5566**（逐维 0.43–0.62）。

| 维度 | Judge A 均值 | Judge B 均值 | A/B QWK |
|---|---:|---:|---:|
| visual_grounding | 3.419 | 3.400 | 0.5479 |
| rag_citation | 4.631 | 4.581 | 0.4333 |
| conflict_handling | 3.994 | 4.056 | 0.6157 |
| verdict_consistency | 3.231 | 3.875 | 0.5891 |
| hallucination | 2.700 | 3.219 | 0.5970 |

- 结论：修正输入后 `rag_citation` 实际较高（4.63/4.58），旧低分是错误输入包造成的假象；当前短板是 **hallucination（2.70/3.22）** 与 **verdict_consistency（3.23/3.88）**，visual_grounding 约 3.4，conflict_handling 约 4.0。
- 快速 mitigation（严格引用 prompt 重生成，160 条，客观审计：错误 similarity 14.38%→9.38%、条数声称 7.50%→5.63%）经修正后 LLM judge 复评：方向不稳定（Judge A 多数维度 +0.03~+0.04，Judge B rag -0.094 / verdict -0.131 / halluc -0.144），**未显示稳定提升**；说明仅靠 prompt 约束不足以解决幻觉/一致性，需要引用校验后处理或定向监督训练。
- 报告：`evaluation/results/faithfulness/faith-v1/report.md`、`llm_judge/llm_judge_report.md`、`mitigation/report.md`、`mitigation/llm_judge_comparison.md`。

## 7. 用时汇总

见 `EXPERIMENT_TIMING_SUMMARY.md`；摘要：Stage3 RFT 训练 1h38m47s，Full RFT 训练 3h32m23s，GRPO 训练 13h40m49s；五集 RAG+shortQA 评估链约 54m–1h08m；投毒 suite 约 17m53s（CPU CLIP 特征提取略慢）；外部基线推理分钟级。

## 8. 演示系统

- 最终演示模型：**Stage3 RFT + GRPO（unseen 4,817）合并模型**，云端 `/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged`（当前软链接到 `/dev/shm/stage3_rft_grpo_unseen_merged`）。
- 检索：`knowledge_base/ffpp_sowaiba_clip_lora` 固定 CLIP-LoRA top-5。
- 启动：`python demo/app.py --host 127.0.0.1 --port 7860`，页面顶部配置 SSH 后保存并重载。
- 已修复：demo 默认生成预算从 512 提高到 2048（`DEMO_MAX_TOKENS` 可覆盖），避免 GRPO 输出在 `<verdict>` 前被截断导致 `UNPARSED`；本地实测 `query_894267621cb2.jpg` 在 2048 下得到 `<verdict>Real</verdict>`（约 21s）。
- 注意：主检测指标最优模型仍是 **Stage3 RFT (0.8079/0.8507/0.9274)**，演示系统按最新要求切换为 GRPO（0.8067/0.8469/0.9226）；结题材料中需明确该选择差异。

## 9. 主要限制与答辩口径

1. **预处理**：FF++ 全帧 dlib 裁剪、外部四集复用已有 224/256 裁剪图 resize，未严格复现 DeepfakeBench 对齐裁剪；对外部基线对比数值有此 caveat。
2. **M2F2 权重**：主结果用 HF 全量 checkpoint 的 densenet121 检测分支；官方 detector-only EfficientNet-B4 权重尚未验证；补充社区 stage1 densenet121 结果更低。
3. **忠实度**：修正输入后 LLM-as-a-Judge（GPT-6）已完成：rag_citation 4.63/4.58 较高，短板为 hallucination（2.70/3.22）与 verdict_consistency（3.23/3.88）；A/B 平均 QWK=0.5566。快速 citation-constrained prompt mitigation 经 judge 复评无稳定提升（Judge A 小幅+，Judge B 下降）；后续需引用/数值校验后处理、带引用监督的 F-CoT 训练与人工小样本复核。
4. **投毒**：仅 FF++ + `ffpp_sowaiba_clip_lora`；query perturb 在 160 子集；reranker/provenance 防御尚未接入完整 sweep。
5. **GRPO/Full RFT**：均未超过 Stage3 RFT；作为负结果/消融记录。

## 10. 关键产物与索引

- 主报告目录：`evaluation/results/reports/`
- 指标目录：`evaluation/results/metrics/`（含 `baseline_*`、`qwen35_*`）
- 基线逐样本：`evaluation/results/preds/baselines_m2f2_kfd_x2_20270101/`
- 投毒结果：`poisoning/results/poison-v1/`
- 忠实度：`evaluation/results/faithfulness/faith-v1/`
- 用时：`evaluation/results/reports/EXPERIMENT_TIMING_SUMMARY.md`
- 最新进度：`PROGRESS.md`；仓库 README：`README.md`
- 私有 HF 模型：Stage2/Stage3 各版本见 `PROGRESS.md` 第 3 节；GRPO 对照：`Surko2609/VRAG-DFD-Stage3-RFT-GRPO-Unseen4817-Qwen3.5-2B-20270102`
