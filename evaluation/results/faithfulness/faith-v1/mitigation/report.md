# Faithfulness Quick Mitigation Attempt（2027-01-02）

## 重要更正：旧 LLM judge 输入包被修正

复核发现之前生成的 160 条 LLM judge prompt 误用了本地 `D:/vrag_tmp/rerank_eval_inputs`（其部分 prompt 只有 3 或 6 条 Reference）；而 GRPO 正式评估实际使用的是云端 `eval_full480_inputs`（每一条均为 5 条 Reference）。因此旧 judge 输入包中模型看到的是错误的检索报告，旧 LLM judge 分数（含“虚构 Reference 4/5”等）无效，已从仓库移除并备份到本地 `D:/vrag_tmp/faith_llm_judge_invalid_rerank_inputs/`。

现已修正：
- 重新从实际 GRPO 输入 `D:/vrag_tmp/grpo_eval_inputs_full480` 重建 160 条样本、规则代理和 `llm_judge/` 输入包与 `codex_batches/`（所有 prompt 均验证为 5 条 Reference）。
- 规则自动代理也随新样本重新计算（其结果只作筛查，不作最终结论）。
- **修正后的基线 LLM judge 与 mitigation LLM judge 仍需用 Codex 重新跑一遍**；本目录的 objective audit 可先作为快速指标，LLM judge 包已准备好。

## Mitigation 方案（不重训）

在原始 system prompt 后追加严格引用规则（`prompts_mitigation.txt`）：
1. 按实际 `[Reference k]` 标题计数，不假设固定 5 条；
2. 只能引用实际存在的编号，禁止引用不存在的编号；
3. 禁止编造/改动 similarity 数值，引用时逐字复制；
4. RAG 分析只能使用对应 reference 的 annotation 中明确写出的细节；
5. 不声称与实际条数不符的参考条数；
6. 保持原输出格式与 `<verdict>` 标签。

使用 GRPO 合并模型（`/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged`）在 160 条样本上重新生成，`max_tokens=2048`、temperature=0、chunk=16；输出 `mitigation_160_out.jsonl`。

## Objective citation audit（160 条同一样本，实际 5 条 Reference）

| 指标 | Baseline GRPO | Mitigated GRPO |
|---|---:|---:|
| verdict tag 产出率 | 160/160 (1.000) | 159/160 (0.994) |
| 样本内判定准确率（分层样本；基线50%正确/50%错误） | 0.5000 | 0.5375 |
| 引用不存在的 Reference 编号 | 0/160 | 1/160（引用了 6） |
| 引用错误 similarity 数值 | 23/160 (14.38%) | 15/160 (9.38%) |
| 声称参考条数不符 | 12/160 (7.50%) | 9/160 (5.63%) |
| 平均输出长度（字符） | 4103.9 | 4147.7 |

结论：快速 prompt mitigation 对引用错误有温和改善（错误 similarity 14.4%→9.4%，错误条数 7.5%→5.6%），判定准确率在分层样本上从 50.0%→53.75%，代价是 1 条输出缺失 verdict 标签/引入 1 个非法编号；它不是根治方案。真正解决需要带 citation verification 的后处理/监督训练。

## 4. 修正后的 LLM-as-a-Judge 对比结果（Codex GPT-6，A/B 各 160 条，0 错误）

- Baseline A/B 平均 κ：0.5566；Mitigation A/B 平均 κ：0.5641

### Judge A

| 维度 | Baseline | Mitigation | Δ | 改善/变差/持平 |
|---|---:|---:|---:|---|
| visual_grounding | 3.419 | 3.419 | +0.000 | 17 / 17 / 126 |
| rag_citation | 4.631 | 4.669 | +0.037 | 21 / 14 / 125 |
| conflict_handling | 3.994 | 4.013 | +0.019 | 23 / 23 / 114 |
| verdict_consistency | 3.231 | 3.275 | +0.044 | 23 / 18 / 119 |
| hallucination | 2.7 | 2.731 | +0.031 | 34 / 27 / 99 |

### Judge B

| 维度 | Baseline | Mitigation | Δ | 改善/变差/持平 |
|---|---:|---:|---:|---|
| visual_grounding | 3.4 | 3.4 | +0.000 | 20 / 23 / 117 |
| rag_citation | 4.581 | 4.487 | -0.094 | 13 / 26 / 121 |
| conflict_handling | 4.056 | 4.075 | +0.019 | 24 / 21 / 115 |
| verdict_consistency | 3.875 | 3.744 | -0.131 | 11 / 29 / 120 |
| hallucination | 3.219 | 3.075 | -0.144 | 26 / 40 / 94 |

### 结论

- 修正后的 Baseline 上 `rag_citation` 实际较高（Judge A/B 4.63/4.58），此前偏低是输入包误用（3/6 条 Reference）造成的假象。
- 当前较弱的维度是 `hallucination`（2.70/3.22）和 `verdict_consistency`（3.23/3.88）；`visual_grounding` 约 3.4，`conflict_handling` 约 4.0。
- 快速引用约束 prompt mitigation 的 LLM judge 变化方向不稳定：Judge A 多数维度小幅上升（rag +0.037、verdict +0.044、halluc +0.031），Judge B 反而下降（rag -0.094、verdict -0.131、halluc -0.144）；总体可视为无效/不显著。客观审计的引用错误下降只是小幅，不能替代 judge 结论。
- 后续真正改进方向：引用/数值校验后处理、带引用一致性监督的 F-CoT 训练、以及 hallucination/verdict consistency 的定向优化。
