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

## 待完成

- 用修正后的 `llm_judge/` 与 `llm_judge_mitigation/` batches 重跑 Codex LLM-as-a-Judge（A/B 两轮，160×2 each），再运行 `scripts_run/merge_codex_judge_outputs.py` 与 `aggregate_llm_judge.py` 得到正式评分对比；在此之前不应把旧的 `rag_citation=1.78/hallucination=1.98` 当作最终结论。
