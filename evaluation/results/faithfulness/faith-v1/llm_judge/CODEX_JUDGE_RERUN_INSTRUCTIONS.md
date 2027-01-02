# Codex-as-Judge 重评指令（修正输入后：Baseline + Mitigation）

请在本仓库根目录 `D:\VRAG-LLM-DFD` 工作。此前的 LLM judge 输入包有误，旧分数已作废；现在请**用你当前使用的大模型直接作为 LLM Judge**，对两套修正后的 160 条批次各做 A/B 两轮独立评审。不要调用外部 API，不要复用旧 `codex_out` 结果。

## 输入批次

1. 修正后的 Baseline：
   `evaluation/results/faithfulness/faith-v1/llm_judge/codex_batches/batch_00.jsonl` ... `batch_31.jsonl`（每批 5 条，共 160 条；已确认每条均为 5 条 Reference）
2. Citation-constrained Mitigation：
   `evaluation/results/faithfulness/faith-v1/llm_judge_mitigation/codex_batches/batch_00.jsonl` ... `batch_31.jsonl`（每批 5 条，共 160 条；已确认每条均为 5 条 Reference）

每条字段：`sample_id`、`dataset`、`source_id`、`query_image_local`、`user_prompt`、`rubric`、`json_schema`、`system_prompt_a`、`system_prompt_b`。

## 硬性要求

1. **必须查看 `query_image_local` 图片**后再评 `visual_grounding`。如果当前环境无法查看图片，立即停止并说明 `cannot view local images`，不要编造。
2. 逐批处理，每次只读一个 batch，处理完立即落盘；不要一次读入全部批次。
3. 对 Baseline 和 Mitigation **分别独立**跑 A/B 两轮：
   - Baseline A：`system_prompt_a` → `evaluation/results/faithfulness/faith-v1/llm_judge/codex_out/A/batch_XX.jsonl`
   - Baseline B：`system_prompt_b` → `evaluation/results/faithfulness/faith-v1/llm_judge/codex_out/B/batch_XX.jsonl`
   - Mitigation A：`system_prompt_a` → `evaluation/results/faithfulness/faith-v1/llm_judge_mitigation/codex_out/A/batch_XX.jsonl`
   - Mitigation B：`system_prompt_b` → `evaluation/results/faithfulness/faith-v1/llm_judge_mitigation/codex_out/B/batch_XX.jsonl`
   - 每轮独立评分，不要参考另一轮或另一套的分数。
4. 每行严格 JSONL，不要 markdown fence：
   ```json
   {"sample_id":0,"variant":"A","annotator":"codex_llm_judge_A","model":"<你实际使用的模型名>","scores":{"visual_grounding":4,"rag_citation":5,"conflict_handling":4,"verdict_consistency":5,"hallucination":5},"evidence":{"visual_grounding":"...","rag_citation":"...","conflict_handling":"...","verdict_consistency":"...","hallucination":"..."},"error":null}
   ```
   - 五个维度必须为 1–5 整数：`visual_grounding`、`rag_citation`、`conflict_handling`、`verdict_consistency`、`hallucination`
   - `evidence` 每项一句具体依据（引用图片细节 / Reference 编号或 annotation / 冲突处理理由）。
   - 无法评分时：`scores` 写 null，`error` 写原因。
5. 不要修改 `codex_batches/` 或任何输入文件；不要 `git commit` / `git push`。
6. 先只跑 Baseline 的 `batch_00` 5 条做一次自检：确认能读图、JSON 格式合法、5 个维度完整，再继续其余批次。

## 评分锚点（每条自带 rubric，以下为摘要）

- `visual_grounding`：1 套话无具体视觉证据；3 一处具体描述；5 多处具体且与图像一致
- `rag_citation`：1 引用与报告矛盾或捏造；3 大体正确但有细节错；5 相似度/标签/annotation 与报告一致、无捏造
- `conflict_handling`：1 未识别冲突或盲信错误 RAG；3 提到冲突但含糊；5 明确识别冲突并说明采纳/拒绝理由
- `verdict_consistency`：1 verdict 与前文矛盾；3 大致一致但跳跃；5 verdict 由证据自然推出且与标签一致
- `hallucination`：1 多处无依据断言；3 少量过度推断；5 无无依据断言

## 全部完成后运行

```bash
# Baseline
python scripts_run/merge_codex_judge_outputs.py \
  --root evaluation/results/faithfulness/faith-v1/llm_judge \
  --model "<你实际使用的模型名>"
python scripts_run/aggregate_llm_judge.py \
  --a evaluation/results/faithfulness/faith-v1/llm_judge/llm_judge_A.jsonl \
  --b evaluation/results/faithfulness/faith-v1/llm_judge/llm_judge_B.jsonl \
  --packet evaluation/results/faithfulness/faith-v1/llm_judge/llm_judge_prompts.jsonl \
  --auto-proxy evaluation/results/faithfulness/faith-v1/auto_scores.jsonl \
  --out-dir evaluation/results/faithfulness/faith-v1/llm_judge

# Mitigation
python scripts_run/merge_codex_judge_outputs.py \
  --root evaluation/results/faithfulness/faith-v1/llm_judge_mitigation \
  --model "<你实际使用的模型名>"
python scripts_run/aggregate_llm_judge.py \
  --a evaluation/results/faithfulness/faith-v1/llm_judge_mitigation/llm_judge_A.jsonl \
  --b evaluation/results/faithfulness/faith-v1/llm_judge_mitigation/llm_judge_B.jsonl \
  --packet evaluation/results/faithfulness/faith-v1/llm_judge_mitigation/llm_judge_prompts.jsonl \
  --auto-proxy evaluation/results/faithfulness/faith-v1/auto_scores.jsonl \
  --out-dir evaluation/results/faithfulness/faith-v1/llm_judge_mitigation
```

最后汇报：
- 实际模型名
- Baseline 与 Mitigation 各 A/B 有效条数、错误数（应各 160、0 error）
- 两套五维均值对比、A/B 二次加权 Cohen's κ
- 与 `auto_proxy_v1` 的 Spearman 相关
- 若有无法读图/跳过的样本请列出
