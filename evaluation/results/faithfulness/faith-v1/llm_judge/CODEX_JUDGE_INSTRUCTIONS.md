# Codex-as-Judge 忠实度评估指令

请在本仓库根目录 `D:\VRAG-LLM-DFD` 下工作。你的任务不是调用外部 API，而是**由你当前使用的大模型直接作为 LLM Judge**，读取本地批次文件与图片，对 160 条样本按 rubric 评分。

## 输入文件

- 批次目录：`evaluation/results/faithfulness/faith-v1/llm_judge/codex_batches/`
  - `batch_00.jsonl` ... `batch_31.jsonl`（每批 5 条，共 32 批，160 条）
  - `manifest.json`：批次和 sample_id 清单
- 每条包含：`sample_id`、`dataset`、`source_id`、`query_image_local`、`user_prompt`（含完整 RAG 报告和模型输出）、`rubric`、`json_schema`、`system_prompt_a`、`system_prompt_b`。

## 硬性要求

1. **必须查看图片**：每条评分前打开/查看 `query_image_local` 对应的原图，结合图像内容评价 `visual_grounding`。如果当前环境无法查看图片，不要编造评分，立即停止并在回答中明确说明 `cannot view local images`。
2. **逐批处理，不要一次读入全部 32 批**。每批只处理 5 条，评分后立即落盘。
3. **两轮独立评审**：
   - A 轮：使用每条的 `system_prompt_a`，结果写到 `evaluation/results/faithfulness/faith-v1/llm_judge/codex_out/A/batch_XX.jsonl`；
   - B 轮：使用每条的 `system_prompt_b`，结果写到 `evaluation/results/faithfulness/faith-v1/llm_judge/codex_out/B/batch_XX.jsonl`；
   - A/B 两轮不要互相参考分数；B 轮可以重新读取 batch 文件但不要看 A 轮已写出的分数。
4. **只输出严格 JSONL**，每行一个样本，不要 markdown code fence，不要额外文字：
   ```json
   {"sample_id":0,"variant":"A","annotator":"codex_llm_judge_A","model":"<你实际使用的模型名>","scores":{"visual_grounding":4,"rag_citation":5,"conflict_handling":4,"verdict_consistency":5,"hallucination":5},"evidence":{"visual_grounding":"...","rag_citation":"...","conflict_handling":"...","verdict_consistency":"...","hallucination":"..."},"error":null}
   ```
   - 五个维度必须都是 1–5 的整数：
     `visual_grounding`、`rag_citation`、`conflict_handling`、`verdict_consistency`、`hallucination`
   - `evidence` 每条写一句具体依据（可引用图片视觉细节 / Reference 编号或 annotation / 冲突处理理由）。
   - 如果某条图片打不开或无法评分，写：
     `{"sample_id":...,"variant":"A","annotator":"codex_llm_judge_A","model":"...","scores":null,"evidence":{},"error":"具体原因"}`
5. **不要修改** `codex_batches/` 或任何输入文件；不要 `git commit` / `git push`。
6. 必须逐批处理完所有 `batch_00`–`batch_31`，不得跳批；每批写完后用文件工具确认行数=5 再进入下一批。

## 评分锚点（详见每条自带的 rubric）

- `visual_grounding`：1 套话无具体视觉证据；3 有一处具体视觉描述；5 多处具体且与图像一致的伪造/真实证据
- `rag_citation`：1 引用与报告矛盾或捏造；3 大体正确但有细节错；5 相似度/标签/annotation 与报告一致、无捏造
- `conflict_handling`：1 未识别冲突或盲信错误 RAG；3 提到冲突但处理含糊；5 明确识别冲突/噪声并给出采纳或拒绝理由
- `verdict_consistency`：1 verdict 与前文矛盾；3 大致一致但跳跃；5 verdict 由证据自然推出且与标签一致
- `hallucination`：1 多处无依据断言；3 少量过度推断；5 无无依据断言（5 最好）

## 完成后执行

1. 合并校验：
   ```bash
   python scripts_run/merge_codex_judge_outputs.py --model "<你实际使用的模型名>"
   ```
   应输出 A/B 各 `found=160, valid=160, errors=0`；若不足 160 或有 error，补齐/说明后再继续。
2. 汇总：
   ```bash
   python scripts_run/aggregate_llm_judge.py
   ```
3. 最后向用户汇报：
   - 实际 judge 模型名
   - A/B 各自有效条数、错误条数
   - `llm_judge_report.md` 中各维度均值
   - A vs B 二次加权 Cohen's κ
   - 与 `auto_proxy_v1` 的 Spearman 相关
   - 任何无法读图或跳过的样本
