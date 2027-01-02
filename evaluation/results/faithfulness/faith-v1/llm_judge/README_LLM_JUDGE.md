# LLM-as-a-Judge 忠实度评审包（faith-v1/llm_judge）

本目录用于**用大模型替代人工标注**完成 `faith-v1` 160 条忠实度评审。结果口径是 `llm_as_judge`，不是人工标注；不报告人工 Cohen's κ。

## 文件

- `llm_judge_prompts.jsonl`：160 条请求包，包含
  - `query_image_local`（本地可读图片路径，已验证 160/160 可读）
  - `query_image_cloud`（云端原始路径）
  - 完整 RAG 检索报告（来自原始输入，不截断）
  - 模型完整输出
  - 真实标签 / 模型 verdict / RAG 多数票 / 冲突标记
  - `system_prompt_a`、`system_prompt_b`（两套独立 judge prompt）
  - `rubric` 与 `json_schema`
- `llm_judge_A.jsonl` / `llm_judge_B.jsonl`：运行后生成的逐条 judge 结果（含 5 维 1–5 分、evidence、usage、raw）
- `llm_judge_agreement.json`：两次 judge 的一致性（二次加权 Cohen's κ、exact/within-1 一致率）与汇总统计
- `llm_judge_report.md`：可直接查看的报告

## 运行步骤

### 1. 调用 OpenAI-compatible API（推荐：独立强多模态模型）

```bash
export LLM_JUDGE_BASE_URL="https://api.openai.com/v1"   # 或你的网关地址
export LLM_JUDGE_API_KEY="<your key>"
export LLM_JUDGE_MODEL="<model name, e.g. your available GPT model>"

python scripts_run/run_llm_judge.py --variant both --api-format openai
```

如果使用 Anthropic Messages API：

```bash
python scripts_run/run_llm_judge.py --variant both --api-format anthropic \
  --base-url https://api.anthropic.com/v1 --model <claude-model>
```

其它 OpenAI-compatible 服务（OpenRouter、vLLM、Ollama、Azure 兼容网关等）也可以，只要支持 `/chat/completions` + `image_url` 多模态输入。脚本支持 `--limit N` 先跑少量 smoke、`--dry-run` 查看请求、自动跳过已完成 sample（断点续跑）。

### 2. 汇总与一致性报告

```bash
python scripts_run/aggregate_llm_judge.py
```

会生成/更新：
- `llm_judge_agreement.json`
- `llm_judge_report.md`

### 3. 与规则代理对比（可选）

`aggregate_llm_judge.py` 会自动读取 `../auto_scores.jsonl`，计算五个维度上 `auto_proxy_v1` 与 judge A 的 Spearman 相关，写进 `llm_judge_agreement.json`。

## 注意

- 必须把图片一起发给多模态 judge；纯文本 judge 的 `visual_grounding` 不可信。
- 建议 judge 模型不要与被评模型同源/同家族，减少自偏好偏差。
- A/B 两套 prompt 的一致性只是 judge–judge agreement，不是人工 κ。
- 若只跑一个 variant，生成的 `inter_judge_agreement` 会为空，此时仅报告单 judge 分布。
