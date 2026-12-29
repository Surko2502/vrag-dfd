---
license: other
tags:
  - deepfake-detection
  - fcot
  - rag
  - stage2
  - qwen3-vl-plus
---

# VRAG-DFD 自生成 F-CoT 数据（Qwen3-VL-Plus，2026-12-28）

用阿里云百炼 `qwen3-vl-plus` 重新生成的 FaceForensics++ + 外部四集 F-CoT 监督数据，替代作者原始 gold assistant。

## 生成方式

- 模型：`qwen3-vl-plus`（DashScope OpenAI-compatible API，temperature=0.2，max_tokens=1800）
- 输入：query 图片（缩放到 ≤1,003,520 像素、JPEG q90）+ CLIP-LoRA top-5 `[Retrieval Report (RAG Context)]`
- system prompt：`prompts.txt`（三段式交叉验证）
- 生成约束：提供真实标签（不在输出中提及），要求三段标签闭合并以 `<verdict>Real/Fake</verdict>` 结尾；检索报告与真实标签/视觉证据冲突时，要求明确指出检索噪声并拒绝
- 后处理：修复个别缺失的 `</Fusion, Reasoning, and Decision>` 闭合标签；统一校验三段标签、唯一 verdict 且与真标签一致；剔除格式不合格与 API 内容审核拒绝样本

## 统计

| 文件 | 行数 | REAL / FAKE | 说明 |
|---|---:|---|---|
| `fcot_qwen35_plus_ffpp_unique.jsonl` | 6,679 | 1,271 / 5,408 | FF++ 去重图片，每张一条新 F-CoT |
| `fcot_qwen35_plus_ffpp_balanced.jsonl` | 10,816 | 5,408 / 5,408 | 1:1 平衡版（real 过采样） |
| `fcot_qwen35_plus_ext2000.jsonl` | 2,000 | 1,000 / 1,000 | 外部四集训练图（CDF-v1/CDF-v2/DFDC/WDF 各 500），测试视频已排除 |

- 计划 FF++ 唯一图 6,719 张，其中 **40 张被 DashScope 图片内容审核拒绝**（`failed_ids.txt`），其余 6,679 张成功；因此平衡版为 10,816 条（5,408 + 5,408），不是 10,880。
- 外部 2,000 张全部成功；其中 541 条 top-5 检索多数票与真标签冲突（27.1%），生成答案已显式识别并拒绝检索噪声。
- 审计（`audit.json`）：三条 jsonl 的三段标签缺失=0、verdict 数量异常=0、角色顺序异常=0、本机图片缺失=0。
- 平均 assistant 长度：FF++ ~3,985 字符；外部 ~4,054 字符。

## Token 与费用

- 有效样本累计输入：19,480,792 tokens；输出：7,018,385 tokens
- 按 `qwen3-vl-plus` ≤32K 输入档位（¥1/百万输入、¥10/百万输出）估算约 **¥89.66**（不含失败重试少量消耗）

## 数据格式

每条：

```json
{
  "id": "ff_0000",
  "images": ["images/deepfakes_detection_datasets/..."],
  "messages": [
    {"role": "system", "content": "<prompts.txt>"},
    {"role": "user", "content": "<image> ... [Retrieval Report (RAG Context)] ..."},
    {"role": "assistant", "content": "<Preliminary Visual Analysis>...\n<RAG Reference Information Analysis>...\n<Fusion, Reasoning, and Decision>...\n<verdict>Fake</verdict>"}
  ]
}
```

- FF++ 图片路径为相对 `/root/autodl-tmp/VRAG-DFD-train/` 的 `images/...`（与项目 Stage2 训练数据一致）
- 外部四集图片路径为 `/root/autodl-tmp/external_train/<dataset>/<real|fake>/...`
- `generation_manifest.jsonl` 记录每条样本的状态、标签、token 用量、尝试次数、外部检索是否冲突

## 文件

- 数据：3 个 jsonl
- `summary.json`、`audit.json`、`failed_ids.txt`、`generation_manifest.jsonl`
- `generation/`：生成/后处理脚本与 system prompt
- `README.md`

## 说明

- 仅用于研究用途；原始图片来源遵守 FF++ 与 CDF/DFDC/WDF 各自许可，不再分发原始图片。
- 40 条失败样本可在后续用其他模型/重试补齐；当前数据已可直接用于 Stage2 训练。

## 2026-12-29 补充：全量冲突审计（FF++ 也有 541 个冲突 id）

原统计只覆盖外部 2,000 条（`retrieval_conflict=true` 541 条，27.05%）；FF++ 的 `retrieval_conflict` 字段是 null。
新增 `conflict_registry.jsonl`（8,679 行，按 id 一条）与 `conflict_audit.json`，由
`generation/audit_conflict.py` 从两份 jsonl 的 top-5 参考注记重算多数票（在外部 2,000 条上与 manifest 2000/2000 一致）：

| 范围 | 唯一 id | 冲突 | 冲突率 |
|---|---:|---:|---:|
| FF++（balanced 去重） | 6,679 | 541 | 8.10% |
| 外部四集 | 2,000 | 541 | 27.05% |
| 全部 | 8,679 | 1,082（可判 8,676） | 12.47% |

- `conflict_registry.jsonl` 字段：`id, dataset, gold, refs_top5, n_fake_ref, n_real_ref, n_unknown_ref, majority, conflict, manifest_conflict, n_rows_in_dataset_file, verdict_ok`
- 3 条不可判：`ff_5942`、`ff_5474`、`ff_2944`（卡通图的非标准注记）
- Stage2 mixed 的 F-CoT 部分 12,816 行里有 **1,207 行**冲突（FF++ balanced 666 + 外部 541）
- 报告：`evaluation/results/reports/FCOT_CONFLICT_REPORT.md`
