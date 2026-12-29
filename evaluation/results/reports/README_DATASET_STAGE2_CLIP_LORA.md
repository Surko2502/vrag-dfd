---
license: other
tags:
  - deepfake-detection
  - rag
  - stage2
  - clip-lora
---

# VRAG-DFD Stage2 F-CoT 训练数据（CLIP-LoRA 检索报告版，2026-12-26）

用 R7 检索 winner **CLIP-LoRA**（`knowledge_base/ffpp_sowaiba_clip_lora`，20,751 向量；合并 CLIP 权重 `Surko2609/VRAG-DFD-CLIP-LoRA-ffpp-sowaiba-20261225`）对 `rag_finetune_data_cap8.jsonl` 的每条查询重新检索 top-5 证据，替换 user prompt 中的作者报告；assistant 监督文本（三段式 F-CoT + `<verdict>`）保持不变。查询图自身不进入 top-5（共跳过 491 次自匹配）。

## 文件

| 文件 | 行数 | real / fake | 说明 |
|---|---:|---|---|
| `rag_finetune_data_cap8_clip_lora.jsonl` | 6,719 | 1,279 / 5,440 | cap8 全量，FF++ 自然分布 |
| `rag_finetune_data_cap8_clip_lora_bal.jsonl` | 2,558 | 1,279 / 1,279 | pilot 1:1 下采样（make_balanced_subset.py，seed 0） |
| `rag_finetune_data_cap8_clip_lora_full_bal.jsonl` | 10,880 | 5,440 / 5,440 | 完整 Stage2 1:1（real 过采样，make_oversampled_subset.py，seed 42） |

- 格式：每行 `{id, messages:[user, assistant], images:[rel_path]}`；`images` 为相对 `/root/autodl-tmp/VRAG-DFD-train` 的 FF++ 路径（`images/deepfakes_detection_datasets/...`）
- user 内容：`<image>` + `[Retrieval Report (RAG Context)]`（类似度 + Reference annotation，top-5）+ 三段式推理指令
- system prompt 使用项目 `scripts_run/prompts.txt`
- 所有图片存在（missing 0）；前 200 条平均 top-1 similarity ≈ 0.869（pilot）/ 0.865（全量）/ 0.889（full_bal）

## 生成脚本

`regen_stage2_rag_clip_lora.py`（RAGSystem backbone=clip, clip_model=clip_lora_ffpp_sowaiba_merged, database_dir=knowledge_base/ffpp_sowaiba_clip_lora, k_fetch=6 → 排除自身取 top-5）。旧 Effort 版本数据集仍在本地/云盘 `rag_finetune_data_cap8_effort*.jsonl`。
