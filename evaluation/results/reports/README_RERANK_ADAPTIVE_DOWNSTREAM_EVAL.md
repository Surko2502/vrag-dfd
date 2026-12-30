# 重排 rr-v1 与自适应 top-k 接入下游 RAG 评估（2026-12-30）

## 1. 接入方案

- 检索候选来源：R7 各测试集 `top50.jsonl`（FF++ / CDF-v1 / CDF-v2 / DFDC / WDF 各 480 帧，CLIP-LoRA FF+++Sowaiba KB）
- 模型：当前最佳 RAG 模型 **Stage3 RFT（checkpoint-4027）**，合并模型 `/root/autodl-tmp/models/stage3_rft_fcot_merged`
- **FF++**：`rr-v1` 重排 top50 → 取自适应 elbow 的 `k_used`（min_k=3 / max_k=6）个重排后候选（`rr_v1 + adaptive_elbow`）
- **外部四集**：`rr-v1` 在外部检索指标上是负迁移（见 §2），因此只用相似度顺序 + 自适应 elbow `k_used`（`adaptive_elbow_similarity`，no rr-v1）
- 生成 prompt 采用与基线一致的 `[Retrieval Report (RAG Context)]` 三段式格式；vLLM max_tokens=2048，chunk=32；teacher-forcing `<verdict>` rescore；解析失败 0。

## 2. 检索侧前后对比（480 帧/集，top-5 指标）

### FF++

| 检索配置 | precision@5 exact | precision@5 binary | label_acc@5 | 平均 k |
|---|---:|---:|---:|---:|
| 基线 top-5（相似度） | 0.6200 | 0.8508 | 0.8562 | 5.00 |
| rr-v1 重排 top-5 | **0.7500** | **0.8817** | **0.8833** | 5.00 |
| 自适应 elbow top-k（相似度顺序） | 0.6286 | 0.8540 | 0.8583 | 3.63 |
| rr-v1 + 自适应 elbow | **0.7503** | 0.8812 | 0.8812 | 3.63 |

### 外部四集（Macro 平均）

| 检索配置 | binary@k | label_acc | 平均 k |
|---|---:|---:|---:|
| 基线 top-5（相似度） | 0.7151 | **0.7221** | 5.00 |
| rr-v1 重排 top-5 | 0.7109 | 0.7125 | 5.00 |
| 自适应 elbow top-k（相似度顺序） | **0.7151** | 0.7217 | 3.46 |
| rr-v1 + 自适应 elbow | 0.7090 | 0.7083 | 3.46 |

- 结论：rr-v1 对 FF++ 有明确检索提升（exact +13 pt），但对外部四集（CDF-v2 / DFDC / WDF 明显）为负迁移，因此下游只对 FF++ 启用 rr-v1；自适应 elbow 在外部平均 k 从 5.0 降到约 3.4–3.4（减少约 31% 参考数）且检索指标基本持平。

## 3. 下游 RAG F-CoT 评估结果（Stage3 RFT，full480×5）

| 测试集 | 基线 top-5 Acc | 接入后 Acc | 基线 Frame AUC | 接入后 Frame AUC | 基线 Video AUC | 接入后 Video AUC | 平均 k |
|---|---:|---:|---:|---:|---:|---:|---:|
| FF++ | 0.9479 | **0.9583** | 0.9720 | **0.9813** | 0.9888 | **0.9913** | 3.63 |
| CDF-v1 | 0.8729 | **0.8750** | 0.9055 | 0.8943 | 0.9741 | 0.9733 | 3.43 |
| CDF-v2 | 0.8042 | **0.8146** | 0.9026 | 0.8991 | 0.9010 | **0.9016** | 3.43 |
| DFDC | **0.7042** | 0.6958 | **0.7091** | 0.6944 | **0.9427** | 0.8785 | 3.39 |
| WDF | 0.7104 | **0.7312** | 0.7641 | 0.7635 | 0.8304 | **0.8457** | 3.40 |
| **Macro(5)** | 0.8079 | **0.8150** | **0.8507** | 0.8465 | **0.9274** | 0.9181 | 3.46 |
| **Macro(外部4)** | 0.7729 | **0.7791** | **0.8203** | 0.8128 | **0.9121** | 0.8998 | - |

- 变化：Macro Acc **+0.71 pt**（外部 4 集 +0.62 pt）；Macro Frame AUC -0.42 pt；Macro Video AUC -0.93 pt
- FF++ 三项全升（Acc +1.04 pt、Frame AUC +0.93 pt、Video AUC +0.25 pt），与检索侧 rr-v1 提升一致
- 外部：Acc 多数上升（CDF-v1 +0.21、CDF-v2 +1.04、WDF +2.08 pt），但 DFDC Acc -0.84 pt、Video AUC **-6.42 pt**，导致外部 Video AUC 整体下降；解析失败全部 0
- 自适应 top-k 使每集参考数从 5.0 降到约 3.4–3.6（约 -31%），在 Acc 上总体不降反升，但对 DFDC Video AUC 有负面影响

## 4. 结论与建议

1. **FF++ 可启用 rr-v1 + 自适应 top-k**：检索与下游 Acc/Frame/Video 均提升；适合 FF++ 同分布场景。
2. **外部四集不建议启用 rr-v1**（检索侧负迁移）；自适应 top-k 可节省约 31% 引用长度、Acc 略升，但需注意 DFDC Video AUC 下降；若追求稳健 AUC，外部建议保留固定 top-5 或把 `min_k` 提高到 5 对高风险域保守处理。
3. 当前最佳整体配置仍以 **Stage3 RFT + CLIP-LoRA top-5** 为 AUC 基线；集成 rerank/adaptive 可作为**精度优先/减 token** 的变体；后续可按域配置（FF++ 用 rr-v1+adaptive，外部用固定 top-5 或外部域 reranker）。
4. 本实验没有做「只 rerank 不 adaptive / 只 adaptive 不 rerank」的完整 2×2 下游消融（检索侧已给出对应指标）；如需严格消融可再各跑一轮。

## 5. 产物

- 指标：`evaluation/results/metrics/qwen35_stage3_rft_rr_metrics.json`、`qwen35_stage3_rft_rr_eval_summary.txt`、`qwen35_stage3_rft_rr_plan_summary.json`
- 评估输入/计划（本地）：`D:/vrag_tmp/rerank_eval_inputs/`；云端 `/root/autodl-tmp/r5_work/eval_rr_inputs/`
- 报告：本文件
