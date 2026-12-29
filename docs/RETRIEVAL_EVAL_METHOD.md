# 检索库（FKD）综合评估方法与 Winner 选择

> 2026-12-25。基于 R7 的 15 个 run（3 个 FKD × 5 个 480 帧测试集）的 per-query 结果重算。
> 完整逐 run 指标：`evaluation/results/metrics/r7_comprehensive_metrics.json`；
> 宏观配对检验：`evaluation/results/metrics/r7_macro_paired.json`。

## 1. 为什么需要更完善的评估

旧口径只看 FF++ 480 帧、k=5 的多数票/相似度加权 AUC，问题：
- 单数据集结论容易被某个域（如 DFDC）主导，不能代表跨域检索能力；
- 没有 CI，无法判断差异是否只是抽样噪声（尤其 FF++ 只有 20 个源）；
- exact-label precision 对外部集不适用（外部标签名与 FF++ 不同）；
- 没有测 retrieval 质量（邻居标签纯度、多样性）与类别失衡（FAKE/REAL 召回差距）。

## 2. 评估协议

- **查询集**：FF++ 480（20 源）、CDF-v1 480（100 源）、CDF-v2 480（418 源）、DFDC 480（48 源）、WDF 480（43 源）；每集 real/fake 各 240。FFIW 因授权未获取，不参与。
- **KB/骨干**：旧 `ffpp_effort`（16,751 Effort）、新 `ffpp_sowaiba_effort`（20,751 Effort）、新 `ffpp_sowaiba_clip_lora`（20,751 CLIP-LoRA）。三者与查询源均源级不重叠。
- **检索**：FAISS IndexFlatIP 余弦 top-50，主评估 k=5（辅以 k=3/10 敏感性）。
- **连续分数**：`S_sim = Σ_{i∈top5, fake} sim_i / Σ sim_i`（相似度加权 fake 投票；另算 count、rank_weighted、sim_centered 四个变体做敏感性检查）。
- **判定阈值**：主指标用 threshold-free AUC；Acc/召回在 S_sim≥0.5 下报，另报 top-5 多数票。

### 指标定义
| 层 | 指标 | 说明 |
|---|---|---|
| 排序（主） | **Video AUC** | 同一 video_id 的 S_sim 求均值后算 AUC（每个视频单一标签；FF++ 40 个视频，外部分别 100/418/48/43 个） |
| 排序（辅） | Frame AUC、AP | 逐帧 S_sim 的 AUC / average precision |
| 决策 | Balanced Acc、FAKE/REAL 召回、Worst-class recall | S_sim≥0.5 下；worst-class = min(FAKE 召回, REAL 召回) |
| 检索 | Precision@5 (binary) | top-5 邻居 real/fake 与查询相同的比例；exact-label P@5 仅 FF++ 有意义 |
| 多样性 | top-5 distinct video ratio / label ratio | 邻居去重后的独立视频/标签比例 |
| 稳定性 | source-level bootstrap 95% CI (500 次) | 重采样 source（FF++ 按源号，外部按 video_id）；成对 bootstrap 比较各 KB |

## 3. Winner 规则（先固定口径，避免只看好看的数）

1. **主指标**：五个测试集的 **macro-average Video AUC**（每集等权，跨域泛化优先）。
2. 若两模型差值在成对 bootstrap 95% CI 内含 0（或差值 <2 pt），按序看**次要指标**（均为 macro-average）：
   `Frame AUC` → `Balanced Acc` → `Precision@5 (binary)` → `Worst-class recall`；
3. 仍并列则看 FF++ 同分布指标与验证集 val AUC；**不得**用单一有利数据集定 winner。
4. 旧库 `ffpp_effort` 作为基线；新库须在多数指标上优于旧库才可交下游。

## 4. 结果

### 4.1 Macro-average（5 个测试集等权，k=5）

| FKD | Video AUC | Frame AUC | Balanced Acc | Worst-class recall | P@5 binary |
|---|---:|---:|---:|---:|---:|
| 旧 ffpp_effort | 0.7802 | 0.7223 | 0.6492 | 0.4850 | 0.6255 |
| 新 sowaiba-effort | 0.8527 | 0.7524 | 0.7146 | **0.5842** | 0.7097 |
| 新 sowaiba-clip_lora | **0.8659** | **0.7602** | **0.7221** | 0.5750 | **0.7151** |

### 4.2 分数据集 Video AUC（括号为 source bootstrap 95% CI）

| 测试集 | 旧 ffpp_effort | 新 sowaiba-effort | 新 sowaiba-clip_lora |
|---|---:|---:|---:|
| FF++ | 0.9400 [0.859,1.000] | **0.9825** [0.950,1.000] | 0.9800 [0.945,1.000] |
| CDF-v1 | 0.8969 [0.831,0.953] | **0.9164** [0.861,0.962] | 0.9077 [0.832,0.964] |
| CDF-v2 | 0.6826 [0.634,0.729] | **0.6933** [0.653,0.736] | 0.6640 [0.617,0.709] |
| DFDC | 0.6076 [0.436,0.768] | 0.7865 [0.642,0.897] | **0.8819** [0.772,0.959] |
| WDF | 0.7739 [0.622,0.898] | 0.8848 [0.769,0.974] | **0.8957** [0.801,0.975] |

### 4.3 成对比较（CLIP-LoRA − Sowaiba-Effort）

| 数据集 | Δ Video AUC | 95% CI | P(CLIP>Effort) |
|---|---:|---|---:|
| FF++ | -0.0025 | [-0.0288, 0.0225] | 0.358 |
| CDF-v1 | -0.0087 | [-0.0569, 0.0460] | 0.350 |
| CDF-v2 | -0.0292 | [-0.0638, 0.0067] | 0.044 |
| DFDC | **+0.0955** | [0.0114, 0.2013] | 0.988 |
| WDF | +0.0109 | [-0.0677, 0.0905] | 0.598 |
| **Macro** | **+0.0132** | **[-0.0142, 0.0416]** | **0.813** |

## 5. Winner 判定

1. 三个库中 **旧 ffpp_effort 全面落后**（macro Video AUC 0.780 vs 新库 0.853/0.866），淘汰。
2. 新两库：**主指标 macro Video AUC** 上 `sowaiba-clip_lora` 0.8659 > `sowaiba-effort` 0.8527（+1.32 pt）；但成对 bootstrap 95% CI [-1.42, +4.16] pt 含 0，不能宣称统计显著，进入次要指标。
3. 次要指标前 3 项均由 **CLIP-LoRA** 胜出：Frame AUC 0.7602 vs 0.7524、Balanced Acc 0.7221 vs 0.7146、P@5 binary 0.7151 vs 0.7097；只有 worst-class recall Effort 略高（0.5842 vs 0.5750）。
4. 分域看：CLIP-LoRA 优势主要来自 DFDC（+9.5 pt Video AUC，CI 不含 0）与 WDF；Effort 在 CDF-v1/v2 与 FF++ 视频 AUC 上略优（但 CI 均含 0）。FF++ 同分布上 CLIP-LoRA Acc/frame AUC/P@5 更高、视频 AUC 仅低 0.25 pt。
5. 因此按预先固定的规则：**Winner = `knowledge_base/ffpp_sowaiba_clip_lora`，同源权重 `models/clip/clip_lora_ffpp_sowaiba_merged`**（val AUC 0.9492）；`ffpp_sowaiba_effort` 保留为强对照（尤其 CDF-v1/v2），`ffpp_effort` 作为旧基线。

## 6. 限制
- 只有 20 个 FF++ 测试源，CI 较宽；外部 4 集为镜像/派生采样，不是官方完整测试协议；FFIW 缺失；
- 新库新增 Sowaiba 域后，CDF 上出现 REAL 召回高、FAKE 召回低的偏置（worst-class recall 下降），下游 RAG 需注意；
- 结论是「检索库/查询特征的检索能力」比较，不代表下游 MLLM RAG 最终指标；最终以 P3 reranker/自适应 k 后的下游验证为准。
