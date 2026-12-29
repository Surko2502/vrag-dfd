# FKD_REPORT · 取证知识库（FF++ + Sowaiba）交付与三方对照

> 分工二（P2 黎坤朗）交付汇总页｜整理日期：2026-12-29
> 本页只汇总**已经写在仓库里**的读数与产物，不引入任何新实验。
> 数据来源：`PROGRESS.md`、`annotations/README.md`、`annotations/audit_ffpp_*/audit.json`、
> `evaluation/results/reports/R7_RETRIEVAL_COMPARISON.md`、`README_CLIP_LORA_MODEL.md`、`README_CLIP_SVD_EFFORT_MODEL.md`、`evaluation/results/metrics/r7_macro_paired.json`。

---

## 0. 结论先行

- **最终 FKD = FF++ + Sowaiba**（20,751 条合并标注，源级剔除 20 个 FF++ 测试源），
  同一份标注、同一套源级划分训练两个检索骨干，各建一套同源 FAISS 库：
  **`ffpp_sowaiba_clip_lora`（winner）** 与 **`ffpp_sowaiba_effort`（对照）**。
- **R7 三方对照 winner：CLIP-LoRA**——Macro(5) Acc **0.7221** / Video AUC **0.8659**，两项都最高；
  SVD-Effort 在 CDF-v1、CDF-v2 的 Acc 与 FF++ 的 Video AUC 略优（详见 §4）。
- 原计划的 **DF40 增量 FKD 已按 2026-12-25 新要求换成 Sowaiba**；旧 DF40 标注与审计仅留档、弃用。
- 交 P3 的 winner 权重与 FKD **同源**：`CLIP-LoRA adapter`（+ 合并权重）与 `ffpp_sowaiba_clip_lora` 库出自同一次训练。

---

## 1. 数据与标注

| 文件 | 条数 | 说明 |
|---|---:|---|
| `annotations_all.json` | 17,231 | FF++ 全量标注（含测试源） |
| `annotations_build.json` | 16,751 | FF++ 建库标注（测试源已剔除，含专家 annotation） |
| `annotations_sowaiba.json` | 4,000（2,000 对） | Sowaiba01/Deepfake：2,000 real + 2,000 fake，fake 双图 FS prompt、real REAL prompt，`qwen3-vl-plus` 生成 |
| **`annotations_ffpp_sowaiba.json`** | **20,751** | **最终合并标注**：FF++ 16,751（原样保留）+ Sowaiba 4,000（增量，no-balance） |
| `annotations_train_ffpp_sowaiba.json` | 20,751 | 训练版（与合并版同） |

**审计**（`annotations/audit_ffpp_sowaiba/audit.json`，由 `deepfake_RAG/fkd/audit_labels.py` 产出）：

| 项 | 读数 |
|---|---:|
| 总数 | 20,751 |
| FF++ | 16,751（real 8,376 / fake 8,375；699 源） |
| Sowaiba | 4,000（real 2,000 / fake 2,000；2,000 源） |
| `cross_split_sources` | 空（0） |
| `duplicate_image_paths` | 空（0） |
| `label_vs_is_real_mismatch` | 0 |
| `ffpp_test_source_overlap` | 空（0） |
| `external_test_source_overlap` | 空（0） |

标签分布（20,751）：FF-real 8,376；FF-FS 2,096；FF-DF 2,094；FF-NT 2,097；FF-F2F 2,088；
Sowaiba-real 2,000；Sowaiba-fake 2,000。

> 已弃用的 DF40 留档：`annotations_df40.json`（2,000 条，8 方法 × 250，单图 prompt）与
> `annotations_ffpp_df40.json`（16,752）；`annotations/README.md` 已注明「DF40 被 Sowaiba 替换（按新要求）」。

---

## 2. 两套检索骨干（同数据、同源划分）

| | CLIP-LoRA（winner） | SVD-Effort（对照） |
|---|---|---|
| 底座 | `openai/clip-vit-large-patch14`（ViT-L/14，224×224，1024 维） | 同左 |
| 方法 | PEFT LoRA：r=16，α=32，dropout 0.05，作用于 vision encoder 的 `q/k/v/out_proj` | vision encoder `self_attn` 线性层做 SVD，保留 top-1023 主成分冻结，只训练 rank-1 残差 + 1024→2 分类头（约 198,754 可训练参数） |
| 权重 | `adapter_model.safetensors`（13 MB）+ `adapter_config.json`；合并权重 `models/clip/clip_lora_ffpp_sowaiba_merged/`（1.6 GB，sha256 `e2bf2543…c44130`，**未上传 HF**：hf-mirror 在 ~900 MB 处限速卡住） | `ckpt_ffpp_sowaiba.pth`（873 KB，state_dict，由 `deepfake_RAG/effort_detector.py` 的 `EffortDetector` 加载） |
| 特征 | LoRA 后 vision encoder 输出 1024 维，L2 归一化 | vision `pooler_output`，1024 维，L2 归一化 |
| 训练数据 | `annotations_ffpp_sowaiba.json`（20,751） | 同左（同一份） |
| HF 私有仓库 | `Surko2609/VRAG-DFD-CLIP-LoRA-ffpp-sowaiba-20261225`（adapter + 知识库 + 代码 + 结果） | `Surko2609/VRAG-DFD-CLIP-SVD-Effort-ffpp-sowaiba-20261225` |

---

## 3. 两套 FKD（同源、等规模）

| 库 | 向量数 | 维度 | 索引 | 特征来源 | 状态 |
|---|---:|---:|---|---|---|
| **`ffpp_sowaiba_clip_lora`** | 20,751 | 1024 | FAISS `IndexFlatIP` | CLIP-LoRA | **winner，交 P3** |
| **`ffpp_sowaiba_effort`** | 20,751 | 1024 | FAISS `IndexFlatIP` | SVD-Effort | 对照 |
| `ffpp_effort` | 16,751 | 1024 | — | 旧 SVD-Effort 基线 | 旧基线（无 manifest） |
| `ffpp_clip` | 16,751 | 1024 | — | 历史 CLIP 库 | 历史参考，不交 P3 |

每个新库含：`faiss_index.bin`（82 MB）、`metadata.pkl`（29 MB）、`metadata_readable.json`（32 MB）、`manifest.json`、`stats.json`。
向量文件不进 Git（约 492 MB）；获取方式见 `PROGRESS.md` §3.5，或用 `deepfake_RAG/build_db.py` 以对应权重 + 图片/标注重建。
**同源约束**：`manifest.checkpoint == P3 用的 model_path`；本轮 winner 的 adapter 与该库出自同一次 CLIP-LoRA 训练。

---

## 4. R7 三方检索对照（每集 480 帧，k=5，无 reranker）

协议：`scripts_run/retrieval_eval.py` 逐 query 复算；Acc / FAKE·REAL 召回 = top-5 邻居 real/fake 多数票；
frame AUC = 相似度加权 fake 投票分数；video AUC = 同 `video_id` 分数均值。外部集标签名不同，
`exact-label precision@k / mAP` 为 0（不适用），故外部集以 label_acc@k / Acc / 召回 / AUC 为准。

### FF++（20 源 / 480 帧）

| 配置 | Acc | FAKE 召回 | REAL 召回 | 帧 AUC | 视频 AUC |
|---|---:|---:|---:|---:|---:|
| 旧 ffpp_effort | 0.7625 | 0.7375 | 0.7875 | 0.8202 | 0.9400 |
| 新 sowaiba-effort | 0.8375 | 0.9333 | 0.7417 | 0.8773 | 0.9825 |
| **新 sowaiba-clip_lora** | **0.8562** | 0.9208 | 0.7917 | **0.8929** | 0.9800 |

### CDF-v1（480 帧）

| 配置 | Acc | FAKE 召回 | REAL 召回 | 帧 AUC | 视频 AUC |
|---|---:|---:|---:|---:|---:|
| 旧 ffpp_effort | 0.7125 | 0.8875 | 0.5375 | 0.8385 | 0.8969 |
| **新 sowaiba-effort** | **0.7354** | 0.8875 | 0.5833 | 0.7720 | **0.9164** |
| 新 sowaiba-clip_lora | 0.7083 | 0.8458 | 0.5708 | 0.7464 | 0.9077 |

### CDF-v2（480 帧）

| 配置 | Acc | FAKE 召回 | REAL 召回 | 帧 AUC | 视频 AUC |
|---|---:|---:|---:|---:|---:|
| 旧 ffpp_effort | 0.6042 | 0.6792 | 0.5292 | 0.6733 | 0.6826 |
| **新 sowaiba-effort** | **0.6438** | 0.4833 | 0.8042 | **0.6832** | **0.6933** |
| 新 sowaiba-clip_lora | 0.6375 | 0.4292 | 0.8458 | 0.6619 | 0.6640 |

### DFDC（480 帧）

| 配置 | Acc | FAKE 召回 | REAL 召回 | 帧 AUC | 视频 AUC |
|---|---:|---:|---:|---:|---:|
| 旧 ffpp_effort | 0.5021 | 0.9417 | 0.0625 | 0.5580 | 0.6076 |
| 新 sowaiba-effort | 0.6250 | 0.6000 | 0.6500 | 0.6590 | 0.7865 |
| **新 sowaiba-clip_lora** | **0.6604** | 0.4542 | 0.8667 | **0.6919** | **0.8819** |

### WDF（480 帧）

| 配置 | Acc | FAKE 召回 | REAL 召回 | 帧 AUC | 视频 AUC |
|---|---:|---:|---:|---:|---:|
| 旧 ffpp_effort | 0.6646 | 0.7708 | 0.5583 | 0.7217 | 0.7739 |
| 新 sowaiba-effort | 0.7312 | 0.5125 | 0.9500 | 0.7705 | 0.8848 |
| **新 sowaiba-clip_lora** | **0.7479** | 0.6292 | 0.8667 | **0.8080** | **0.8957** |

### 宏平均

| 配置 | Macro(5) Acc | FAKE 召回 | REAL 召回 | 帧 AUC | 视频 AUC |
|---|---:|---:|---:|---:|---:|
| 旧 ffpp_effort | 0.6492 | 0.8033 | 0.4950 | 0.7223 | 0.7802 |
| 新 sowaiba-effort | 0.7146 | 0.6833 | 0.7458 | 0.7524 | 0.8527 |
| **新 sowaiba-clip_lora** | **0.7221** | 0.6558 | 0.7883 | 0.7602 | **0.8659** |

> 帧 AUC 的宏平均是本页按五集逐集数值算的算术平均（原报告只给逐集值）；
> 其余宏平均取自 `R7_RETRIEVAL_COMPARISON.md` / 两份模型 README。

**winner 选择与显著性（如实）**：取 Macro Acc 与 Macro Video AUC 双高者 → **CLIP-LoRA**。
但两者差距不大：`r7_macro_paired.json` 的配对差 `clip − effort` = **+1.32 pt**，
95% CI **[−1.42, +4.16] pt**，`p_clip_gt_effort = 0.813`——**点估计领先，但置信区间跨 0**，
不能声称「显著优于 Effort」；SVD-Effort 在 CDF-v1/v2 Acc 与 FF++ 视频 AUC 上略优。
选 CLIP-LoRA 是因为它同时拿下 Macro Acc 与 Macro Video AUC，且 FF++/DFDC/WDF 三集 Acc 最高。

---

## 5. 验收清单（对照 `docs/分工二-知识库与数据.md` §5）

| 验收项 | 结果 |
|---|---|
| DF40 6–8 方法约 4,000 条 | **已按新要求改为 Sowaiba**（4,000 条：2,000 real + 2,000 fake）；DF40 留档弃用 |
| fake 有专家标注，real 来源正确 | FF++：建库标注含专家 annotation；Sowaiba：**指南驱动、`qwen3-vl-plus` 生成**（双图 FS prompt / REAL prompt）——无人工复核记录，按「模型生成标注」如实记录 |
| `source_id` 唯一；与测试源交集 0 | ✅ 审计：`cross_split_sources` 0、`ffpp_test_source_overlap` 0、`external_test_source_overlap` 0 |
| 合并标注路径可解析 | ✅ `annotations_ffpp_sowaiba.json`（审计见 §1） |
| CLIP-LoRA 与 Effort 同数据 / 同源划分 | ✅ 两者同用 `annotations_ffpp_sowaiba.json` |
| 两套 FKD 可加载、manifest 完整 | ✅ 两库各含 `manifest.json`（20,751 向量，`IndexFlatIP`）；见 §3 |
| `FKD_REPORT.md` 含三方对照、winner 明确 | ✅ 本文件 |
| 交 P3 的权重与 FKD 同源 | ✅ winner = CLIP-LoRA；adapter 与该库同一次训练；`manifest.checkpoint` 约束保留 |

---

## 6. 交付物与获取

| 交付物 | 位置（仓库内） | 大文件位置 |
|---|---|---|
| 合并标注 + 审计 | `annotations/`（README 与审计 JSON） | `annotations_ffpp_sowaiba.json` 约 180 MB 在本地 `D:/VRAG-LLM-DFD/annotations/`（受许可限制，不入 Git） |
| 两套骨干 | 报告 `README_CLIP_LORA_MODEL.md`、`README_CLIP_SVD_EFFORT_MODEL.md` | HF 私有仓库（见 §2）；合并 CLIP-LoRA 权重仅本地 |
| 两套 FKD | `knowledge_base/README.md` | 本地 `D:/VRAG-LLM-DFD/knowledge_base/` / 云端 `/root/autodl-tmp/r5_work/knowledge_base/` / 两 HF 私有仓库（约 492 MB） |
| R7 报告与指标 | `evaluation/results/reports/R7_RETRIEVAL_COMPARISON.md`、`evaluation/results/metrics/r7_*.json` | — |
| 构建/评估脚本 | `deepfake_RAG/fkd/{build_fkd,audit_labels,download_external}.py`、`deepfake_RAG/build_db.py`、`scripts_run/retrieval_eval.py` | — |

---

## 7. 已知限制与未做（如实）

1. **FFIW 未获取**（官方授权未获取）；外部评估只覆盖 CDF-v1、CDF-v2、DFDC、WDF 四集。
2. **外部四集是镜像/派生采样**，每集 480 帧，不是官方完整测试协议；FF++ 只有 20 个测试源，CI 较宽。
3. 外部集标签名与 FF++ 不同 → 外部集 `exact-label precision@k / mAP` 不适用（为 0），只看 Acc/召回/AUC。
4. **winner 差距不显著**：配对差 95% CI 跨 0（§4）；「winner」是按点估计与 Macro 双指标的选择，不是统计显著更优。
5. **Sowaiba 标注是模型生成**（`qwen3-vl-plus`），没有人工复核记录；FF++ 建库标注才有专家 annotation。
6. **DF40 已被 Sowaiba 替换**（2026-12-25 新要求），旧 DF40 相关文件仅留档。
7. FKD 里 **541/2,000 条外部 F-CoT 的检索证据与真标签冲突**（27.1%）——属 F-CoT 数据侧跟进项，不在本报告范围。
8. 合并后的 CLIP-LoRA 权重（1.6 GB）**未上传 HF**（限速），需用 adapter 加载或本地合并。
9. 本页所有数字均为仓库既有材料的汇总与复算，未新跑任何实验。

---

## 8. 索引（一句话）

- 标注/审计 → `annotations/README.md`、`annotations/audit_ffpp_sowaiba/audit.json`
- 两骨干 → `evaluation/results/reports/README_CLIP_LORA_MODEL.md`、`README_CLIP_SVD_EFFORT_MODEL.md`
- 三方对照 → `evaluation/results/reports/R7_RETRIEVAL_COMPARISON.md`、`evaluation/results/metrics/r7_detailed_metrics.json`、`r7_macro_paired.json`
- 账本 → `PROGRESS.md` §1.2
