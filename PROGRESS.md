# VRAG-DFD 已完成工作进度与资产说明

> 更新时间：2027-01-02
> 说明：本文件以本地目录 `D:/VRAG-LLM-DFD` 为准，汇总四个分工已完成的工作、关键指标、产物位置、未上传大文件的获取方法以及当前进行中的任务。代码与文档进入 Git；大体积图片、模型权重、知识库索引、原始标注等资产不入 Git，但都保存在本地、云端或私有 HuggingFace 仓库中，下文给出获取方式。

---

## 0. 项目当前主线

- 基座：**Qwen3.5-2B**（`Qwen/Qwen3.5-2B`）
- 任务：基于检索增强的多模态深度伪造检测（RAG + F-CoT + 视觉短问答）
- 阶段：
  1. **Stage1**：FF++ 视觉短问答 SFT → 外部四集域适配
  2. **Stage2**：RAG 三段式 F-CoT SFT（Qwen3-VL-Plus 自生成 F-CoT 数据）
  3. **Stage3**：RFT 拒绝采样微调（首选）；GRPO 单卡对照（unseen 4,817）已完成但无显著提升

---

## 1. 四个分工已完成的工作

### 1.1 分工一：P1 训练与推理（Model & Inference）

#### A. Qwen2.5-VL-3B 早期复现（已完成，旧版基线）

- Stage1 v2 3 epoch（FF++ cap8 1:1）：FF++ 短问答 Acc 0.933 / Video AUC 0.980；
- Stage2 v2 pilot（Effort 报告，2,558 条 1:1）：FF++ 480 帧 RAG Acc 0.796 / FAKE 0.929 / REAL 0.663 / Frame AUC 0.839 / Video AUC 0.974；短问答 Acc 0.860 / Video AUC 0.973；
- Stage3 RFT（旧 3B，CLIP 报告）：RAG CLIP Acc 0.679 / Video AUC 0.778；Effort Acc 0.808 / Video AUC 0.934；短问答 Acc 0.931 / Video AUC 0.998；GRPO 试跑 400 步无效，已弃用并改 RFT；
- 结果汇总见 `evaluation/results/reports/EXPERIMENT_SUMMARY.md`、`README_ARTIFACTS.md`。

#### B. Qwen3.5-2B Stage1 系列（已完成）

| 版本 | 训练配置 | 用时 | Macro(5) Acc | Macro(5) Frame AUC | Macro(5) Video AUC |
|---|---|---:|---:|---:|---:|
| Stage1 cap8_bal（3 epoch） | 8,464 条 1:1，lr 5e-5 | 6h15m | 0.6658 | 0.7306 | 0.7380 |
| Stage1 full85k+aug 1:1（1 epoch） | 33,840 条，Albumentations 增强 | 4h38m | 0.6750 | 0.7378 | 0.7658 |
| Stage1 full85k+aug+裁块续训（1 epoch） | 33,840 条，50% 裁块视角，lr 2e-5 | 4h43m | 0.6887 | 0.7660 | 0.7864 |
| Stage1 外部 1000 对微调 1 epoch | 外部 2,000 张 shortQA | - | 0.7921 | 0.8738 | 0.9142 |
| **Stage1 外部 1000 对微调 5 epoch** | 外部 2,000 张 shortQA，lr 1e-5 | 52m47s | **0.8313** | **0.9061** | **0.9364** |

Stage1 外部 5 epoch 分集（short-QA，完整 480 帧）：

| 测试集 | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---:|---:|---:|---:|---:|
| FF++ | 0.9354 | 0.8875 | 0.9833 | 0.9881 | 0.9881 |
| CDF-v1 | 0.8771 | 0.9167 | 0.8375 | 0.9359 | 0.9610 |
| CDF-v2 | 0.8667 | 0.8292 | 0.9042 | 0.9406 | 0.9452 |
| DFDC | 0.7625 | 0.9125 | 0.6125 | 0.8694 | 0.9531 |
| WDF | 0.7146 | 0.5667 | 0.8625 | 0.7964 | 0.8348 |

#### C. Stage2 RAG F-CoT（已完成）

1. **Stage2 CLIP-LoRA 报告版**（2026-12-27）：用 CLIP-LoRA top-5 重新生成 FF++ RAG 报告训练 Stage2 pilot（2,558 条）与全量（10,880 条，2 epoch）；报告见 `README_STAGE2_CLIPLORA_QWEN35_PILOT_MODEL.md`、`README_STAGE2_CLIPLORA_QWEN35_FULL_MODEL.md`。
2. **Stage2 mixed（Qwen3-VL-Plus 自生成 F-CoT + 短问答回放）**：17,376 条混合数据，2 epoch（17,376 步），用时 7h17m；完整 480 帧 × 5 集 RAG 评估：

| 测试集 | Acc | Frame AUC | Video AUC |
|---|---:|---:|---:|
| FF++ | 0.9292 | 0.9659 | 0.9856 |
| CDF-v1 | 0.7958 | 0.8336 | 0.9435 |
| CDF-v2 | 0.7458 | 0.8776 | 0.8866 |
| DFDC | 0.6438 | 0.6588 | 0.7969 |
| WDF | 0.7396 | 0.7826 | 0.8609 |
| **Macro(5)** | **0.7708** | **0.8237** | **0.8947** |
| **Macro(外部4)** | **0.7312** | **0.7882** | **0.8720** |

3. **Stage2 ext5（外部四集 F-CoT 继续微调 5 epoch）**：从 Stage2 mixed checkpoint-17376 初始化，用外部四集 F-CoT 2,000 条训练 5 epoch（5,000 步），lr 1e-5，bs1×GA2，freeze ViT，用时 **1h57m40s**（1.41 s/it）；完整 480 帧 × 5 集 RAG 评估（max_tokens=2048，解析失败 0）：

| 测试集 | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---:|---:|---:|---:|---:|
| FF++ | 0.9458 | 0.9125 | 0.9792 | 0.9764 | 0.9825 |
| CDF-v1 | 0.8896 | 0.8875 | 0.8917 | 0.9112 | 0.9720 |
| CDF-v2 | 0.7917 | 0.6375 | 0.9458 | 0.8863 | 0.8886 |
| DFDC | 0.6667 | 0.8792 | 0.4542 | 0.6771 | 0.8819 |
| WDF | 0.7250 | 0.6583 | 0.7917 | 0.7399 | 0.8022 |
| **Macro(5)** | **0.8038** | - | - | **0.8382** | **0.9054** |
| **Macro(外部4)** | **0.7682** | - | - | **0.8036** | **0.8862** |

- 相比 Stage2 mixed：Macro Acc +3.3 pt、Frame AUC +1.45 pt、Video AUC +1.07 pt；外部 4 集 Acc +3.7 pt
- 报告：`README_STAGE2_MIXED_QWEN3VLPLUS_FCOT_MODEL.md`、`README_STAGE2_EXT5_QWEN35_MODEL.md`
- 指标：`evaluation/results/metrics/qwen35_stage2_mixed_fcot_metrics.json`、`qwen35_stage2_ext5_fcot_metrics.json`

#### D. Stage3 旧 RFT 与新 RFT（进行中）

- 旧 Stage3 RFT（Qwen3.5-2B + CLIP-LoRA 报告，2026-12-28）：2,560 prompt × N=4 采样 → 2,606 条 RFT CoT + 2,560 短问答 = 5,166 条，1 epoch 2h27m；FF++ Frame AUC 0.9638，但冲突样本批判性拒绝未改善；报告 `README_STAGE3_RFT_CLIPLORA_QWEN35_MODEL.md`、`STAGE3_CONFLICT_ANALYSIS.md`。
- **新 Stage3 RFT 验证（2026-12-29 已完成）**：从 Stage2 ext5 初始化，1,500 prompts（FF++ 1,000 + 外部四集 500，750 REAL / 750 FAKE，含冲突样本 312 条）× N=4 采样（6,000 候选，约 38 分钟）→ 过滤（三段闭合 + verdict 判对 + 无循环，冲突样本 ×2）；1,477/1,500 prompts 有效，有效候选 5,757，过滤后 RFT CoT 1,477 条（冲突加权后 1,774 条）；混合 SFT 共 **8,054 条**（RFT 1,774 + 外部 F-CoT 锚定 2,000 + FF++ F-CoT 锚定 1,000 + 外部短问答回放 2,000 + FF++ 短问答回放 1,280；REAL 4,021 / FAKE 4,033），1 epoch（4,027 步），lr 1e-5，bs1×GA2，用时 **1h38m47s**（1.47 s/it）；
  - 完整 480 帧 × 5 集 RAG 评估（max_tokens=2048，解析失败 0）：

| 测试集 | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---:|---:|---:|---:|---:|
| FF++ | 0.9479 | 0.9375 | 0.9583 | 0.9720 | 0.9888 |
| CDF-v1 | 0.8729 | 0.8583 | 0.8875 | 0.9055 | 0.9741 |
| CDF-v2 | 0.8042 | 0.6583 | 0.9500 | 0.9026 | 0.9010 |
| DFDC | 0.7042 | 0.8958 | 0.5125 | 0.7091 | 0.9427 |
| WDF | 0.7104 | 0.6042 | 0.8167 | 0.7641 | 0.8304 |
| **Macro(5)** | **0.8079** | - | - | **0.8507** | **0.9274** |
| **Macro(外部4)** | **0.7729** | - | - | **0.8203** | **0.9121** |

  - 相比 Stage2 ext5：Macro Acc +0.41 pt、Frame AUC +1.25 pt、Video AUC **+2.20 pt**；外部 4 集 Acc +0.47 pt、Frame AUC +1.67 pt、Video AUC **+2.59 pt**；DFDC 提升最大（Acc 0.6667→0.7042，Video AUC 0.8819→0.9427）；CDF-v1 Acc 下降 1.67 pt；FF++ Frame AUC 微降 0.44 pt
  - 报告：`evaluation/results/reports/README_STAGE3_RFT_FCOT_QWEN35_MODEL.md`；指标：`evaluation/results/metrics/qwen35_stage3_rft_fcot_metrics.json`、`qwen35_stage3_rft_build_stats.json`；HF 私有模型：`Surko2609/VRAG-DFD-Stage3-RFT-FCoT-Qwen3.5-2B-20261229`
  - **短问答回放评估（无 RAG，full480×5，vLLM + teacher-forcing P(Fake)）**：Macro Acc **0.8400** / Frame AUC **0.9213** / Video AUC **0.9471**；外部 4 集 **0.8119 / 0.9036 / 0.9357**；分集：FF++ 0.9521/0.9920/0.9925、CDF-v1 0.9021/0.9647/0.9779、CDF-v2 0.8562/0.9509/0.9510、DFDC 0.7958/0.9087/0.9792、WDF 0.6937/0.7900/0.8348；全面略高于 Stage1 5ep 短问答（0.8313/0.9061/0.9364），无视觉能力坍缩
  - **冲突子集统计（full480×5，可判冲突 666 / 非冲突 1,734）**：Stage2 ext5 冲突 Acc 0.6276、盲从错误多数票率 0.3724；Stage3 RFT 冲突 Acc **0.6307**、盲从率 **0.3693**；非冲突 Acc 0.8714→**0.8760**；冲突拒绝仅微弱改善（+0.31 pt），DFDC 冲突 Acc +3.69 pt、WDF -2.50 pt、CDF-v1 -2.14 pt，仍需后续 DPO/冲突加权改进
  - 指标：短问答 `qwen35_stage3_rft_shortqa_metrics.json`；冲突子集 `qwen35_stage3_rft_conflict_subset_stats.json`（报告见同名 txt）
- **DPO 对照（2026-12-29，失败，不采用）**：从 Stage2 ext5 初始化，用 6,000 条 RFT 候选构造 1,774 对偏好数据（自然偏好 106 prompts：157 wrong-verdict + 9 坏格式；synthetic verdict-flip 1,608 对；冲突 ×2 共 594 对）；`swift rlhf --rlhf_type dpo`，beta 0.1，lr 1e-5，bs1×GA2，1 epoch 887 步，52m41s，train_loss 0.1232；短问答基本保持（Macro Acc 0.8367 / Frame 0.9146 / Video 0.9323），但 **RAG F-CoT 生成严重退化**：2,400 条中 1,639 条解析失败（循环重复 `Fusion, Reasoning, and Decision>` 直到 token 上限），RAG Macro Acc 0.5063 / Frame AUC 0.2488 / Video AUC 0.2134。报告：`evaluation/results/reports/README_STAGE3_DPO_CONTROL.md`；指标：`qwen35_stage3_dpo_rag_metrics.json`、`qwen35_stage3_dpo_shortqa_metrics.json`、`qwen35_stage3_dpo_vs_rft_conflict_stats.txt`、`qwen35_stage3_dpo_build_stats.json`。后续若重试 DPO：仅自然偏好 + `rpo_alpha` SFT 锚定 + 更低 lr/higher beta。
- **Stage3 Full RFT（全量 8,679 prompts，2026-12-30，完成但不替换最佳模型）**：以 Stage3 RFT checkpoint-4027 为生成器/初始化；8,679 prompts × N=4 = 34,716 候选（采样约 3h20m），8,613/8,679 prompts 有效（99.24%），有效候选 33,759；冲突样本 1,037 条 ×2；平衡 REAL 过采样到 7,083（2.8×）→ RFT 14,166 条 + 短问答回放 3,280 = **17,446 条**（REAL/FAKE 各 8,723）；1 epoch 8,723 步，3h32m23s（1.46 s/it）。评估：RAG Macro Acc **0.8037** / Frame AUC **0.8475** / Video AUC **0.9202**（低于 Stage3 RFT 的 0.8079/0.8507/0.9274，约 -0.42/-0.32/-0.72 pt）；短问答 Macro Acc **0.8437** / Frame AUC **0.9256** / Video AUC **0.9478**（略高于 Stage3 RFT 的 0.8400/0.9213/0.9471）；冲突子集 Acc 0.6231 / 盲从率 0.3769（Stage3 RFT 0.6307/0.3693，略退步）；解析失败 0。报告：`evaluation/results/reports/README_STAGE3_FULL_RFT_QWEN35_MODEL.md`；指标：`qwen35_stage3_full_rft_*.json/txt`、`qwen35_stage3_full_vs_rft_conflict_stats.txt`；HF：`Surko2609/VRAG-DFD-Stage3-Full-RFT-FCoT-Qwen3.5-2B-20261230`。**当前最佳 RAG 仍为 Stage3 RFT**。
- **Stage3 RFT + GRPO 对照（unseen 4,817 prompts，2027-01-02 完成，不替换最佳模型）**：以 Stage3 RFT checkpoint-4027 初始化，在未见数据构建的 4,817 条 F-CoT RAG prompt 上使用原始 `final_meta_reward + multi_format` 奖励做 GRPO；LoRA r128/α256，N=4，temp 1.0，max_completion 1024，max_length 4608，beta 0.001，lr 1e-6，bs1×GA4，1 epoch 4,817 步，**13h40m49s**（10.22 s/it），train_loss 0.002969，最终 checkpoint-4817。评估：RAG Macro Acc **0.8067** / Frame AUC **0.8469** / Video AUC **0.9226**；短问答 Macro Acc **0.8404** / Frame AUC **0.9209** / Video AUC **0.9479**；对比 Stage3 Full RFT（RAG 0.8037/0.8475/0.9202，短问答 0.8437/0.9256/0.9478）基本持平（RAG Acc +0.30 pt、Frame AUC -0.06 pt、Video AUC +0.24 pt；短问答 Acc -0.33 pt）；冲突子集 Acc 0.6261 / 盲从率 0.3739（Stage3 RFT 0.6307/0.3693），无显著改善。报告：`evaluation/results/reports/README_STAGE3_RFT_GRPO_UNSEEN4817_QWEN35_MODEL.md`；指标：`qwen35_stage3_rft_grpo_unseen_*.json/txt`；HF：`Surko2609/VRAG-DFD-Stage3-RFT-GRPO-Unseen4817-Qwen3.5-2B-20270102`。
- 脚本见 `scripts_run/qwen35/`。

#### E. P1 模型权重（HuggingFace 私有仓库）

- `Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-ext1000-ft-5ep-20261228`（Stage1 5ep）
- `Surko2609/VRAG-DFD-Stage2-Mixed-FCoT-Qwen3.5-2B-20261229`
- `Surko2609/VRAG-DFD-Stage2-Ext5-FCoT-Qwen3.5-2B-20261229`
- 更早版本：`VRAG-DFD-Stage1-Qwen3.5-2B-lora-20261225`、`VRAG-DFD-Stage1-Qwen3.5-2B-full85k-aug-bal-20261226`、`VRAG-DFD-Stage1-Qwen3.5-2B-full85k-aug-bal-crop-20261226`、`VRAG-DFD-Stage2-CLIP-LoRA-Qwen3.5-2B-pilot-20261227`、`VRAG-DFD-Stage2-CLIP-LoRA-Qwen3.5-2B-full-20261227`、`VRAG-DFD-Stage3-CLIP-LoRA-Qwen3.5-2B-RFT-20261228` 等；
- 早期 3B 版本：`VRAG-DFD-Stage2v2-pilot-3B-*`、`VRAG-DFD-RFT-3B-*`。

---

### 1.2 分工二：P2 知识库与数据（Knowledge Base & Data）

#### A. 数据准备与划分（已完成）

- FF++ 建库标注 `annotations/annotations_build.json`：16,751 条 / 699 源（8,376 real + 8,375 fake）；
- FF++ 全量标注 `annotations/annotations_all.json`：17,231 条（含测试源）；
- FF++ 480 帧测试集（100 源 / 20 视频，源级与训练不重叠）：`data/test.json`、`data/test_frames/`、`data/test_frames/manifest.csv`；
- FF++ cap8 训练包（图片 + datasets + 脚本）已打包为 HF 数据集 `Surko2609/VRAG-DFD-FFpp-cap8-20261209`（18.13GB）；
- 外部四集数据：
  - 测试集 480 帧 × 4（CDF-v1、CDF-v2、DFDC、WDF）输入与 manifest：`data/external/manifests/{cdf_v1,cdf_v2,dfdc,wdf}_test_manifest.csv`、云端 `/root/autodl-tmp/r5_work/compare_inputs_full480/`；
  - 外部训练集 1,000 对（2,000 张，1,000 REAL / 1,000 FAKE，全部排除测试视频）：CDF-v1 500 视频、CDF-v2 500 视频、DFDC 250 视频、WDF 97 视频；云端 `/root/autodl-tmp/external_train/`（含 `stage1_external_1000pairs.jsonl` 与 4 个数据集图片目录）；本地备份 `D:/vrag_tmp/ext_train_for_local.tar` 与 `D:/vrag_tmp/fcot_stage_ext/`；HF 私有数据集 `Surko2609/VRAG-DFD-External4-20261229`（含训练/测试图片 tar、manifests、shortQA/F-CoT JSONL、480 帧评估输入）；
  - FF++ + Sowaiba 合并标注：`annotations/annotations_ffpp_sowaiba.json`（20,751 条，源级剔除 20 个 FF++ 测试源）及相关审计；
  - DF40 相关标注/审计目录已生成（`annotations/annotations_ffpp_df40.json` 等），最终检索库采用 FF++ + Sowaiba。
- 数据工具：`deepfake_RAG/fkd/download_external.py`、`build_fkd.py`、`audit_labels.py`、`utils/data/*`。

#### B. 检索骨干与知识库（已完成）

| 知识库 | 向量数 | 维度 | 说明 |
|---|---:|---:|---|
| `knowledge_base/ffpp_effort` | 16,751 | 1024 | 旧 SVD-Effort 基线库（无 manifest） |
| `knowledge_base/ffpp_clip` | - | 1024 | 历史 CLIP 库（仅作参考） |
| `knowledge_base/ffpp_sowaiba_clip_lora` | 20,751 | 1024 | FF++ + Sowaiba，CLIP-LoRA 特征，`IndexFlatIP` |
| `knowledge_base/ffpp_sowaiba_effort` | 20,751 | 1024 | FF++ + Sowaiba，SVD-Effort 特征 |

- CLIP-LoRA 模型：底座 `openai/clip-vit-large-patch14`，PEFT LoRA r=16/α=32 作用 vision encoder；adapter 13MB，合并权重 1.6GB（本地 `models/clip/clip_lora_ffpp_sowaiba_merged/`）；HF 私有仓库 `Surko2609/VRAG-DFD-CLIP-LoRA-ffpp-sowaiba-20261225`（含 adapter + 知识库 + 代码 + 结果）；
- SVD-Effort 模型：`ckpt_ffpp_sowaiba.pth`（873KB，1024 维 pooler 特征）；HF 私有仓库 `Surko2609/VRAG-DFD-CLIP-SVD-Effort-ffpp-sowaiba-20261225`；
- 旧 `ffpp_effort` / `ffpp_clip` 知识库备份：HF 私有数据集 `Surko2609/VRAG-DFD-KnowledgeBase-ffpp-old-20261229`；
- 报告：`README_CLIP_LORA_MODEL.md`、`README_CLIP_SVD_EFFORT_MODEL.md`、`R7_RETRIEVAL_COMPARISON.md`。

#### C. Qwen3-VL-Plus 自生成 F-CoT 数据（已完成）

- 生成模型：`qwen3-vl-plus`（DashScope API，temperature 0.2，max_tokens 1800）；
- 输入 8,719 张唯一图（FF++ 6,719 + 外部四集 2,000），生成 8,679 条有效样本：
  - FF++ 去重：6,679 条（1,271 REAL / 5,408 FAKE）
  - FF++ 1:1 平衡：10,816 条（5,408 REAL / 5,408 FAKE）
  - 外部四集：2,000 条（CDF-v1 / CDF-v2 / DFDC / WDF 各 500；1,000 REAL / 1,000 FAKE）
- 40 张 FF++ 图片被内容审核拒绝（`failed_ids.txt`）；外部 2,000 条中 541 条（27.1%）检索多数票与真标签冲突，生成答案要求显式识别并拒绝检索噪声；
- 审计：三段标签缺失 0、verdict 异常 0、角色异常 0、本机图片缺失 0；Token 19,480,792 / 7,018,385，估算费用 ¥89.66；
- 数据说明：`data/fcot_qwen35_plus/README.md`；生成脚本：`data/fcot_qwen35_plus/generation/`；HF 私有数据集：`Surko2609/VRAG-DFD-Stage2-FCoT-Qwen3-VL-Plus-20261228`。
- **2026-12-29 补充（P2）**：全量冲突审计（`generation/audit_conflict.py` → `conflict_registry.jsonl` / `conflict_audit.json`，报告 `evaluation/results/reports/FCOT_CONFLICT_REPORT.md`）：**FF++ 也有 541 个唯一 id 冲突（8.10%）**，与外部 541 合计 **1,082 / 8,676（12.47%）**；原来 FF++ 的 `retrieval_conflict` 字段是 null。Stage2 mixed 的 F-CoT 部分 12,816 行里 1,207 行是冲突样本（FF++ balanced 666 + 外部 541）。3 条不可判（`ff_5942/ff_5474/ff_2944`）。

#### D. Stage2 训练与评估数据集（已完成）

- Stage2 CLIP-LoRA 报告版 FF++ 数据（6,719 / 2,558 / 10,880）：HF 数据集 `Surko2609/VRAG-DFD-Stage2-CLIP-LoRA-20261226`；
- Stage2 mixed 17,376 条 = 新 F-CoT FF++ 1:1 10,816 + 新 F-CoT 外部 2,000 + FF++ 短问答回放 2,560 + 外部短问答回放 2,000（REAL 8,688 / FAKE 8,688）；
- Stage2 ext5 训练数据 = 外部四集 F-CoT 2,000 条；
- 完整 480 帧 × 5 集 RAG 评估输入：FF++ 480 RAG 输入 + 外部四集各 480（CLIP-LoRA top-5），共 2,400 条，云端 `/root/autodl-tmp/r5_work/test_eval_rag_full480_*.jsonl`。

---

### 1.3 分工三：P3 检索与重排序（Retrieval & Reranking）

#### A. 检索系统与评估工具（已完成）

- `deepfake_RAG/multimodal_rag.py`：FeatureExtractor（CLIP / SVD-Effort）+ FAISS `IndexFlatIP` 检索；
- `deepfake_RAG/retrieval_detector.py`、`retrieval_only.py`：纯检索 top-k 投票基线；
- `scripts_run/retrieval_eval.py`：检索 harness，支持 precision@k / label_acc@k / mAP / 分组 / top50 / 特征缓存 / 自适应 k；
- `deepfake_RAG/reranker.py`：LightGBM reranker 训练与打分（top-50 → top-k，含消融）；
- 自适应 k 配置：`deepfake_RAG/adaptive_k_v1.json`（支持 similarity_threshold / elbow / entropy / rerank_threshold）。

#### B. R7 三方检索对照（已完成，480 帧/集，k=5，无 reranker）

| 测试集 | 旧 ffpp_effort Acc / Video AUC | 新 sowaiba-effort Acc / Video AUC | 新 sowaiba-clip_lora Acc / Video AUC |
|---|---:|---:|---:|
| FF++ | 0.7625 / 0.9400 | 0.8375 / 0.9825 | **0.8562 / 0.9800** |
| CDF-v1 | 0.7125 / 0.8969 | **0.7354 / 0.9164** | 0.7083 / 0.9077 |
| CDF-v2 | 0.6042 / 0.6826 | **0.6438 / 0.6933** | 0.6375 / 0.6640 |
| DFDC | 0.5021 / 0.6076 | 0.6250 / 0.7865 | **0.6604 / 0.8819** |
| WDF | 0.6646 / 0.7739 | 0.7312 / 0.8848 | **0.7479 / 0.8957** |
| **Macro(5)** | 0.6492 / 0.7802 | 0.7146 / 0.8527 | **0.7221 / 0.8659** |

- 最终 winner：CLIP-LoRA（Macro Acc 0.7221 / Video AUC 0.8659）；SVD-Effort 在 CDF-v1/v2 与 FF++ 视频 AUC 略优；
- 报告：`evaluation/results/reports/R7_RETRIEVAL_COMPARISON.md`、`docs/RETRIEVAL_REPORT.md`、`docs/RETRIEVAL_EVAL_METHOD.md`；详细指标：`evaluation/results/metrics/r7_detailed_metrics.json`、`r7_macro_paired.json`。

#### D. 重排/自适应 top-k 接入下游 RAG 评估（2026-12-30 已完成）

- 方案：Stage3 RFT（当前最佳 RAG 模型）下游评估，FF++ 使用 rr-v1 重排 top50 + 自适应 elbow top-k（min 3 / max 6）；外部四集因 rr-v1 检索侧负迁移，只用相似度顺序 + 自适应 elbow top-k；与基线 CLIP-LoRA top-5 对比（full480×5，vLLM max_tokens=2048 + teacher-forcing rescore，解析失败 0）。
- 检索侧：FF++ rr-v1 使 precision@5 exact 0.6200→0.7503、binary 0.8508→0.8812、label_acc 0.8562→0.8812（平均 k 3.63）；外部四集 rr-v1 使 label_acc 0.7221→0.7083（负迁移），自适应 top-k 保持 0.7217 且平均 k 5.0→3.46（约 -31%）。
- 下游：基线 → 接入后 Macro Acc 0.8079→**0.8150**（+0.71 pt），Frame AUC 0.8507→0.8465（-0.42 pt），Video AUC 0.9274→0.9181（-0.93 pt）；外部 4 集 Acc 0.7729→**0.7791**（+0.62 pt），Frame 0.8203→0.8128，Video 0.9121→0.8998；FF++ 三项均升（Acc 0.9479→0.9583，Frame AUC 0.9720→0.9813，Video AUC 0.9888→0.9913）；DFDC Acc -0.84 pt、Video AUC -6.42 pt，是外部 Video AUC 下降主因；WDF Acc +2.08 pt。
- 结论：FF++ 可启用 rr-v1+自适应 top-k；外部不建议 rr-v1；自适应 top-k 约省 31% 参考数量且 Acc 略升，但 DFDC Video AUC 下降；当前整体 AUC 基线仍以 Stage3 RFT + 固定 top-5 为准，集成方案作为精度优先/减 token 变体。
- **只 rerank 不 adaptive 补充（2026-12-30）**：五集全部用 rr-v1 重排 top-50 取固定 top-5；RAG Macro Acc 0.8092（+0.13 pt）、Frame AUC **0.8610（+1.03 pt）**、Video AUC 0.9200（-0.74 pt）；外部 4 集 0.7719 / 0.8312（+1.09 pt Frame）/ 0.9024；DFDC 提升最大（Acc +1.46 pt、Frame AUC +5.88 pt），但 CDF-v1/v2 Acc 略降。三组对比：Frame AUC 最优=只 rerank（0.8610）；Acc 最优=rr+自适应（0.8150）；Video AUC 最优=基线固定 top-5（0.9274）。报告与指标：`README_RERANK_ADAPTIVE_DOWNSTREAM_EVAL.md`、`qwen35_stage3_rft_rronly_*`。报告：`evaluation/results/reports/README_RERANK_ADAPTIVE_DOWNSTREAM_EVAL.md`；指标：`qwen35_stage3_rft_rr_metrics.json`、`qwen35_stage3_rft_rr_eval_summary.txt`、`qwen35_stage3_rft_rr_plan_summary.json`。

#### C. 重排序前后对比（Reranker rr-v1 与自适应 top-k，已完成）

**重排序前后对比（FF++ 480 帧 / 20 源，按源留出 OOF 重打分）**

| 指标 | 重排前（top-5） | 重排后（OOF group5 / LOSO） | 变化 |
|---|---:|---:|---:|
| precision@5 (exact label) | 0.6200 | **0.6921 / 0.6900** | **+7.2 / +7.0 pt** |
| precision@5 (real/fake) | 0.8508 | **0.8679 / 0.8650** | **+1.7 / +1.4 pt** |
| label_acc@5（多数票） | 0.8562 | **0.8688 / 0.8646** | **+1.3 / +0.8 pt** |

- 模型：LightGBM reranker（30 维特征，n_estimators=100，lr=0.05，num_leaves=7），验证集 AP **0.9613** / AUC **0.9356**；
- 消融（val AP）：full 0.9613 > label-only 0.7858 > similarity-only 0.6643；
- 模型对比（GroupKFold 5 折 exact / binary / label_acc）：旧 6 特征+logistic 0.6538 / 0.8379 / 0.8354；30 特征+logistic ~0.709 / 0.854 / 0.854；30 特征+HGB 0.6538 / 0.8550 / 0.8583；**LightGBM 0.6921 / 0.8679 / 0.8688**；
- 自适应 top-k（elbow，min_k=3 / max_k=6）：平均 k 从 5.00 降到 **3.63（−27.4%）**，precision@k exact 0.6200→0.6286、binary 0.8508→0.8540、label_acc@k 0.8562→0.8583（留出来源 240：平均 k 3.70，exact 0.6789 vs 固定 k=5 的 0.6758）；
- 产物：`deepfake_RAG/rr-v1/{model.pkl, meta.json, oof_eval.json}`、`configs/reranker_rr-v1.json`、`deepfake_RAG/adaptive_k_v1.json`、`deepfake_RAG/results/eval-ffpp-sowaiba-clip_lora/top50_rr.jsonl`（含 `similarity`、`rerank_score`、`rank_before`、`rank_after`）；
- 报告：`docs/RETRIEVAL_REPORT.md` 第 2–3 节、`scripts_run/reranker_eval.py`；
- **限制（如实说明）**：检索侧 rr-v1 与自适应 k 主要覆盖 FF++ 480 帧（20 源）；外部四集（CDF-v1/v2、DFDC、WDF）只做了 R7 检索对照，未接入 rr-v1（外部标签为二值 real/fake，exact-label 目标不直接迁移）。**下游 MLLM RAG 评估已接入 rerank_score / adaptive k（2026-12-30）**：FF++ 用 rr-v1+自适应 top-k、外部用自适应 top-k，Macro Acc 0.8079→0.8150、Frame AUC 0.8507→0.8465、Video AUC 0.9274→0.9181；详见 §1.3 D 与 `README_RERANK_ADAPTIVE_DOWNSTREAM_EVAL.md`。

---

### 1.4 分工四：P4 评估与投毒实验（Evaluation & Poisoning）

#### A. 统一评估协议与指标工具（已完成）

- RAG 四段式评估：`scripts_run/eval.py`（vLLM 生成 + `<verdict>` 解析）、`scripts_run/reparse_rag_text.py`（严格解析、LOOP 处理）；
- 短问答评估：`scripts_run/eval_stage1.py`（生成 + P(Fake) logprob）、`eval_qwen35_shortqa.py`；
- Best-of-N：`scripts_run/best_of_n_eval.py`；
- 指标：`scripts_run/metrics_ext.py`（Acc / FAKE·REAL 召回 / 帧·视频 AUC / EER / AP / bootstrap CI）、`utils/get_metric.py`；
- 新流程：`vllm_eval_rag.py` + `rescore_rag_pfake.py` + `compute_*_metrics.py`（vLLM 生成后 teacher-forcing 在 `<verdict>` 位置重算 P(Fake)，解决生成 logprob 不可得/解析失败问题；max_tokens=2048 补跑截断样本，最终解析失败 0）。

#### B. 已完成的评估结果（摘要）

- 旧 3B 阶段（FF++ 480 帧为主）：Stage1 v2 短问答 0.933 / Video AUC 0.980；Stage2 v2 pilot Effort RAG 0.796 / 0.974；RFT Effort RAG 0.808 / 0.934；短问答 0.931 / 0.998；详见 `EXPERIMENT_SUMMARY.md`；
- Qwen3.5-2B Stage1 全系列 5 集 × 480 帧评估（cap8、full85k、裁块、外部 1ep/5ep）：报告 `STAGE1_QWEN35_RESULTS.md`、`README_STAGE1_QWEN35_*`；
- Stage2 CLIP-LoRA pilot/full、旧 Stage3 RFT 完整评估与冲突样本分析：`README_STAGE2_CLIPLORA_QWEN35_*`、`README_STAGE3_RFT_CLIPLORA_QWEN35_MODEL.md`、`STAGE3_CONFLICT_ANALYSIS.md`；
- Stage2 mixed 与 Stage2 ext5 完整 480 帧 × 5 集 RAG 评估（指标见 1.1 C 节）：`README_STAGE2_MIXED_QWEN3VLPLUS_FCOT_MODEL.md`、`README_STAGE2_EXT5_QWEN35_MODEL.md`；
- **外部可解释检测器基线对照（2027-01-01，仅检测 AUC/Acc，不评估解释文本）**：M2F2-Det / KFD (LVLM-DFD) / χ²-DFD (X2-DFD) 在项目现有五集 480 帧上统一 224 人脸裁剪评估；Macro(5) Frame/Video AUC：M2F2 0.7263/0.7506、KFD 0.8085/0.8466、X2 0.8232/0.8609；Macro Acc：M2F2 0.6529、KFD 0.7242、X2 0.6221（X2 分数强烈偏向 FAKE，0.5 阈值 Acc 低但 AUC 最高）。注意：未严格复现 DeepfakeBench 人脸对齐/关键点裁剪，M2F2 官方 detector-only EfficientNet-B4 权重未验证；结果只能作为同裁剪图下的相对对照。报告：`README_BASELINES_M2F2_KFD_X2_5SETS.md`；指标：`baseline_{m2f2,kfd,x2}_5sets_metrics.json/txt`、`baseline_m2f2_stage1_densenet_5sets_metrics.json/txt`；逐样本分数：`evaluation/results/preds/baselines_m2f2_kfd_x2_20270101/`。
- 评估产物：`evaluation/results/metrics/`（JSON/TXT）、`evaluation/results/eval/`（预测 JSONL）、`evaluation/results/preds/`（基线逐样本分数）、`evaluation/results/reports/`（报告）。

#### C. 未完成/待补项（如实记录）

- 投毒实验：**已完成 poison-v1（2027-01-02）**。使用 `knowledge_base/ffpp_sowaiba_clip_lora` + FF++ 480 查询，覆盖语料标签翻转（0.1%/0.5%/1%/5%，双向，3 seeds）、证据翻转（20%–100% top-k）、查询扰动（JPEG/模糊/噪声，160 平衡子集）三类攻击与 none/threshold/consistency 防御，共 189 组汇总 + tau=0.5 阈值补充。报告：`evaluation/results/reports/POISON_REPORT.md`；结果：`poisoning/results/poison-v1/`。
- 忠实度评估：**faith-v1 LLM-as-a-Judge（修正输入后）已完成 + 引用约束 mitigation 试验完成（2027-01-02）**：160 条分层样本（按实际 GRPO 输入 5 条 Reference 重建，FF++ 21 / CDF-v1 31 / CDF-v2 29 / DFDC 39 / WDF 40）；Codex GPT-6 两轮独立 judge A/B 各 160 条、0 错误；A/B 平均二次加权 κ=0.5566；Judge A/B 均值：visual 3.419/3.400、rag_citation 4.631/4.581、conflict_handling 3.994/4.056、verdict_consistency 3.231/3.875、hallucination 2.700/3.219。此前误用 rerank 输入包（3/6 条 Reference）的旧 judge 分数已作废并移除。快速 mitigation（严格引用 prompt 重生成；客观审计错误 similarity 14.38%→9.38%、条数声称 7.50%→5.63%）经 LLM judge 复评无稳定提升（Judge A 多数 +0.03~+0.04，Judge B rag -0.094/verdict -0.131/halluc -0.144）。短板为 hallucination 与 verdict_consistency；口径为 LLM-as-a-Judge，非人工双标。结果：`evaluation/results/faithfulness/faith-v1/`、`llm_judge/`、`llm_judge_mitigation/`、`mitigation/`。
- 新 Stage3 RFT 的冲突样本专项统计已完成（见上文 1.1 D 节）。

---

## 2. 关键阶段结果总览

| 模型/阶段 | 协议 | FF++ Acc / Frame / Video | 外部 4 集 Acc / Frame / Video |
|---|---|---:|---:|
| Stage1 Qwen3.5 外部 5ep | short-QA，无 RAG | 0.9354 / 0.9881 / 0.9881 | 0.8052 / 0.8856 / 0.9235 |
| Stage2 mixed | RAG F-CoT（CLIP-LoRA top-5） | 0.9292 / 0.9659 / 0.9856 | 0.7312 / 0.7882 / 0.8720 |
| Stage2 ext5 | RAG F-CoT（CLIP-LoRA top-5） | 0.9458 / 0.9764 / 0.9825 | 0.7682 / 0.8036 / 0.8862 |
| **Stage3 RFT** | RAG F-CoT（CLIP-LoRA top-5） | **0.9479 / 0.9720 / 0.9888** | **0.7729 / 0.8203 / 0.9121** |
| **Stage3 RFT** | Macro(5) | - | **0.8079 / 0.8507 / 0.9274** |
| Stage3 Full RFT | RAG F-CoT（CLIP-LoRA top-5） | 0.9458 / 0.9665 / 0.9938 | 0.7682 / 0.8177 / 0.9018 |
| Stage3 Full RFT | Macro(5) | - | 0.8037 / 0.8475 / 0.9202 |
| Stage3 RFT + GRPO (unseen 4,817) | RAG F-CoT（CLIP-LoRA top-5） | 0.9521 / 0.9794 / 0.9906 | 0.7703 / 0.8137 / 0.9056 |
| Stage3 RFT + GRPO (unseen 4,817) | Macro(5) | - | 0.8067 / 0.8469 / 0.9226 |

（Stage2 mixed Macro(5)：0.7708 / 0.8237 / 0.8947；Stage2 ext5 相比 mixed：Macro Acc +3.3 pt、Frame AUC +1.45 pt、Video AUC +1.07 pt；Stage3 RFT 相比 Stage2 ext5：Macro Acc +0.41 pt、Frame AUC +1.25 pt、Video AUC +2.20 pt；Full RFT 与 GRPO 均未超过 Stage3 RFT。）

---

## 3. 未上传的大文件及获取方法

GitHub 仓库只包含代码、文档、报告、指标和小型元数据（共约 44MB）。以下大文件通过 `.gitignore` 排除，获取方式如下。

### 3.1 F-CoT 三份 JSONL（约 224MB）

- 本地：`D:/VRAG-LLM-DFD/data/fcot_qwen35_plus/`
  - `fcot_qwen35_plus_ffpp_unique.jsonl`（6,679 条，76MB）
  - `fcot_qwen35_plus_ffpp_balanced.jsonl`（10,816 条，122MB）
  - `fcot_qwen35_plus_ext2000.jsonl`（2,000 条，25MB）
- HF 私有数据集：`Surko2609/VRAG-DFD-Stage2-FCoT-Qwen3-VL-Plus-20261228`

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_TOKEN=<你的 HuggingFace Token>
hf download Surko2609/VRAG-DFD-Stage2-FCoT-Qwen3-VL-Plus-20261228 \
  --repo-type dataset --local-dir data/fcot_qwen35_plus --token $HF_TOKEN
```

### 3.2 FF++ 图片与 cap8 训练包（约 11GB 本地 / 18.13GB HF）

- 本地：`D:/VRAG-LLM-DFD/data/images/`（17,231 张 FF++ 帧），`data/test_frames/`（480 测试帧）
- 云端：`/root/autodl-tmp/VRAG-DFD-train/images/`（已含 480 测试帧、2,560 RFT 基础帧、6,536 张 F-CoT 补抽帧）
- HF 私有数据集：`Surko2609/VRAG-DFD-FFpp-cap8-20261209`（`images_parts/*.tar` + `datasets_and_scripts.tar`，18.13GB）

```bash
hf download Surko2609/VRAG-DFD-FFpp-cap8-20261209 \
  --repo-type dataset --local-dir /root/autodl-tmp/VRAG-DFD-train --token $HF_TOKEN
cd /root/autodl-tmp/VRAG-DFD-train
for f in images_parts/*.tar; do tar xf "$f"; done
tar xf datasets_and_scripts.tar
```

> FF++ 原数据受官方许可约束，不得公开分发；若 HF 不可用，需要从 FaceForensics++ 官方申请/本地备份拷贝。完整 FF++ 原始 zip 也可按 `deepfake_RAG/fkd` 与云端抽取脚本重建。

### 3.3 外部四集数据（CDF-v1 / CDF-v2 / DFDC / WDF）

- **HF 私有数据集（已补传）：`Surko2609/VRAG-DFD-External4-20261229`**
  - `train_images.tar`（2,000 张训练图，108MB）：CDF-v1 500 视频、CDF-v2 500 视频、DFDC 250 视频、WDF 97 视频；1,000 REAL + 1,000 FAKE
  - `test_frames.tar`（1,920 张测试帧，106MB）：4 集 × 480 帧
  - `manifests/{cdf_v1,cdf_v2,dfdc,wdf}_test_manifest.csv`（来源、license、URL、sha256）
  - `jsonl/stage1_external_1000pairs.jsonl`（2,000 条 shortQA，相对路径）
  - `jsonl/fcot_qwen35_plus_ext2000.jsonl`（2,000 条 F-CoT，相对路径）
  - `jsonl/ext_fcot_prompts_2000.jsonl`（2,000 条原始 RAG prompt，含 refs/冲突信息）
  - `eval_inputs/compare_inputs_full480/*.jsonl`（4×480 基础评估输入）
  - `eval_inputs/test_eval_rag_full480_*.jsonl`（4×480 RAG 评估输入，CLIP-LoRA top-5）

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_TOKEN=<你的 HuggingFace Token>
hf download Surko2609/VRAG-DFD-External4-20261229 \
  --repo-type dataset --local-dir data/external_hf --token $HF_TOKEN
cd data/external_hf
mkdir -p train_images test_frames
tar xf train_images.tar -C train_images
tar xf test_frames.tar -C test_frames
# JSONL 中 images 已为相对路径：train_images/... 或 test_frames/...
```

- 本地：`D:/VRAG-LLM-DFD/data/external/`（测试 frames + manifests）；外部训练集图片备份在 `D:/vrag_tmp/ext_train_for_local.tar`（约 134MB）与 `D:/vrag_tmp/fcot_stage_ext/`（2,000 张图片 + prompts）；
- 云端：`/root/autodl-tmp/external_train/`（`stage1_external_1000pairs.jsonl` + `cdf_v1/cdf_v2/dfdc/wdf` 图片目录），以及 `/root/autodl-tmp/r5_work/compare_inputs_full480/`（外部 480 测试输入）和 `test_eval_rag_full480_*.jsonl`；
- 测试集 manifest：`data/external/manifests/{cdf_v1,cdf_v2,dfdc,wdf}_test_manifest.csv`；
- 从原始来源重建：按 `docs/data-acquisition.md`、`deepfake_RAG/fkd/download_external.py` 与 manifests 重新下载/切帧；外部数据集许可证需遵守各自官方条款（research-only，私有仓库不公开再分发）。

### 3.4 模型权重（约 11GB 本地；HF 私有仓库）

- 本地：`D:/VRAG-LLM-DFD/models/`
  - Qwen2.5-VL-3B-Instruct（约 7.1GB）
  - CLIP ViT-L/14 与 CLIP-LoRA 合并权重（各 1.6GB）
  - `models/clip/ckpt_best.pth`、`models/clip/ckpt_ffpp_sowaiba.pth` 等小权重
- Qwen3.5-2B 基座：云端 `/root/autodl-tmp/models/Qwen3.5-2B`；重新获取从 ModelScope / HF `Qwen/Qwen3.5-2B`；
- 训练 adapter（713MB/个）在 HuggingFace 私有模型仓库，按需下载：

```bash
# 示例：下载 Stage2 ext5 adapter
hf download Surko2609/VRAG-DFD-Stage2-Ext5-FCoT-Qwen3.5-2B-20261229 \
  --local-dir models/stage2_ext5_adapter --token $HF_TOKEN
```

其余模型仓库：
- `Surko2609/VRAG-DFD-Stage2-Mixed-FCoT-Qwen3.5-2B-20261229`
- `Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-ext1000-ft-5ep-20261228`
- `Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-ext1000-ft-20261228`
- `Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-full85k-aug-bal-crop-20261226`
- `Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-full85k-aug-bal-20261226`
- `Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-lora-20261225`
- `Surko2609/VRAG-DFD-Stage2-CLIP-LoRA-Qwen3.5-2B-full-20261227`
- `Surko2609/VRAG-DFD-Stage2-CLIP-LoRA-Qwen3.5-2B-pilot-20261227`
- `Surko2609/VRAG-DFD-Stage3-CLIP-LoRA-Qwen3.5-2B-RFT-20261228`
- `Surko2609/VRAG-DFD-Stage3-RFT-FCoT-Qwen3.5-2B-20261229`（新 Stage3 RFT 验证版）
- `Surko2609/VRAG-DFD-Stage3-Full-RFT-FCoT-Qwen3.5-2B-20261230`（Stage3 Full RFT）
- `Surko2609/VRAG-DFD-Stage3-RFT-GRPO-Unseen4817-Qwen3.5-2B-20270102`（Stage3 RFT+GRPO 对照）
- `Surko2609/VRAG-DFD-CLIP-LoRA-ffpp-sowaiba-20261225`
- `Surko2609/VRAG-DFD-CLIP-SVD-Effort-ffpp-sowaiba-20261225`

### 3.5 知识库索引（约 492MB，4 套均已上传 HF）

- 本地：`D:/VRAG-LLM-DFD/knowledge_base/`（`ffpp_effort`、`ffpp_clip`、`ffpp_sowaiba_clip_lora`、`ffpp_sowaiba_effort`，含 FAISS 索引、metadata、manifest）；
- 云端：`/root/autodl-tmp/r5_work/knowledge_base/`；
- **HF 私有仓库（完整覆盖 4 套）**：
  - `ffpp_sowaiba_clip_lora`（当前 winner，20,751 向量）→ `Surko2609/VRAG-DFD-CLIP-LoRA-ffpp-sowaiba-20261225` 的 `knowledge_base/`
  - `ffpp_sowaiba_effort`（20,751 向量）→ `Surko2609/VRAG-DFD-CLIP-SVD-Effort-ffpp-sowaiba-20261225` 的 `knowledge_base/`
  - `ffpp_effort`（旧 FF++ 16,751 向量）与 `ffpp_clip`（旧 FF++ 16,751 向量）→ `Surko2609/VRAG-DFD-KnowledgeBase-ffpp-old-20261229`（`ffpp_effort/`、`ffpp_clip/` 各自含 faiss_index.bin、metadata.pkl、metadata_readable.json、stats.json）
- 也可用 `deepfake_RAG/build_db.py` 从对应模型 + 图片/标注重建。

```bash
# 旧 FF++ 两套知识库
hf download Surko2609/VRAG-DFD-KnowledgeBase-ffpp-old-20261229 \
  --repo-type dataset --local-dir knowledge_base_hf --token $HF_TOKEN
# 新 FF+++Sowaiba 两套：随对应 CLIP-LoRA / SVD-Effort 模型仓库下载（含 knowledge_base/）
```

### 3.6 原始标注与检索中间结果

- `annotations/*.json`（约 180MB）：本地 `D:/VRAG-LLM-DFD/annotations/`；由 `annotations/README.md` 及 `deepfake_RAG/fkd/` 脚本生成/整理；受 FF++/外部数据许可限制，不公开分发。
- `deepfake_RAG/results/eval-*/`（约 237MB top50 等检索中间结果）：本地；如需重跑可用 `scripts_run/retrieval_eval.py` 按 `docs/RETRIEVAL_EVAL_METHOD.md` 重建；汇总指标已在 `evaluation/results/metrics/r7_*.json`。
- `handoff/*.zip`、`demo/uploads/`：本地临时打包/上传样例，不入 Git；可用 `tools/package_roles.py` / `handoff/make_assets.py` 重新生成。
- 云端训练日志与 `/dev/shm` 下的临时输出不入 Git，模型最终权重以 HF 私有仓库和本地/云端持久副本为准。

> 说明：HuggingFace 私有仓库访问需要 `Surko2609` 账号的 Token（`HF_TOKEN`）；本仓库不保存任何 Token/密码。云端 `/root/autodl-tmp` 与 `/dev/shm` 路径需要对应 AutoDL 实例的 SSH 凭据（外部提供，不入库）。

---

## 4. 演示系统

- **Web 演示系统**：`demo/app.py`（Flask UI，默认 `http://127.0.0.1:7860`）
  - 本地检索：`demo/retrieval.py`，默认 winner 库 `knowledge_base/ffpp_sowaiba_clip_lora`（缺失时回退 `knowledge_base/ffpp_sowaiba_effort` + `ckpt_ffpp_sowaiba.pth`）
  - 云端推理：`demo/cloud_llm.py` 通过 SSH 启动云端 `demo/remote_worker.py`（JSONL over stdin/stdout，vLLM），当前演示默认模型为 `/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged`（Stage3 RFT+GRPO unseen 4,817 合并模型，软链接到 `/dev/shm/stage3_rft_grpo_unseen_merged`），旧基座 Qwen2.5-VL-3B-Instruct 可通过 `CLOUD_MODEL_PATH` 临时切回
  - 页面展示：预测 verdict、大模型原始三段式报告、top-k 检索证据（缩略图、相似度、标签、video_id、annotation）
  - 启动与配置：`demo/README.md`（需设置 `CLOUD_SSH_HOST/PORT/USER/PASS`、`CLOUD_MODEL_PATH`；首次访问加载 CLIP-LoRA，约 1–2 分钟启动 vLLM）
  - 当前演示系统模型已按最新要求切换为 `/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged`（Stage3 RFT+GRPO unseen 4,817 合并模型，软链接到 `/dev/shm/stage3_rft_grpo_unseen_merged`）；RAG Macro Acc 0.8067 / Frame AUC 0.8469 / Video AUC 0.9226；此前综合指标最优模型为 Stage3 RFT FoCT（Acc 0.8079 / Frame 0.8507 / Video 0.9274），Full RFT 与 GRPO 均未超过；`demo/ui_config.json` 已指向 GRPO 合并模型，检索保持 `knowledge_base/ffpp_sowaiba_clip_lora` 固定 top-5；云端 worker 使用 `/root/autodl-tmp/venv35/bin/python`，`demo/remote_worker.py` 已适配 Qwen3.5（AutoProcessor + enable_thinking=False）；SSH 地址已更新为当前云端实例（密码不入库）
- 说明：`deepfake_RAG/demo.py` 是 Phase 1 检索命令行工具（build-db / retrieve / detect / evaluate），不是 Web 演示系统。

## 5. 产物索引

| 类型 | 位置 |
|---|---|
| 总报告/摘要 | `evaluation/results/reports/FINAL_RESULTS_SUMMARY.md`、`EXPERIMENT_SUMMARY.md`（旧 3B 历史版）、`STAGE1_QWEN35_RESULTS.md` |
| Stage1 报告 | `evaluation/results/reports/README_STAGE1_QWEN35_*` |
| F-CoT 报告 | `evaluation/results/reports/README_FCOT_QWEN35PLUS.md`、`data/fcot_qwen35_plus/README.md` |
| Stage2 mixed 报告 | `evaluation/results/reports/README_STAGE2_MIXED_QWEN3VLPLUS_FCOT_MODEL.md` |
| Stage2 ext5 报告 | `evaluation/results/reports/README_STAGE2_EXT5_QWEN35_MODEL.md` |
| Stage3 RFT 报告 | `evaluation/results/reports/README_STAGE3_RFT_FCOT_QWEN35_MODEL.md` |
| Stage3 Full RFT 报告 | `evaluation/results/reports/README_STAGE3_FULL_RFT_QWEN35_MODEL.md` |
| Stage3 RFT+GRPO 报告 | `evaluation/results/reports/README_STAGE3_RFT_GRPO_UNSEEN4817_QWEN35_MODEL.md` |
| Stage3 DPO 对照报告 | `evaluation/results/reports/README_STAGE3_DPO_CONTROL.md` |
| 外部检测器基线对照报告 | `evaluation/results/reports/README_BASELINES_M2F2_KFD_X2_5SETS.md` |
| 实验用时汇总 | `evaluation/results/reports/EXPERIMENT_TIMING_SUMMARY.md` |
| 投毒实验报告 | `evaluation/results/reports/POISON_REPORT.md` |
| 忠实度评估报告 | `evaluation/results/faithfulness/faith-v1/report.md` |
| 检索报告 | `evaluation/results/reports/R7_RETRIEVAL_COMPARISON.md`、`docs/RETRIEVAL_REPORT.md` |
| 重排/自适应下游评估报告 | `evaluation/results/reports/README_RERANK_ADAPTIVE_DOWNSTREAM_EVAL.md` |
| 评估指标 | `evaluation/results/metrics/` |
| 评估预测 JSONL | `evaluation/results/eval/` |
| 阶段脚本 | `scripts_run/qwen35/`、`data/fcot_qwen35_plus/generation/` |
| 旧项目文档/分工 | `docs/`、`README.md` |

---

## 6. 当前进行中与下一步

1. **Stage3 RFT 验证已完成**（RAG Macro Acc 0.8079 / Frame AUC 0.8507 / Video AUC 0.9274；相比 Stage2 ext5 的 Video AUC +2.20 pt；短问答 Macro Acc 0.8400 / Frame AUC 0.9213 / Video AUC 0.9471，无视觉能力坍缩；冲突子集盲从率 0.3693，与 Stage2 ext5 的 0.3724 基本持平）。
2. DPO 对照失败（RAG 格式崩溃，见 `README_STAGE3_DPO_CONTROL.md`）；全量 RFT 已完成但未超过 Stage3 RFT（见 `README_STAGE3_FULL_RFT_QWEN35_MODEL.md`）；Stage3 RFT+GRPO（unseen 4,817）已完成，RAG Macro 0.8067/0.8469/0.9226，与 Full RFT 基本持平、未超过 Stage3 RFT（见 `README_STAGE3_RFT_GRPO_UNSEEN4817_QWEN35_MODEL.md`）；重排 rr-v1/自适应 top-k 已接入下游 RAG 评估（见 `README_RERANK_ADAPTIVE_DOWNSTREAM_EVAL.md`，Macro Acc +0.71 pt、Video AUC -0.93 pt，DFDC 明显下降）。当前最佳 RAG 模型仍为 Stage3 RFT；后续可做：按域配置 rerank/adaptive 策略、演示系统端到端验证。
3. 外部检测器基线对照（M2F2-Det / KFD / χ²-DFD）已完成并归档（`README_BASELINES_M2F2_KFD_X2_5SETS.md`）；该对照沿用项目现有裁剪图，未严格复现 DeepfakeBench 人脸对齐预处理，M2F2 官方 detector-only EfficientNet-B4 权重仍待验证。
4. P4 投毒实验已完成 poison-v1（报告 `POISON_REPORT.md`，结果 `poisoning/results/poison-v1/`）；忠实度 faith-v1 已完成修正输入后的 LLM-as-a-Judge（GPT-6，A/B 各 160、κ=0.5566；rag_citation 4.63/4.58，hallucination 2.70/3.22，verdict_consistency 3.23/3.88）及 citation-constrained mitigation 对比（无稳定提升）；报告 `evaluation/results/faithfulness/faith-v1/report.md`、`mitigation/report.md`。
