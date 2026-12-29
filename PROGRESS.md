# VRAG-DFD 已完成工作进度

> 更新时间：2026-12-29
> 说明：本文件汇总当前本地目录（以 D:/VRAG-LLM-DFD 为准）对应的已完成实验、产物路径、评估结果与待完成项。代码与文档进入 Git；大体积图片、模型权重、知识库索引等资产保留在本地/云端/HuggingFace，不进入 Git。

---

## 0. 项目当前主线

- 基座：**Qwen3.5-2B**（`Qwen/Qwen3.5-2B`）
- 任务：基于检索增强的多模态深度伪造检测（RAG + F-CoT + 视觉短问答）
- 阶段：
  1. **Phase 1 / Stage1**：FF++ 视觉短问答 SFT → 外部四集域适配
  2. **Stage2**：RAG 三段式 F-CoT SFT（使用 Qwen3-VL-Plus 自生成 F-CoT 数据）
  3. **Stage3**：RFT 拒绝采样微调（不使用 GRPO；单卡 GRPO 已验证无效）

---

## 1. 数据与检索基建（已完成）

| 内容 | 状态 | 位置 |
|---|---|---|
| FF++ c23 测试集 480 帧（100 视频，源级不重叠） | 已完成 | `data/test.json`、`data/test_frames/`（图片资产不传 Git） |
| FF++ 全量 / 训练标注 | 已完成 | `annotations/`（大 JSON 本地保存，不传 Git） |
| 外部四集 CDF-v1 / CDF-v2 / DFDC / WDF 测试 480 帧 | 已完成 | 云端 `/root/autodl-tmp/r5_work/compare_inputs_full480/` |
| CLIP-LoRA / SVD-Effort 特征与 FAISS 知识库 | 已完成 | `knowledge_base/`（大索引不传 Git）；HF 私有仓库有备份 |
| RAG top-5 报告生成（CLIP-LoRA，ffpp+sowaiba） | 已完成 | 训练/评估数据均用同一 CLIP-LoRA 知识库生成 |
| 检索评估与消融 | 已完成 | `evaluation/results/reports/R7_RETRIEVAL_COMPARISON.md` 等 |
| 外部四集训练集 1,000 对（2,000 图，已排除测试视频） | 已完成 | 云端 `/root/autodl-tmp/external_train/stage1_external_1000pairs.jsonl` |

---

## 2. Stage1：Qwen3.5-2B 视觉短问答（已完成）

### 2.1 关键版本与结果

| 版本 | 训练数据 | 用时 | Macro(5) Acc | Macro(5) Frame AUC | Macro(5) Video AUC | 外部 4 集 Acc / Frame / Video |
|---|---|---:|---:|---:|---:|---|
| Stage1 Qwen3.5-2B cap8_bal | 8,464 条 1:1，3 epoch | 6h15m | 0.6658 | 0.7306 | 0.7380 | - |
| Stage1 Qwen3.5-2B full85k+aug+裁块（续训） | 33,840 条 1:1，1 epoch | 4h42m | 0.6887 | 0.7660 | 0.7864 | - |
| Stage1 Qwen3.5-2B 外部 1000 对微调 1 epoch | 外部 2,000 张 shortQA | - | 0.7921 | 0.8738 | 0.9142 | 0.7516 / 0.8437 / 0.8937 |
| **Stage1 Qwen3.5-2B 外部 1000 对微调 5 epoch** | 外部 2,000 张 shortQA，5 epoch | 52m47s | **0.8313** | **0.9061** | **0.9364** | **0.8052 / 0.8856 / 0.9235** |

Stage1 5 epoch 分集结果（short-QA，完整 480 帧）：

| 测试集 | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---:|---:|---:|---:|---:|
| FF++ | 0.9354 | 0.8875 | 0.9833 | 0.9881 | 0.9881 |
| CDF-v1 | 0.8771 | 0.9167 | 0.8375 | 0.9359 | 0.9610 |
| CDF-v2 | 0.8667 | 0.8292 | 0.9042 | 0.9406 | 0.9452 |
| DFDC | 0.7625 | 0.9125 | 0.6125 | 0.8694 | 0.9531 |
| WDF | 0.7146 | 0.5667 | 0.8625 | 0.7964 | 0.8348 |

- 报告：`evaluation/results/reports/README_STAGE1_QWEN35_EXT1000PAIRS_FT_5EP_MODEL.md`
- 指标：`evaluation/results/metrics/qwen35_stage1_ext1000pairs_ft_5ep_metrics.json`
- 模型（私有 HF）：`Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-ext1000-ft-5ep-20261228`

---

## 3. Qwen3-VL-Plus 自生成 F-CoT 数据（已完成）

- 生成模型：阿里云百炼 `qwen3-vl-plus`
- 输入：8,719 张唯一图（FF++ 6,719 + 外部四集 2,000）
- 有效样本：**8,679 / 8,719**
  - FF++ 去重：6,679 条（1,271 REAL / 5,408 FAKE）
  - FF++ 1:1 平衡：**10,816 条**（5,408 REAL / 5,408 FAKE）
  - 外部四集：**2,000 条**（CDF-v1 / CDF-v2 / DFDC / WDF 各 500；1,000 REAL / 1,000 FAKE）
- 40 张 FF++ 图片被 DashScope 内容审核拒绝，记录在 `failed_ids.txt`
- 外部 2,000 条中 541 条（27.1%）检索多数票与真标签冲突；生成数据要求显式识别并拒绝检索噪声
- 审计：三段标签缺失 0、verdict 异常 0、角色异常 0、本机图片缺失 0
- Token：输入 19,480,792 / 输出 7,018,385；估算费用 ¥89.66
- 数据说明：`data/fcot_qwen35_plus/README.md`
  - 三份完整 JSONL 共 224MB 本地保存，因超过 GitHub 单文件/仓库建议大小未入 Git
  - 生成脚本：`data/fcot_qwen35_plus/generation/`
  - 生成清单：`data/fcot_qwen35_plus/generation_manifest.jsonl`
- 私有 HF 数据集：`Surko2609/VRAG-DFD-Stage2-FCoT-Qwen3-VL-Plus-20261228`

---

## 4. Stage2：混合 F-CoT SFT（已完成两个版本）

### 4.1 混合训练数据（17,376 条，1:1 平衡）

| 子集 | 条数 |
|---|---:|
| 新 F-CoT（FF++ 1:1 平衡） | 10,816 |
| 新 F-CoT（外部四集） | 2,000 |
| FF++ 短问答回放 | 2,560 |
| 外部四集短问答回放 | 2,000 |
| **合计** | **17,376（REAL 8,688 / FAKE 8,688）** |

### 4.2 Stage2 mixed（已完成）

- 初始化：Stage1 5ep 外部微调 adapter
- 数据：17,376 条混合数据，2 epoch（17,376 步），用时 **7h17m**
- 完整 480 帧 × 5 集 RAG F-CoT 评估（vLLM max_tokens=2048 + teacher-forcing 重算 P(Fake)，解析失败 0）：

| 测试集 | Acc | Frame AUC | Video AUC |
|---|---:|---:|---:|
| FF++ | 0.9292 | 0.9659 | 0.9856 |
| CDF-v1 | 0.7958 | 0.8336 | 0.9435 |
| CDF-v2 | 0.7458 | 0.8776 | 0.8866 |
| DFDC | 0.6438 | 0.6588 | 0.7969 |
| WDF | 0.7396 | 0.7826 | 0.8609 |
| **Macro(5)** | **0.7708** | **0.8237** | **0.8947** |
| **Macro(外部4)** | **0.7312** | **0.7882** | **0.8720** |

- 报告：`evaluation/results/reports/README_STAGE2_MIXED_QWEN3VLPLUS_FCOT_MODEL.md`
- 指标：`evaluation/results/metrics/qwen35_stage2_mixed_fcot_metrics.json`
- 私有 HF：`Surko2609/VRAG-DFD-Stage2-Mixed-FCoT-Qwen3.5-2B-20261229`

### 4.3 Stage2 ext5（外部四集单独继续微调 5 epoch，已完成）

- 初始化：Stage2 mixed checkpoint-17376
- 数据：外部四集 F-CoT 2,000 条，5 epoch（5,000 步），lr 1e-5，bs1×GA2，freeze ViT
- 用时：**1h57m40s**（1.41 s/it），最终 checkpoint-5000
- 完整 480 帧 × 5 集 RAG 评估（max_tokens=2048，解析失败 0）：

| 测试集 | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---:|---:|---:|---:|---:|
| FF++ | 0.9458 | 0.9125 | 0.9792 | 0.9764 | 0.9825 |
| CDF-v1 | 0.8896 | 0.8875 | 0.8917 | 0.9112 | 0.9720 |
| CDF-v2 | 0.7917 | 0.6375 | 0.9458 | 0.8863 | 0.8886 |
| DFDC | 0.6667 | 0.8792 | 0.4542 | 0.6771 | 0.8819 |
| WDF | 0.7250 | 0.6583 | 0.7917 | 0.7399 | 0.8022 |
| **Macro(5)** | **0.8038** | - | - | **0.8382** | **0.9054** |
| **Macro(外部4)** | **0.7682** | - | - | **0.8036** | **0.8862** |

- 相比 Stage2 mixed：Macro Acc +3.3 pt，Frame AUC +1.45 pt，Video AUC +1.07 pt；外部 4 集 Acc +3.7 pt
- 报告：`evaluation/results/reports/README_STAGE2_EXT5_QWEN35_MODEL.md`
- 指标：`evaluation/results/metrics/qwen35_stage2_ext5_fcot_metrics.json`
- 私有 HF：`Surko2609/VRAG-DFD-Stage2-Ext5-FCoT-Qwen3.5-2B-20261229`

---

## 5. Stage3：RFT 验证（进行中 / 结果待回填）

方案：不使用 GRPO；采用 RFT（Stage2 ext5 自采样 N=4 → 筛选正确且格式完整的 CoT → 混入锚定 F-CoT 与短问答回放做 1 epoch SFT）。

已准备并启动：

- Prompt 池：1,500 条（FF++ 1,000 + 外部四集 500；750 REAL / 750 FAKE；含冲突样本 312 条）
- 采样：vLLM N=4，temperature=0.8，top_p=0.95，max_tokens=1280（Stage2 ext5 merged）
- 过滤规则：三段标签完整闭合 + 唯一 `<verdict>` 且与真标签一致 + 无循环/退化；冲突样本 SFT 中重复 ×2
- 混合 SFT 计划：过滤 RFT CoT + 外部 F-CoT 锚定 2,000 + FF++ F-CoT 锚定 1,000 + 外部短问答回放 2,000 + FF++ 短问答回放 1,280
- 训练：1 epoch，lr 1e-5，bs1×GA2，从 Stage2 ext5 checkpoint-5000 初始化
- 评估：完整 480 帧 × 5 集 RAG（vLLM + teacher-forcing rescore）+ 短问答回放检查
- 当前状态：**已启动，完成结果待回填到本文件与评估报告**

相关脚本已放入 `scripts_run/qwen35/`（含 Stage2/Stage2 ext5/Stage3 RFT 训练与评估脚本、RFT 生成与过滤脚本）。

---

## 6. 产物索引

| 类型 | 位置 |
|---|---|
| 总报告/摘要 | `evaluation/results/reports/EXPERIMENT_SUMMARY.md`、`STAGE1_QWEN35_RESULTS.md` |
| Stage1 报告 | `evaluation/results/reports/README_STAGE1_QWEN35_*` |
| F-CoT 报告 | `evaluation/results/reports/README_FCOT_QWEN35PLUS.md` |
| Stage2 mixed 报告 | `evaluation/results/reports/README_STAGE2_MIXED_QWEN3VLPLUS_FCOT_MODEL.md` |
| Stage2 ext5 报告 | `evaluation/results/reports/README_STAGE2_EXT5_QWEN35_MODEL.md` |
| 指标 JSON/TXT | `evaluation/results/metrics/` |
| 评估预测 | `evaluation/results/eval/`（大文件/旧结果按需保留） |
| 新训练脚本 | `scripts_run/qwen35/` |
| F-CoT 数据说明 | `data/fcot_qwen35_plus/README.md` |
| 旧项目文档/分工 | `docs/`、`README.md` |

---

## 7. 大文件与外置资产说明

以下资产不在 Git 仓库内（避免超过 GitHub 单文件 100MB / 仓库容量限制），保存在本地或云端/HF：

- `models/`（Qwen2.5-VL-3B、CLIP、Qwen3.5-2B 等，约 11GB）
- `data/images/`、`data/external/`、`data/test_frames/`（约 11GB）
- `knowledge_base/`（FAISS 索引与元数据，约 492MB）
- `annotations/*.json`（原始标注，约 180MB）
- `data/fcot_qwen35_plus/*.jsonl`（F-CoT 三份数据，约 224MB；本地 + HF 私有）
- `deepfake_RAG/results/eval-*/`（top50 检索中间结果）
- `handoff/*.zip`、`demo/uploads/` 等临时/打包文件

私有 HF 仓库清单见各阶段报告与本文档第 3–4 节。
