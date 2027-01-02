# VRAG-LLM-DFD

> **最新进度（2027-01-02）**：四个分工均已有完整交付记录，详见 **[PROGRESS.md](PROGRESS.md)**：
> - **分工一（P1 训练/推理）**：Qwen3.5-2B Stage1 外部 5ep（shortQA Macro Acc 0.8313 / Frame AUC 0.9061 / Video AUC 0.9364）；Stage2 mixed（RAG Macro 0.7708 / 0.8237 / 0.8947）；Stage2 ext5（外部 F-CoT 5 epoch，RAG Macro Acc 0.8038 / Frame 0.8382 / Video 0.9054）；**Stage3 RFT 验证完成（RAG Macro Acc 0.8079 / Frame 0.8507 / Video 0.9274；短问答 Macro 0.8400 / 0.9213 / 0.9471；冲突子集盲从率 0.3693 vs Stage2 ext5 0.3724）**；DPO 对照失败（RAG 输出循环退化，1,639/2,400 解析失败，不采用，详见 `README_STAGE3_DPO_CONTROL.md`）；**Stage3 Full RFT（全量 8,679 prompts）完成：RAG Macro 0.8037 / 0.8475 / 0.9202 略低于 Stage3 RFT，短问答 0.8437/0.9256/0.9478 略高，当前最佳 RAG 仍为 Stage3 RFT**。
> - **分工二（P2 知识库与数据）**：FF++ + 外部四集（CDF-v1/v2/DFDC/WDF）数据划分与清单、FF+++Sowaiba 20,751 向量 CLIP-LoRA/SVD-Effort 知识库、Qwen3-VL-Plus 自生成 F-CoT 8,679 条有效（FF++ 平衡 10,816 + 外部 2,000）、Stage2 训练/评估数据。
> - **分工三（P3 检索与重排）**：RAG 检索系统与 R7 三方对照（CLIP-LoRA winner Macro Acc 0.7221 / Video AUC 0.8659）；**reranker rr-v1 重排前后对比（FF++ 480 帧，OOF）：precision@5 exact 0.6200 → 0.6921（+7.2 pt），binary 0.8508 → 0.8679，label_acc@5 0.8562 → 0.8688；自适应 top-k 平均 k 5.00 → 3.63（−27.4%）且精度不降**；**下游接入评估（Stage3 RFT）：FF++ 用 rr-v1+自适应 top-k、外部用自适应 top-k，Macro Acc 0.8079→0.8150（+0.71 pt），Frame AUC 0.8507→0.8465，Video AUC 0.9274→0.9181（DFDC Video AUC 下降 6.42 pt）；FF++ 三项提升，外部仅建议自适应 k 不建议 rr-v1**；详见 `docs/RETRIEVAL_REPORT.md`、`evaluation/results/reports/README_RERANK_ADAPTIVE_DOWNSTREAM_EVAL.md`。
> - **分工四（P4 评估与投毒）**：统一评估协议与完整 480 帧 × 5 集评估、teacher-forcing P(Fake) rescore、冲突样本分析；**外部基线对照（M2F2-Det / KFD / χ²-DFD）与用时汇总已归档**；**投毒实验 poison-v1 已完成**（语料标签翻转、证据翻转、JPEG/模糊/噪声查询扰动，none/threshold/consistency 防御，报告 `evaluation/results/reports/POISON_REPORT.md`）；**忠实度 faith-v1 已完成 160 条分层样本与引用约束 mitigation 试验**；复核发现此前 LLM judge 输入包误用了 rerank 输入（部分只有 3/6 条 Reference）而非 GRPO 正式输入的 5 条，已作废旧 judge 分数并用正确输入重建 160 条包/批次；修正后基线与 mitigation 的 LLM judge 仍待 Codex 重跑（结果口径仍为 LLM-as-a-Judge，非人工双标）。详见 `evaluation/results/faithfulness/faith-v1/mitigation/report.md`。
>
> 新增 Qwen3.5 训练/评估脚本见 `scripts_run/qwen35/`。**最终结果总表已整理至 [evaluation/results/reports/FINAL_RESULTS_SUMMARY.md](evaluation/results/reports/FINAL_RESULTS_SUMMARY.md)**（检测主表、重排/自适应、外部基线、投毒、忠实度 LLM-as-a-Judge、用时与演示系统状态）。大体积模型权重、图片、知识库索引、原始标注与 F-CoT 数据 JSONL 不入 Git；**具体位置与下载/重建方法见 [PROGRESS.md](PROGRESS.md) 第 3 节**（本地目录、云端 `/root/autodl-tmp/`、私有 HuggingFace 仓库与重建脚本）。外部四集数据集已补传至私有 HF：`Surko2609/VRAG-DFD-External4-20261229`（训练/测试图片 tar、manifests、shortQA/F-CoT JSONL、480 帧评估输入）。

**演示系统**：Web 端为 `demo/app.py`（Flask UI + 本地 CLIP-LoRA 检索 + 云端 vLLM worker），详见 `demo/README.md` 与 `PROGRESS.md` 第 4 节；`deepfake_RAG/demo.py` 是 Phase 1 检索 CLI，不是 Web 演示系统。

按原项目 `abigcatcat/VRAG-DFD` 的目录布局组织：

```
VRAG-LLM-DFD/
├── annotations/              # FF++ 标注（all / build）
├── asset/                    # README/示例图
├── deepfake_RAG/             # Phase 1：FKD、特征、FAISS、检索、CLIP 训练
├── ms-swift/                 # 三段训练数据/脚本占位（实际用已安装 ms-swift）
├── scripts_run/              # 三段训练、评估、合并、prompt
├── utils/                    # 指标、数据处理、prompt、数据准备
├── data/                     # images/、test.json、external/（项目资产）
├── models/                   # qwen/、clip/（项目资产）
├── knowledge_base/           # ffpp_clip / ffpp_effort / future（FKD）
├── evaluation/results/       # 评估结果与报告
├── poisoning/                # 投毒实验
├── docs/                     # 项目文档/方案/交接
├── interfaces/               # P2/P3/P4 字段契约
├── configs/                  # reranker/adaptive-k/poison/run manifest 模板
├── tools/                    # 上传/打包/远程脚本
├── requirements.txt
└── .env.example
```

## Phase 1：Deepfake RAG

```bash
# 建库
python deepfake_RAG/demo.py build-db

# 检索
python deepfake_RAG/demo.py retrieve --retrieval data/test.json --k 5

# 纯检索投票
python deepfake_RAG/demo.py detect --weighting similarity --threshold 0.6

# 指标
python deepfake_RAG/demo.py evaluate \
  --input deepfake_RAG/results/detector_output.jsonl
```

| 文件 | 作用 |
|---|---|
| `deepfake_RAG/config.py` | 路径/检索骨干/top-k/阈值 |
| `deepfake_RAG/demo.py` | build-db / retrieve / detect / evaluate CLI |
| `deepfake_RAG/multimodal_rag.py` | FeatureExtractor + FAISS + RAGSystem |
| `deepfake_RAG/effort_detector.py` | SVD-CLIP EffortDetector（1024-d） |
| `deepfake_RAG/train_effort.py` / `train_clip_lora.py` | SVD-Effort / CLIP-LoRA 训练 |
| `deepfake_RAG/build_db.py` | 提特征 + 建 FAISS |
| `deepfake_RAG/retrieval_detector.py` / `retrieval_only.py` | 纯检索 top-k 投票 |
| `deepfake_RAG/reranker.py` | P3 reranker（占位） |

## Phase 2：MLLM 训练与评估

```bash
# 环境
bash scripts_run/setup_autodl.sh

# 三段训练
bash scripts_run/stage_1.sh
ADAPTER=/path/to/stage1/checkpoint bash scripts_run/stage_2.sh
# Stage3 用 docs/STAGE3_RFT_DPO_PLAN.md（RFT/DPO；GRPO 已弃用）

# 评估
python scripts_run/eval.py \
  --model_path /path/to/merged \
  --input_jsonl datasets/test_eval_effort.jsonl \
  --output_jsonl evaluation/results/eval/run.jsonl

python scripts_run/reparse_rag_text.py \
  evaluation/results/eval/run.jsonl \
  evaluation/results/eval/run_text.jsonl

python scripts_run/eval_stage1.py ...   # 短问答
```

训练数据在原项目 `ms-swift/datasets_jsons/`；本项目的对应文件在云端
`/root/autodl-tmp/VRAG-DFD-train/datasets/`（见 `ms-swift/datasets_jsons/README.md`）。

## 资产

| 资产 | 路径 |
|---|---|
| FF++ 建库标注（16,751） | `annotations/annotations_build.json` |
| FF++ 全量标注（17,231） | `annotations/annotations_all.json` |
| FF++ 480 测试 | `data/test.json`；帧在 `data/test_frames/` |
| FF++ 帧 | `data/images/` |
| Effort FKD | `knowledge_base/ffpp_effort/` |
| CLIP FKD（历史） | `knowledge_base/ffpp_clip/` |
| SVD-Effort 权重 | `models/clip/ckpt_best.pth` |
| 纯 CLIP 原模型 | `models/clip/clip-vit-large-patch14/` |
| Qwen 基座 | `models/qwen/Qwen2.5-VL-3B-Instruct/` |
| 主结果表 | `evaluation/results/reports/EXPERIMENT_SUMMARY.md` |

## 文档

- [docs/README.md](docs/README.md)：文档索引
- [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)：结构说明
- [docs/LAYOUT_MIGRATION.md](docs/LAYOUT_MIGRATION.md)：旧路径 → 原项目布局映射
- [docs/分工二-知识库与数据.md](docs/分工二-知识库与数据.md)
- [docs/分工三-检索与重排序.md](docs/分工三-检索与重排序.md)
- [docs/分工四-评估与投毒实验.md](docs/分工四-评估与投毒实验.md)
- [docs/STAGE3_RFT_DPO_PLAN.md](docs/STAGE3_RFT_DPO_PLAN.md)
