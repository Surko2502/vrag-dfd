# RETRIEVAL_REPORT · 分工三（检索与重排序）

> 2026-12-25。基于 winner `knowledge_base/ffpp_sowaiba_clip_lora`（同源权重
> `models/clip/clip_lora_ffpp_sowaiba_merged`，manifest 校验通过）与检索评估方法
> `docs/RETRIEVAL_EVAL_METHOD.md`。

## 1. Winner 与检索基线（FF++ 480 帧，k=5）

| 检索库 | Acc | FAKE 召回 | REAL 召回 | 帧 AUC | 视频 AUC | 来源 |
|---|---:|---:|---:|---:|---:|---|
| 旧 ffpp_effort | 0.7625 | 0.7375 | 0.7875 | 0.8202 | 0.9400 | R7 |
| 新 ffpp_sowaiba_effort（对照） | 0.8375 | 0.9333 | 0.7417 | 0.8773 | 0.9825 | R7 |
| **新 ffpp_sowaiba_clip_lora（winner）** | **0.8562** | 0.9208 | 0.7917 | **0.8929** | 0.9800 | R7 |

Winner 选择见 `docs/RETRIEVAL_EVAL_METHOD.md`（5 集 macro Video AUC 0.8659 vs Effort 0.8527；次要指标 Frame AUC/Balanced Acc/P@5 均胜出；CI 说明见该文档）。

## 2. Reranker：`deepfake_RAG/rr-v1/`

- 配置：`configs/reranker_rr-v1.json`（`feature_version=rr-v1-expanded`）
  - 特征从原 6 维扩展为 30 维：原 `similarity/rank/top1_gap/similarity_entropy/candidate_is_real/source_distance`，
    新增 `sim_z, sim_minmax, sim_ratio, log_rank, match_top1_label, match_top1_binary, label_share5/10/50,
    match_maj5, match_maj5_binary, ann_len, top1_sim, mean_sim, std_sim, top5/10_fakefrac, same_source,
    top1_real, lab_* 五类标签 one-hot, sim_x_real, gap_x_real`；
    删除了不可得的 `annotation_cosine` 与 `candidate_effort_prob`。
  - 模型：**LightGBM 二分类器**（`LGBMClassifier`, n_estimators=100, lr=0.05, num_leaves=7,
    min_child_samples=100, subsample=0.8, colsample_bytree=0.8, seed=42），替代此前 logistic/HGB。
- 训练：`deepfake_RAG/results/eval-ffpp-sowaiba-clip_lora/top50.jsonl`（480 queries × 50 candidates，按源 80/20）
  - val：AP **0.9613**，AUC **0.9356**
  - 消融（val AP）：full **0.9613** > label_only 0.7858 > similarity_only 0.6643
- 按源留出（GroupKFold 5 折 / LeaveOneGroupOut，OOF 重打分；`deepfake_RAG/rr-v1/oof_eval.json`）：

| 指标 | 重排前（top-5） | 重排后（OOF group5 / LOSO） | 变化 |
|---|---:|---:|---:|
| precision@5 (exact label) | 0.6200 | **0.6921 / 0.6900** | **+7.2 / +7.0 pt** |
| precision@5 (real/fake) | 0.8508 | **0.8679 / 0.8650** | **+1.7 / +1.4 pt** |
| label_acc@5 (majority) | 0.8562 | **0.8688 / 0.8646** | **+1.3 / +0.8 pt** |

  group5 折间 std：exact 0.073、binary 0.044、label_acc 0.046。
- 特征工程/模型对比（GroupKFold 5 折 exact/binary/acc）：
  - 原 6 特征 + logistic：0.6538 / 0.8379 / 0.8354（旧 rr-v1）
  - 30 特征 + logistic（C=0.05~0.1）：~0.709 / 0.854 / 0.854（exact 高但 binary 略降）
  - 30 特征 + HGB：0.6538 / 0.8550 / 0.8583
  - 30 特征 + LightGBM（最终）：**0.6921 / 0.8679 / 0.8688**（三项同时提升，选它）
  - LambdaRank（lambdarank）与多任务 graded/二值目标：0.630–0.660 / 0.840–0.862，不如上述。
- 打分输出：`deepfake_RAG/results/eval-ffpp-sowaiba-clip_lora/top50_rr.jsonl`（保留 `similarity`，新增 `rerank_score` / `rank_before` / `rank_after`）。
- 评估脚本：`scripts_run/reranker_eval.py`；实验脚本临时留档于工作目录，特征构建逻辑已并入 `deepfake_RAG/reranker.py`。

## 3. 自适应 top-k：`deepfake_RAG/adaptive_k_v1.json`

- 策略：`elbow`（按相似度最大间隙确定 k），`min_k=3, max_k=6`；阈值参数 `tau=0.62`/`tau_r=0.55` 保留给接口兼容。
- 选择：按 10/20 来源校准/测试切分，校准集上选 `max_k=6` 使平均 k 降 20–30%；测试来源不参与策略选择。
- 结果（FF++ 480 帧，OOF reranker 不改变 elbow 的相似度排序）：

| 设置 | 平均 k | precision@k exact | precision@k binary | label_acc@k |
|---|---:|---:|---:|---:|
| 固定 k=5（基线） | 5.00 | 0.6200 | 0.8508 | 0.8562 |
| 固定 k=3 | 3.00 | 0.6299 | 0.8542 | 0.8583 |
| **自适应 elbow (3–6)** | **3.63（−27.4%）** | **0.6286** | **0.8540** | **0.8583** |
| 校准来源（240） | 3.57 | 0.5784 | 0.8149 | 0.8125 |
| 留出来源（240） | 3.70（−26.1%） | 0.6789（固定 k=5 为 0.6758） | 0.8931（固定 k=5 为 0.8925） | 0.9042（同 k=5） |

k 分布（480 条）：k=3 355 条、k=4 29、k=5 14、k=6 82。满足「平均 k 降 20–30%、精度不降、有固定 k 对照」。

## 4. 交付物

- `deepfake_RAG/rr-v1/{model.pkl, meta.json, oof_eval.json}`
- `configs/reranker_rr-v1.json`
- `deepfake_RAG/adaptive_k_v1.json`
- `deepfake_RAG/results/eval-ffpp-sowaiba-clip_lora/top50_rr.jsonl`
- 本报告 + `docs/RETRIEVAL_EVAL_METHOD.md` + `evaluation/results/metrics/r7_comprehensive_metrics.json`

## 5. 2026-12-25 备注与限制

- 只使用了 FF++ 480 帧（20 源，40 视频）训练/验证 reranker 和校准自适应 k；样本小、CI 较宽，结果有波动。
- 外部集（CDF-v1/v2、DFDC、WDF）的检索对比已在 R7 给出；reranker 与自适应 k 目前只覆盖 FF++（外部真实标签为二值 real/fake 且命名不同，rr-v1 的 exact-label 目标不能直接迁移）；FFIW 缺。
- 下游 RAG 复评尚未接到 rerank_score/adaptive k（P1 模型评估窗口后续补）；本报告只交付检索侧结果与接口字段。
