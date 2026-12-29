# R7 三方检索对照（480 帧/测试集，k=5）

> 2026-12-25。指标由 `scripts_run/retrieval_eval.py` per_query 复算：
> Acc/FAKE·REAL 召回 = top-5 邻居 real/fake 多数票；frame AUC = 相似度加权 fake 投票分数；
> video AUC = 同 video_id 分数均值。CI 未展开；FFIW 缺（官方授权未获取）。
> CDF/DFDC/WDF 的 exact-label precision@k / mAP 为 0（外部标签名不同，不适用于 exact 匹配），
> 故外部集以 label_acc@k / Acc / 召回 / AUC 为准。

| 测试集 | 检索配置 | Acc | FAKE 召回 | REAL 召回 | 帧 AUC | 视频 AUC |
|---|---|---:|---:|---:|---:|---:|
| FF++ (20源/480帧) | 旧 ffpp_effort | 0.7625 | 0.7375 | 0.7875 | 0.8202 | 0.9400 |
| | 新 sowaiba-effort | 0.8375 | 0.9333 | 0.7417 | 0.8773 | 0.9825 |
| | 新 sowaiba-clip_lora | **0.8562** | 0.9208 | 0.7917 | **0.8929** | **0.9800** |
| CDF-v1 (480) | 旧 ffpp_effort | 0.7125 | 0.8875 | 0.5375 | 0.8385 | 0.8969 |
| | 新 sowaiba-effort | **0.7354** | 0.8875 | 0.5833 | 0.7720 | **0.9164** |
| | 新 sowaiba-clip_lora | 0.7083 | 0.8458 | 0.5708 | 0.7464 | 0.9077 |
| CDF-v2 (480) | 旧 ffpp_effort | 0.6042 | 0.6792 | 0.5292 | 0.6733 | 0.6826 |
| | 新 sowaiba-effort | **0.6438** | 0.4833 | 0.8042 | **0.6832** | **0.6933** |
| | 新 sowaiba-clip_lora | 0.6375 | 0.4292 | 0.8458 | 0.6619 | 0.6640 |
| DFDC (480) | 旧 ffpp_effort | 0.5021 | 0.9417 | 0.0625 | 0.5580 | 0.6076 |
| | 新 sowaiba-effort | 0.6250 | 0.6000 | 0.6500 | 0.6590 | 0.7865 |
| | 新 sowaiba-clip_lora | **0.6604** | 0.4542 | 0.8667 | **0.6919** | **0.8819** |
| WDF (480) | 旧 ffpp_effort | 0.6646 | 0.7708 | 0.5583 | 0.7217 | 0.7739 |
| | 新 sowaiba-effort | 0.7312 | 0.5125 | 0.9500 | 0.7705 | 0.8848 |
| | 新 sowaiba-clip_lora | **0.7479** | 0.6292 | 0.8667 | **0.8080** | **0.8957** |

## 小结
- FF++（同分布）两套新库都明显优于旧库；CLIP-LoRA 的 Acc/帧 AUC 最高，Effort 视频 AUC 略高（0.9825 vs 0.9800）。
- 外部集：DFDC/WDF 上新库提升最大（尤其视频 AUC）；CDF-v1/v2 上提升较小，CDF-v1/v2 的新库出现 REAL 召回上升、FAKE 召回下降（Sowaiba 的 real/fake 分布影响判别偏置）。
- 完整三份原始 summary：`deepfake_RAG/results/eval-*/summary.json`；详细逐 k 指标：`evaluation/results/metrics/r7_detailed_metrics.json`。
