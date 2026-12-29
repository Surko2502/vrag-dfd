# DefakerOne2 vs Stage1 v2 五测试集对比

- DefakerOne2：官方 release（Qwen3.5-2B + DINOMAC），官方 prompt `Is this image real or fake? Answer only Real or Fake`，单 token 概率。
- Stage1 v2：自训练 Qwen2.5-VL-3B merged（`/root/merged_stage1_restored`），short-QA prompt（`prompts_stage1.txt`），verdict token 的 P(Fake)。
- 每个测试集 480 帧（240 real / 240 fake），按来源视频级切分；FFIW 未能获取（官方 Google Form 门槛），未纳入。
- 指标：Acc（按 verdict）；FAKE recall；REAL recall；Frame AUC（连续 P(Fake)）；Video AUC（同视频帧 P(Fake) 平均后计算）；Video Acc（视频内 verdict 多数投票）。
- 视频分组：FF++ 主口径按 `(方法, 视频对 id)` 视为一个视频（80 fake + 20 real = 100 个视频）；另给 FF++ 传统 `video_id` 口径（同一对 id 跨 4 种伪造合并，20 fake + 20 real = 40 个视频，对应早期 `test_eval_stage1.jsonl` / Defaker README 的 40 video ids）。外部集按 manifest `video_id` 分组。

## 主表（五测试集）

| 模型 | 测试集 | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC | Video Acc | Video AUC (FF++ 40-id 口径) |
|---|---|---|---|---|---|---|---|---|
| DefakerOne2 | ffpp | 0.9417 | 0.9333 | 0.9500 | 0.9615 | 0.9594 | 0.9500 | 0.9575 |
| Stage1 v2 | ffpp | 0.9292 | 0.9250 | 0.9333 | 0.9769 | 0.9888 | 0.9500 | 1.0000 |
| DefakerOne2 | cdf_v1 | 0.9979 | 1.0000 | 0.9958 | 1.0000 | 1.0000 | 1.0000 | - |
| Stage1 v2 | cdf_v1 | 0.5667 | 0.7792 | 0.3542 | 0.6356 | 0.6498 | 0.6374 | - |
| DefakerOne2 | cdf_v2 | 0.9729 | 1.0000 | 0.9458 | 0.9999 | 0.9999 | 0.9712 | - |
| Stage1 v2 | cdf_v2 | 0.5625 | 0.5083 | 0.6167 | 0.5958 | 0.6065 | 0.5693 | - |
| DefakerOne2 | dfdc | 0.7229 | 0.6750 | 0.7708 | 0.8063 | 0.8594 | 0.8182 | - |
| Stage1 v2 | dfdc | 0.6375 | 0.6625 | 0.6125 | 0.6876 | 0.7795 | 0.7317 | - |
| DefakerOne2 | wdf | 0.9979 | 0.9958 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | - |
| Stage1 v2 | wdf | 0.5813 | 0.7083 | 0.4542 | 0.6886 | 0.6587 | 0.6512 | - |
| DefakerOne2 | Macro(5) | 0.9267 | 0.9208 | 0.9325 | 0.9535 | 0.9637 | 0.9479 | 0.9634 |
| Stage1 v2 | Macro(5) | 0.6554 | 0.7167 | 0.5942 | 0.7169 | 0.7367 | 0.7079 | 0.7389 |

## FF++ 分伪造方法 Acc（480 帧 = 4 方法 × 60 fake + 240 real）

| 模型 | Deepfakes | Face2Face | FaceSwap | NeuralTextures | Real |
|---|---|---|---|---|---|
| DefakerOne2 | 1.0000 | 0.9833 | 1.0000 | 0.7500 | 0.9500 |
| Stage1 v2 | 1.0000 | 0.9667 | 0.9667 | 0.7667 | 0.9333 |

## 错误方向（FN = FAKE→REAL，FP = REAL→FAKE）

| 测试集 | 模型 | FN | FP |
|---|---|---|---|
| ffpp | DefakerOne2 | 16 | 12 |
| ffpp | Stage1 v2 | 18 | 16 |
| cdf_v1 | DefakerOne2 | 0 | 1 |
| cdf_v1 | Stage1 v2 | 53 | 155 |
| cdf_v2 | DefakerOne2 | 0 | 13 |
| cdf_v2 | Stage1 v2 | 118 | 92 |
| dfdc | DefakerOne2 | 78 | 55 |
| dfdc | Stage1 v2 | 81 | 93 |
| wdf | DefakerOne2 | 1 | 0 |
| wdf | Stage1 v2 | 70 | 131 |

## 配对 source-cluster bootstrap（DefakerOne2 − Stage1 v2）

| 测试集 | ΔAcc (95% CI) | p | ΔFrame AUC (95% CI) | p |
|---|---|---|---|---|
| ffpp | +0.0123 [-0.0501, +0.0687] | 0.649 | -0.0149 [-0.0952, +0.0377] | 0.734 |
| cdf_v1 | +0.4300 [+0.3508, +0.5071] | 0.000 | +0.3628 [+0.2810, +0.4504] | 0.000 |
| cdf_v2 | +0.4101 [+0.3627, +0.4574] | 0.000 | +0.4040 [+0.3486, +0.4587] | 0.000 |
| dfdc | +0.0843 [-0.0105, +0.1855] | 0.096 | +0.1172 [+0.0116, +0.2231] | 0.029 |
| wdf | +0.4175 [+0.2996, +0.5307] | 0.000 | +0.3115 [+0.1815, +0.4515] | 0.000 |

## 单模型 95% CI（source-cluster bootstrap，Acc / Frame AUC；Video AUC 为视频级 bootstrap）

| 模型 | 测试集 | Acc 95% CI | Frame AUC 95% CI | Video AUC 95% CI | n_videos | n_sources |
|---|---|---|---|---|---|---|
| DefakerOne2 | ffpp | [0.8875, 0.9792] | [0.8852, 1.0000] | [0.8616, 1.0000] | 100 | 20 |
| Stage1 v2 | ffpp | [0.8896, 0.9604] | [0.9561, 0.9921] | [0.9696, 1.0000] | 100 | 20 |
| DefakerOne2 | cdf_v1 | [0.9936, 1.0000] | [1.0000, 1.0000] | [1.0000, 1.0000] | 100 | 100 |
| Stage1 v2 | cdf_v1 | [0.4875, 0.6450] | [0.5491, 0.7188] | [0.5325, 0.7518] | 100 | 100 |
| DefakerOne2 | cdf_v2 | [0.9572, 0.9857] | [0.9998, 1.0000] | [0.9997, 1.0000] | 418 | 418 |
| Stage1 v2 | cdf_v2 | [0.5169, 0.6093] | [0.5445, 0.6503] | [0.5525, 0.6600] | 418 | 418 |
| DefakerOne2 | dfdc | [0.6333, 0.8042] | [0.7114, 0.8917] | [0.7326, 0.9536] | 48 | 48 |
| Stage1 v2 | dfdc | [0.5625, 0.7083] | [0.5879, 0.7748] | [0.6346, 0.9000] | 48 | 48 |
| DefakerOne2 | wdf | [0.9937, 1.0000] | [1.0000, 1.0000] | [1.0000, 1.0000] | 43 | 43 |
| Stage1 v2 | wdf | [0.4620, 0.6967] | [0.5432, 0.8188] | [0.4804, 0.8204] | 43 | 43 |

## 注意事项

- 两个模型的推理设置并非逐项对齐：prompt 不同（Defaker 官方固定 prompt `Is this image real or fake? Answer only Real or Fake` vs Stage1 v2 训练时 short-QA prompt）；图像预处理分辨率可能不同（Defaker 侧 min/max pixels 262144–2408448，vLLM 侧用 processor 默认）；DefakerOne2 为 Qwen3.5-2B + DINOMAC，Stage1 v2 为 Qwen2.5-VL-3B；Defaker 的 p_fake 由首个 token top-20 内 Real/Fake 归一化，Stage1 v2 为 Verdict 后 Real/Fake token 的归一化 logprob 概率。因此对比代表“各自标准推理配置”下的表现，而非严格同协议消融。
- Stage1 v2 本次 FF++ 结果为连续 P(Fake) 计分：Acc 0.9292（446/480），与早期 `evaluation/results/eval/stage1/v2_shortqa.jsonl` 的 Acc 0.9333（448/480）相差 2 帧；早期文件 y_pred 只用 0/1 verdict，导致 AUC 偏低（旧 Frame AUC 0.933 / Video AUC 0.980），本次连续概率重算为 Frame AUC 0.9769 / Video AUC(40-id) 1.0000。主表统一采用本次同一推理脚本的结果。
- DefakerOne2 在 CDF-v1/CDF-v2/WDF 上接近满分、DFDC 明显下降（Acc 0.723）；Stage1 v2 仅在同分布 FF++ 上接近 DefakerOne2（Acc 0.929 vs 0.942，AUC 0.977 vs 0.962，差异不显著），在四个外部集上大幅下降（Acc 0.56–0.64，主要问题是把大量 real 判成 fake，CDF-v1 155/240、WDF 131/240）。这与 Stage1 v2 仅在 FF++ c23 + Sowaiba 上训练、外部域泛化不足一致，也提示 DefakerOne2 的预训练语料可能覆盖了 Celeb-DF/WildDeepfake 类数据（未独立核实，不作定论）。
- 外部测试集（CDF-v1/CDF-v2/DFDC/WDF）来自公开镜像/抽样的 480 帧（256×256 或 224×224 人脸裁块），与论文原始全量协议不同；CDF-v2 为 418 个视频、多数视频仅 1 帧，其 Video AUC 与 Frame AUC 接近是分组粒度所致；FF++ 为项目内 test480。
- 统计显著性基于 source 级 cluster bootstrap（2000 次，seed=42），配对差为同一次重采样下两模型之差；source 为 manifest `source_id`（CDF 每个原始视频，DFDC 每个视频，FF++ 源视频 20 个），因此 FF++ 的 CI 较宽属正常。
