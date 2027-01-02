# 外部基线五集对照评估：M2F2-Det / KFD (LVLM-DFD) / χ²-DFD (X2-DFD)

日期：2027-01-01  
评估机器：`connect.nmb1.seetacloud.com:37565`（RTX 4090 24GB）  
测试集：项目现有五集各 480 帧（FF++ / Celeb-DF v1 / Celeb-DF v2 / DFDC / WDF），标签 REAL/FAKE 各 240。

## 设置

- 统一人脸预处理：FF++ 原图为 1280×720 全帧，用 dlib 正面人脸检测按 `scale=1.3` 裁切并 resize 到 224×224；外部四集沿用现有裁剪测试图 resize 到 224×224。
- 统一检测阈值 0.5；同时报告 Frame AUC / Video AUC。
- **只评估检测分数，不评估解释文本/定位/可解释性指标**：
  - M2F2-Det：走检测头（CLIP 视觉特征 + deepfake encoder），未跑 LLaVA 解释生成。
  - KFD：走 `classifier(maps)` 的 fake 概率，跳过 LLaMA 文本生成。
  - X2-DFD：使用官方 ble+diff LoRA + blending/diffusion 双专家 prompt，生成长度限制为 4 token，仅取真假判定分数，未评估解释质量。
- **重要限制**：本次没有按 DeepfakeBench 的官方人脸检测/关键点对齐流程重新处理五集，也未逐方法重做官方预处理；数值应作为“同一套项目裁剪图”下的相对对照，不能直接等同于论文复现数值。

## 指标汇总（Acc / Frame AUC / Video AUC）

### Macro(5)

| 方法 | Acc | Frame AUC | Video AUC |
|---|---:|---:|---:|
| M2F2-Det（HF full ckpt densenet121 分支） | 0.6529 | 0.7263 | 0.7506 |
| KFD / LVLM-DFD | 0.7242 | 0.8085 | 0.8466 |
| χ²-DFD / X2-DFD | 0.6221 | **0.8232** | **0.8609** |
| M2F2 补充：stage1 densenet121 权重 | 0.6225 | 0.6990 | 0.7086 |
| 参考：Stage3 RFT（RAG） | **0.8079** | 0.8507 | 0.9274 |
| 参考：Stage3 RFT + GRPO（RAG） | **0.8150** | 0.8457 | **0.9284** |

### 外部四集 Macro

| 方法 | Acc | Frame AUC | Video AUC |
|---|---:|---:|---:|
| M2F2-Det | 0.6000 | 0.6698 | 0.6933 |
| KFD | 0.6979 | 0.7814 | 0.8197 |
| X2-DFD | 0.5906 | **0.7916** | **0.8308** |
| M2F2 stage1 densenet121 | 0.6000 | 0.6510 | 0.6593 |

### 分数据集：Acc / Frame AUC / Video AUC

| 数据集 | M2F2-Det | KFD | X2-DFD |
|---|---:|---:|---:|
| FF++ | 0.8646 / 0.9523 / 0.9800 | 0.8292 / 0.9168 / 0.9544 | 0.7479 / 0.9497 / 0.9812 |
| CDF-v1 | 0.5958 / 0.6721 / 0.6969 | 0.7771 / 0.8851 / 0.9204 | 0.6583 / 0.8357 / 0.8642 |
| CDF-v2 | 0.6062 / 0.6635 / 0.6666 | 0.7188 / 0.8030 / 0.8127 | 0.6521 / 0.7953 / 0.8072 |
| DFDC | 0.6396 / 0.7111 / 0.7726 | 0.6229 / 0.7101 / 0.7500 | 0.5000 / 0.7551 / 0.8715 |
| WDF | 0.5583 / 0.6324 / 0.6370 | 0.6729 / 0.7275 / 0.7957 | 0.5521 / 0.7803 / 0.7804 |

## 备注与偏差

1. **X2-DFD 阈值偏置**：X2 在本批测试图上强烈偏向 FAKE（DFDC 480/480 判 FAKE，WDF 448/480 判 FAKE），因此 0.5 阈值下 Acc 低；其 Frame/Video AUC 反而为三个基线最高。
2. **M2F2 权重版本**：
   - 主结果使用官方 HF 全量 checkpoint `CHELSEA234/llava-v1.5-7b-M2F2-Det` 的 densenet121 检测分支（未跑 LLM 解释生成）。
   - 补充测试社区提供的 stage1 `M2F2_Det_densenet121.pth`（1.75GB），结果略低（见上表）。
   - 官方 detector-only Google Drive 权重 `current_model_180.pth`（EfficientNet-B4，1.99GB）+ `vision_tower.pth`（0.61GB）因本地下载限速，未完成验证。
3. **KFD**：官方 16.18GB `ckpt.pth` 完整加载，`strict=False` 缺失的 398 个 keys 为 ImageBind loralib 的 `lora_A/lora_B`（`lora_B` 初始为 0，官方推理同样 strict=False）。
4. **预处理差异**：未严格复现 DeepfakeBench 的人脸检测 + 关键点对齐裁剪；归一化基本沿各模型原生处理（KFD ImageBind 224 CLIP norm；X2 LLaVA/CLIP 336；M2F2 CLIP 336/对应 transform）。该差异可能显著影响跨数据集结果，尤其是 CDF/DFDC/WDF。
5. **可解释性**：本轮没有生成/评估解释文本、异常图或定位 IoU，只做检测 AUC/Acc 快速对照。

## 结果文件

- 指标：`evaluation/results/metrics/baseline_m2f2_5sets_metrics.json/.txt`
- 指标：`evaluation/results/metrics/baseline_kfd_5sets_metrics.json/.txt`
- 指标：`evaluation/results/metrics/baseline_x2_5sets_metrics.json/.txt`
- 补充：`evaluation/results/metrics/baseline_m2f2_stage1_densenet_5sets_metrics.json/.txt`
- 逐样本分数：`evaluation/results/preds/baselines_m2f2_kfd_x2_20270101/{m2f2,kfd,x2,m2f2_stage1}/{dataset}_preds.jsonl`
