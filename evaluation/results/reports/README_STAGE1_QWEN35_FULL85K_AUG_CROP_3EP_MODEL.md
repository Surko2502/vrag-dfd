---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
tags:
  - deepfake-detection
  - qwen3.5
  - lora
  - stage1
  - albumentations
  - face-crop-augmentation
---

# VRAG-DFD Stage1 Qwen3.5-2B full-85k + Albumentations + 裁块视角，3 epoch（2026-12-28）

Stage-1 视觉对齐 LoRA 权重：从 `Qwen/Qwen3.5-2B` 基座重新训练 3 个 epoch，使用 FF++ c23 全量 85,131 帧作为采样池，按 1:1 平衡到 33,840 条，并混合全帧/裁块两种视角做 Albumentations 增强。

## 数据与增强

- 原始数据：`stage1_train.jsonl`，85,131 条（真实 16,920 / 伪造 68,211；2,665 个视频、699 源、32 帧/视频）
- 1:1 平衡采样：全部 16,920 real + 随机 16,920 fake（make_balanced_subset seed=42）= **33,840 条**
  - 说明：延续此前修复多数类坍缩的平衡设置，不是论文原始 1:4 自然分布
- 增强（Albumentations 2.0.8，离线生成，JPEG Q95）：
  - 每条样本确定性 50/50 分流（`random.Random(20261226 + row_i)`）：
    - **全帧视角 16,772 条**：按 max_pixels=1,003,520 缩放 + `HorizontalFlip(p=0.5)` + `ImageCompression(quality_range=(30,95), p=0.6)` + `HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.5)`
    - **裁块视角 17,068 条**：中心区域随机裁块（短边 20%–42%，中心 jitter ±12%/±10%）→ 缩放到 224 或 256 → 同套 HFlip/ImageCompression/HSV
- 帧来源：FF++ C23 原始 zip（sha256 `914870ed...`，17.9GB），共 2,665 个视频、32,608 帧从 zip 解码，其余 1,232 条使用云端已有原图；输出 33,840 张 JPEG，缺失 0
- 未使用任何外部数据集图片参与训练

## 训练配置

- 基座：`Qwen/Qwen3.5-2B`；LoRA r=128 / α=256 / all-linear（LLM + ViT + Aligner），`freeze_vit=false`、`freeze_aligner=false`
- **3 epoch（12,690 步）**，lr 5e-5，bs 2 × GA 4（有效 batch 8），warmup_ratio 0.05，weight_decay 0.01，cosine 调度
- `max_pixels=1003520`，`max_length=2048`，`enable_thinking=false`，gradient checkpointing
- 框架：ms-swift 4.6.2 + transformers 5.17.0 + peft 0.21.3 + torch 2.13.0（venv35）
- 运行时间：10 小时 36 分 42 秒（最终 3.01 s/it，GPU 95–97%）；train_loss **0.06178**，末步 token_acc ~0.996，显存峰值 22.9GB
- 可训练参数：186.7M（7.78%）；adapter 713MB

## 评估（short-QA，每集完整 480 帧，无 RAG）

| 测试集 | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC | 解析失败 |
|---|---:|---:|---:|---:|---:|---:|
| FF++ 480 | 0.9688 | 0.9542 | 0.9833 | 0.9977 | 0.9988 | 0 |
| CDF-v1 | 0.6250 | 0.8542 | 0.3958 | 0.7276 | 0.7691 | 0 |
| CDF-v2 | 0.5917 | 0.5292 | 0.6542 | 0.6556 | 0.6614 | 0 |
| DFDC | 0.6813 | 0.7292 | 0.6333 | 0.7378 | 0.8264 | 0 |
| WDF | 0.6271 | 0.7458 | 0.5083 | 0.6975 | 0.6870 | 0 |
| **Macro(5)** | **0.6988** | **0.7625** | **0.6350** | **0.7632** | **0.7885** | - |
| **Macro(外部4)** | **0.6313** | - | - | **0.7046** | **0.7360** | - |

对比之前 Stage1 Qwen3.5-2B 最佳版本（full85k+aug 1 epoch + 裁块续训 1 epoch，480 帧全量评测）：

| 版本 | Macro Acc | Macro Frame AUC | Macro Video AUC | 外部4 Acc | 外部4 Frame AUC | 外部4 Video AUC |
|---|---:|---:|---:|---:|---:|---:|
| full85k+aug 1 epoch（无裁块） | 0.6750 | 0.7378 | 0.7658 | - | - | - |
| full85k+aug + 裁块续训（1+1 epoch） | 0.6887 | 0.7660 | 0.7864 | 0.6177 | 0.7082 | 0.7330 |
| **本次 3 epoch（全帧/裁块 50/50）** | **0.6988** | 0.7632 | **0.7885** | **0.6313** | 0.7046 | **0.7360** |
| cap8_bal 1 epoch | 0.6658 | 0.7306 | 0.7380 | - | - | - |
| DefakerOne2（参照） | 0.9267 | 0.9535 | 0.9637 | - | - | - |

- 3 epoch 相比 1+1 epoch 续训：Macro Acc **+1.0 pt**、Video AUC **+0.2 pt**、外部4 Acc **+1.4 pt**；Frame AUC 基本持平（-0.3 pt）。DFDC/WDF 的 Acc 提升明显（+3.8 / +2.9 pt），但 CDF-v2 的 Frame AUC 下降（.693→.656）；FAKE/REAL 判决更偏 FAKE（CDF-v1/WDF ROI 以外 real recall 下降）。
- 结论：单纯把 Stage1 从 1+1 epoch 加到 3 epoch 全量增强对**外部泛化提升有限**（仍在 ~0.70 外部 Frame AUC），Stage1 不是唯一瓶颈；后续需结合检索/Stage2/RFT 或更强基座/训练配方。
- 评测说明：FF++ 按 (method, pair id) 100 个视频分组；外部按 manifest `video_id` 分组（CDF-v1 100、CDF-v2 418、DFDC 48、WDF 43）；全部使用完整 480 帧（240 real / 240 fake），同一 short-QA 脚本 `eval_qwen35_shortqa.py` 协议，连续 P(Fake) 计分。

## 使用（LoRA）

```python
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

base = Qwen3_5ForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(
    base, "Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-full85k-aug-crop-3ep-20261228"
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B")
```

推理时 `apply_chat_template(..., enable_thinking=False)`，system prompt 使用项目 `prompts_stage1.txt`。

## 文件

- `adapter_model.safetensors`、`adapter_config.json`、`additional_config.json`
- `args.json`、`trainer_state.json`、`training_args.bin`
- `results/`：五测试集预测 jsonl、指标 json、评估摘要
- `README.md`
