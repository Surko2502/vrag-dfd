---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
tags:
  - deepfake-detection
  - qwen3.5
  - lora
  - stage1
  - domain-adaptation
  - external-finetune
---

# VRAG-DFD Stage1 Qwen3.5-2B 外部 1000 对真/伪微调版（2026-12-28）

从 Stage1 3 epoch 全量增强 adapter 继续微调 1 个 epoch：在 **CDF-v1 / CDF-v2 / DFDC / WDF 四个外部数据集各取测试集外的 250 对 real/fake 图片**（共 1,000 对 = 2,000 张图，1,000 real + 1,000 fake），用于外部域适配。

> 注意：这是**带外部域训练数据的域适配实验**，不再是从未见过外部数据的跨数据集零样本协议；所有选图均排除了对应数据集的测试视频/官方 testing list，测试视频级重叠为 0。

## 训练数据（每数据集 250 real + 250 fake = 500 张）

| 数据集 | 选图来源 | 视频数 | 尺寸 | 测试集排除 |
|---|---|---:|---|---|
| CDF-v1 | 官方 `Celeb-DF-v1.zip` 的 PNG 帧，每个视频 1 帧 | 500 个不同视频（real 250 / fake 250） | 256×256 | 排除官方 `List_of_testing_videos.txt` 100 个视频 + manifest 100 个视频 |
| CDF-v2 | 官方 `Celeb-DF-v2.zip` 的 PNG 帧，每个视频 1 帧；与 CDF-v1 选中的视频保持不相交 | 500 个不同视频（real 250 / fake 250） | 256×256 | 排除官方 `List_of_testing_videos.txt` 518 个视频 + manifest 418 个视频 |
| DFDC | HF `Shironx/DFDC_Opencv_Face_Crops` 非测试 npz | 250 个视频 × 2 帧（real 125 / fake 125 视频） | 224×224 | 排除测试 manifest 48 个视频 |
| WDF | HF `xingjunm/WildDeepfake` 的 `real_train` / `fake_train` tar 分片 | 97 个视频（real 47 / fake 50） | 224×224 | 排除测试 manifest 43 个视频 |

- 合计：**1,000 对（2,000 张）**，1000 REAL / 1000 FAKE；全部图片可读、无缺失、与测试集 `video_id` 交集为 0。
- 注意：DFDC 原始 npz 帧为 float32 `[0,1]`，已按 `*255` 转 uint8 保存（避免全黑图）。

## 训练配置

- 初始化：Stage1 3 epoch adapter（`Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-full85k-aug-crop-3ep-20261228`，`checkpoint-12690`）
- 基座：`Qwen/Qwen3.5-2B`；LoRA r=128 / α=256 / all-linear（LLM + ViT + Aligner），`freeze_vit=false`、`freeze_aligner=false`
- 1 epoch（250 步），lr **2e-5**，bs 2 × GA 4（有效 batch 8），warmup_ratio 0.05，weight_decay 0.01
- `max_length=2048`，`max_pixels=1003520`，`enable_thinking=false`，system prompt `prompts_stage1.txt`
- 运行时间：10 分 42 秒，train_loss **0.08575**，显存峰值 7.5GB；adapter 713MB

## 评估（short-QA，完整 480 帧 × 5 集，无 RAG）

| 测试集 | Acc (微调前 → 后) | FAKE recall (前 → 后) | REAL recall (前 → 后) | Frame AUC (前 → 后) | Video AUC (前 → 后) |
|---|---:|---:|---:|---:|---:|
| FF++ 480 | 0.9688 → **0.9542** | 0.9542 → 0.9167 | 0.9833 → 0.9917 | 0.9977 → 0.9944 | 0.9988 → 0.9962 |
| CDF-v1 480 | 0.6250 → **0.8313** | 0.8542 → 0.8542 | 0.3958 → **0.8083** | 0.7276 → **0.9107** | 0.7691 → **0.9329** |
| CDF-v2 480 | 0.5917 → **0.7979** | 0.5292 → 0.6917 | 0.6542 → **0.9042** | 0.6556 → **0.9010** | 0.6614 → **0.9045** |
| DFDC 480 | 0.6813 → **0.6854** | 0.7292 → 0.9375 | 0.6333 → 0.4333 | 0.7378 → **0.7932** | 0.8264 → **0.9201** |
| WDF 480 | 0.6271 → **0.6917** | 0.7458 → 0.5250 | 0.5083 → **0.8583** | 0.6975 → **0.7699** | 0.6870 → **0.8174** |
| **Macro(5)** | **0.6988 → 0.7921** | 0.7625 → 0.7850 | 0.6350 → 0.7992 | **0.7632 → 0.8738** | **0.7885 → 0.9142** |
| **Macro(外部4)** | **0.6313 → 0.7516** | - | - | **0.7046 → 0.8437** | **0.7360 → 0.8937** |

- 微调后 Macro Acc **+9.3 pt**、Frame AUC **+11.1 pt**、Video AUC **+12.6 pt**；外部 4 集 Macro Acc **+12.0 pt**、Frame AUC **+13.9 pt**、Video AUC **+15.8 pt**。
- 分数据集：CDF-v1 / CDF-v2 提升最大（Acc +20.6 / +20.6 pt，Frame AUC +18.3 / +24.5 pt）；DFDC Video AUC +9.4 pt、Frame AUC +5.5 pt，但 Acc 仅 +0.4 pt（判决偏向 FAKE，REAL recall 下降到 .433）；WDF Acc +6.5 pt、Video AUC +13.0 pt（偏向 REAL，FAKE recall 下降到 .525）；FF++ 同分布 Acc 下降 1.5 pt，AUC 基本保持（.994/.996）。
- 全部 5 集解析失败 0。
- 评测口径：FF++ 按 (method, pair id) 100 个视频分组；外部按 manifest `video_id` 分组（CDF-v1 100、CDF-v2 418、DFDC 48、WDF 43）；连续 P(Fake) 计分。

## 使用（LoRA）

```python
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

base = Qwen3_5ForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(
    base, "Surko2609/VRAG-DFD-Stage1-Qwen3.5-2B-ext1000-ft-20261228"
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B")
```

推理时 `apply_chat_template(..., enable_thinking=False)`，system prompt 使用 `prompts_stage1.txt`。

## 文件

- `adapter_model.safetensors`、`adapter_config.json`、`additional_config.json`
- `args.json`、`trainer_state.json`、`training_args.bin`
- `results/`：五测试集预测 jsonl、指标 json、评估摘要
- `README.md`
