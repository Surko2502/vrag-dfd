---
license: apache-2.0
base_model: openai/clip-vit-large-patch14
tags:
  - deepfake-detection
  - retrieval
  - clip-lora
  - faiss
---

# VRAG-DFD 检索骨干：CLIP-LoRA（FF++ + Sowaiba，2026-12-25）

用于 VRAG-DFD 取证知识库（FKD）检索的 CLIP-LoRA 图像特征提取器，在 FF++ + Sowaiba 合并标注（20,751 张）上微调；R7 三方对照的最终 winner。

## 模型

- 底座：`openai/clip-vit-large-patch14`（CLIP ViT-L/14，224×224，输出 1024 维）
- 方法：PEFT LoRA（r=16，α=32，dropout=0.05）作用于 vision encoder（`CLIPVisionTransformer`）的 `q_proj/k_proj/v_proj/out_proj`；特征提取直接用 LoRA 后的 vision encoder 输出 1024 维特征（分类头不参与检索建库）。
- 仓库内权重：`adapter_model.safetensors`（13MB）+ `adapter_config.json`，基座为 `openai/clip-vit-large-patch14`。
- 合并权重：本地 `models/clip/clip_lora_ffpp_sowaiba_merged/`（`config.json` + `model.safetensors` 1.6GB，sha256 `e2bf254324e8c3fc36b5f1fbbe46b5d69f1a6d3ce31f1805aad2a9fe56c44130`）；由于 hf-mirror 单文件/批量上传在 ~900MB 处限速卡住，完整合并权重未上传到本仓库，可用 `PeftModel` 加载 adapter 或本地合并。
- 训练数据：`annotations/annotations_ffpp_sowaiba.json`（FF++ 16,751 + Sowaiba 4,000，源级剔除 20 个 FF++ 测试源，无类别下采样）
- 特征：`get_image_features` 输出 1024 维，L2 归一化后建 FAISS 索引

## 检索库（knowledge_base/）

- 向量数：20,751；维度 1024；FAISS `IndexFlatIP`
- 文件：`faiss_index.bin`（82MB）、`metadata.pkl`（29MB）、`metadata_readable.json`（32MB）、`manifest.json`、`stats.json`
- 标签分布：FF-real 8,376；FF-FS 2,096；FF-DF 2,094；FF-NT 2,097；FF-F2F 2,088；Sowaiba-real 2,000；Sowaiba-fake 2,000

## 检索评估（R7，每集 480 帧，k=5，无 reranker）

| 测试集 | Acc | FAKE 召回 | REAL 召回 | Frame AUC | Video AUC |
|---|---:|---:|---:|---:|---:|
| FF++ | 0.8562 | 0.9208 | 0.7917 | 0.8929 | 0.9800 |
| CDF-v1 | 0.7083 | 0.8458 | 0.5708 | 0.7464 | 0.9077 |
| CDF-v2 | 0.6375 | 0.4292 | 0.8458 | 0.6619 | 0.6640 |
| DFDC | 0.6604 | 0.4542 | 0.8667 | 0.6919 | 0.8819 |
| WDF | 0.7479 | 0.6292 | 0.8667 | 0.8080 | 0.8957 |
| **Macro(5)** | **0.7221** | **0.6558** | **0.7883** | — | **0.8659** |

## 使用

```python
import os
from transformers import CLIPModel, CLIPProcessor
from peft import PeftModel
# 注意：adapter 作用在 vision_model 上；若用 API 加载可结合项目 train_clip_lora.py 中的构建方式
base = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
vision = PeftModel.from_pretrained(base.vision_model, "Surko2609/VRAG-DFD-CLIP-LoRA-ffpp-sowaiba-20261225")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
```

图像预处理/特征抽取与建库代码见项目 `deepfake_RAG/train_clip_lora.py`、`deepfake_RAG/build_db.py`。

## 文件

- `adapter_model.safetensors`、`adapter_config.json`（PEFT LoRA adapter）
- `knowledge_base/`：FAISS 索引 + metadata + manifest（20,751 向量）
- `results/`：R7 对比报告与指标
- `code/`：训练与建库脚本
