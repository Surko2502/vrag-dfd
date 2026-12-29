---
license: apache-2.0
base_model: openai/clip-vit-large-patch14
tags:
  - deepfake-detection
  - retrieval
  - svd-effort
  - faiss
---

# VRAG-DFD 检索骨干：SVD-Effort（FF++ + Sowaiba，2026-12-25）

用于 VRAG-DFD 取证知识库（FKD）检索的 SVD-Effort 图像特征提取器，在 FF++ + Sowaiba 合并标注（20,751 张）上微调。

## 模型

- 底座：`openai/clip-vit-large-patch14`（CLIP ViT-L/14，224×224，输出 1024 维）
- 方法：将 vision encoder `self_attn` 的线性层做 SVD，保留 top-1023 主成分冻结，只训练 rank-1 残差（`S_residual` / `U_residual` / `V_residual`）与 1024→2 分类头；约 198,754 个可训练参数
- 权重：`ckpt_ffpp_sowaiba.pth`（873KB，state_dict，由 `deepfake_RAG/effort_detector.py` 的 `EffortDetector` 加载）
- 训练数据：`annotations/annotations_ffpp_sowaiba.json`（FF++ 16,751 + Sowaiba 4,000，源级剔除 20 个 FF++ 测试源，无类别下采样）
- 特征：vision `pooler_output`，1024 维，L2 归一化后建 FAISS 索引

## 检索库（knowledge_base/）

- 向量数：20,751；维度 1024；FAISS `IndexFlatIP`
- 文件：`faiss_index.bin`（82MB）、`metadata.pkl`（29MB）、`metadata_readable.json`（32MB）、`manifest.json`、`stats.json`
- 标签分布：FF-real 8,376；FF-FS 2,096；FF-DF 2,094；FF-NT 2,097；FF-F2F 2,088；Sowaiba-real 2,000；Sowaiba-fake 2,000

## 检索评估（R7，每集 480 帧，k=5，无 reranker）

| 测试集 | Acc | FAKE 召回 | REAL 召回 | Frame AUC | Video AUC |
|---|---:|---:|---:|---:|---:|
| FF++ | 0.8375 | 0.9333 | 0.7417 | 0.8773 | 0.9825 |
| CDF-v1 | 0.7354 | 0.8875 | 0.5833 | 0.7720 | 0.9164 |
| CDF-v2 | 0.6438 | 0.4833 | 0.8042 | 0.6832 | 0.6933 |
| DFDC | 0.6250 | 0.6000 | 0.6500 | 0.6590 | 0.7865 |
| WDF | 0.7312 | 0.5125 | 0.9500 | 0.7705 | 0.8848 |
| **Macro(5)** | **0.7146** | **0.6833** | **0.7458** | — | **0.8527** |

> 最终综合 winner 为 CLIP-LoRA（Macro Acc 0.7221 / Video AUC 0.8659）；SVD-Effort 在 CDF-v1/v2 与 FF++ 视频 AUC 上略优。

## 使用

```python
import sys
sys.path.insert(0, "deepfake_RAG")
from effort_detector import EffortDetector
import torch
model = EffortDetector()
model.load_state_dict(torch.load("ckpt_ffpp_sowaiba.pth", map_location="cpu"))
model.eval()
```

检索评估/建库流程见项目 `deepfake_RAG/build_db.py`、`scripts_run/retrieval_eval.py`。

## 文件

- `ckpt_ffpp_sowaiba.pth`
- `knowledge_base/`：FAISS 索引 + metadata + manifest
- `results/`：R7 对比报告与指标
