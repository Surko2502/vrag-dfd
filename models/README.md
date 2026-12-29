# 模型

| 目录 | 内容 |
|---|---|
| `qwen/Qwen2.5-VL-3B-Instruct/` | MLLM 基座（三段训练/评估） |
| `clip/ckpt_best.pth` | SVD-CLIP EffortDetector（1024-d 检索特征） |
| `clip/clip-vit-large-patch14/` | 纯 CLIP 原模型（本地，1.6GB；Effort/LoRA 底座） |

> 训练产出的 LoRA/merged 模型在云端 `output/stage_*_output/` 或 HF 私有仓库，不放在这里。
