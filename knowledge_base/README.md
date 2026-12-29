# 知识库（FKD）

> 2026-12-29 更新：最终库改为 **FF++ + Sowaiba**（20,751 条）下的两套同源库，与 `PROGRESS.md §1.2` 一致。
> 向量与索引文件不入 Git（约 492 MB）；见 `PROGRESS.md §3.5` 的本地/云端/HF 位置，或用 `deepfake_RAG/build_db.py` 重建。

| 目录 | 向量数 | 特征 | 状态 |
|---|---:|---|---|
| `ffpp_sowaiba_clip_lora/` | 20,751 | CLIP-LoRA（ViT-L/14 + LoRA r=16/α=32） | **winner，交 P3** |
| `ffpp_sowaiba_effort/` | 20,751 | SVD-Effort（`ckpt_ffpp_sowaiba.pth`） | 对照 |
| `ffpp_effort/` | 16,751 | SVD-Effort（旧 `ckpt_best.pth`） | 旧基线，无 manifest |
| `ffpp_clip/` | 16,751 | 纯 CLIP | 历史参考，不交 P3 |

每个库包含 `faiss_index.bin`、`metadata.pkl`、`metadata_readable.json`、`manifest.json`、`stats.json`；
格式见 `interfaces/schemas/kb_manifest.schema.json`。两套 Sowaiba 库均 1024 维、FAISS `IndexFlatIP`、各 20,751 向量。
同源约束：`manifest.checkpoint` 必须等于使用方的 `model_path`；`FKD_REPORT.md` 见 `evaluation/results/reports/`。
