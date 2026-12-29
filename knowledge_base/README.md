# 知识库（FKD）

| 目录 | 内容 | 特征 |
|---|---|---|
| `ffpp_effort/` | FF++ 构建集，16,751 向量 | SVD-Effort（最佳检索结果来源） |
| `ffpp_clip/` | FF++ 构建集，16,751 向量 | 纯 CLIP |
| `future/` | 预留：DF40 增量 FKD / 新版本 | 待 P2 构建 |

每个库包含 `faiss_index.bin`、`metadata.pkl`、`metadata_readable.json`、`stats.json`；格式见 `interfaces/schemas/kb_manifest.schema.json`。
