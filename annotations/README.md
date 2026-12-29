# annotations

| 文件 | 内容 |
|---|---|
| `annotations_all.json` | 全量 FF++ 标注（17,231，含测试源） |
| `annotations_build.json` | 建库标注（16,751，测试源已剔除，含专家 annotation） |
| `annotations_df40.json` | DF40 子集标注（2,000 条，8 方法 × 250，单图 prompt，Qwen2.5-VL-3B 生成；R1–R3） |
| `annotations_ffpp_df40.json` | FF++ + DF40 合并标注（16,752，1:1；DF40 2,000 fake + FF++ 6,376 fake + 8,376 real；R4） |
| `annotations_train_ffpp_df40.json` | 训练版（同合并版；R5 输入） |
| `audit_ffpp_df40/` | `audit_labels.py` 审计结果（R2） |

字段见 `interfaces/schemas/annotation.schema.json`。

## 2026-12-25 更新：DF40 被 Sowaiba 替换（按新要求）
- `annotations_sowaiba.json`：Sowaiba01/Deepfake 2,000 对（2,000 real + 2,000 fake），fake 双图 FS prompt，real REAL prompt，qwen3-vl-plus。
- `annotations_ffpp_sowaiba.json` / `annotations_train_ffpp_sowaiba.json`：**20,751** 条（FF++ 16,751 原样保留 + Sowaiba 4,000 增量，no-balance），审计 `audit_ffpp_sowaiba/`。
- 旧 `annotations_df40.json` / `annotations_ffpp_df40.json` / `annotations_train_ffpp_df40.json` 已弃用，仅留档。
