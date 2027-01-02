# 投毒实验

- `poison.py`：单配置语料投毒（错误标签/annotation）、证据投毒（翻转 top-k）、查询投毒（JPEG/模糊/噪声）。
- `run_poison_suite.py`：完整 sweep 脚本（缓存 clean 特征；3 类攻击 × 多比例/方向/种子 × none/threshold/consistency 防御；查询扰动 160 平衡子集）。
- `results/poison-v1/`：正式实验输出（`summary_all.json/jsonl`、`summary_threshold_tau05.json`、`representative/`；临时 `cache/`、`perturbed/` 已 gitignore）。
- 报告：`evaluation/results/reports/POISON_REPORT.md`。
- 配置模板：`configs/poison_corpus_label_flip.example.json`。
- 防御对照：none / threshold / consistency 已实现；reranker、provenance、late fusion 为后续扩展方向。
