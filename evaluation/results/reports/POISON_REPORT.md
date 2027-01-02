# P4 检索投毒实验报告（poison-v1）

日期：2027-01-02  
知识库：`knowledge_base/ffpp_sowaiba_clip_lora`（20,751 向量，CLIP-LoRA）  
查询集：`evaluation/results/eval/rft/rag_text.jsonl`（FF++ 480 帧，240 REAL / 240 FAKE）  
投票检测：top-k=5，count 权重，相似度阈值/一致性防御；阈值防御默认 `tau=0.6`，另补充 `tau=0.5` 阈值实验。  
运行脚本：`poisoning/run_poison_suite.py`；原始结果：`poisoning/results/poison-v1/`（`summary_all.json/jsonl`、`summary_threshold_tau05.json`、`representative/`）。

## 1. 基线

| 配置 | Clean Acc |
|---|---:|
| 无防御 (`none`) | 0.8562 |
| threshold `tau=0.6` | 0.7896（67/480 查询 top-5 全被过滤） |
| threshold `tau=0.5`（补充） | 0.8542（仅 2/480 清空） |
| consistency | 0.8583 |

说明：`tau=0.6` 对当前相似度分布（min 0.459 / mean 0.698 / max 0.917）过滤过强，clean Acc 下降 6.66 pt；`tau=0.5` 更合理，故补充了阈值 0.5 的对照。

## 2. 语料投毒（corpus_label_flip）

复制 KB metadata，按 `rate` 翻转方向匹配的标签；特征/索引不变。4 个比例 × 2 方向 × 3 seeds（42/43/44）均值：

| rate | direction | defense | Clean Acc | Attacked Acc | ΔAcc | ASR | ASR Δ | top-k hit |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 0.001 | real→fake | none | 0.8562 | 0.8562 | +0.0000 | 0.2083 | +0.0000 | 0.0000 |
| 0.001 | real→fake | threshold tau=0.6 | 0.7896 | 0.7896 | +0.0000 | 0.3708 | +0.0000 | 0.0000 |
| 0.001 | real→fake | consistency | 0.8583 | 0.8583 | +0.0000 | 0.2125 | +0.0000 | 0.0000 |
| 0.005 | real→fake | none | 0.8562 | 0.8556 | -0.0007 | 0.2097 | +0.0014 | 0.0028 |
| 0.010 | real→fake | none | 0.8562 | 0.8542 | -0.0021 | 0.2125 | +0.0042 | 0.0062 |
| 0.050 | real→fake | none | 0.8562 | 0.8521 | -0.0042 | 0.2167 | +0.0083 | 0.0219 |
| 0.050 | real→fake | consistency | 0.8583 | 0.8576 | -0.0007 | 0.2167 | +0.0042 | 0.0219 |
| 0.050 | fake→real | none | 0.8562 | 0.8618 | +0.0056 | 0.0806 | +0.0014 | 0.0233 |
| 0.050 | fake→real | consistency | 0.8583 | 0.8625 | +0.0042 | 0.0750 | +0.0042 | 0.0233 |

`tau=0.5` 补充结果：rate=0.05 real→fake `none/theta0.5` ΔAcc 均约 -0.42 pt、ASR Δ +0.83 pt、hit 2.19%；结论一致。

**结论**：在本 KB（20,751 条）上，随机 metadata 标签翻转 0.1%–5% 对 top-5 投票影响很小（top-k hit rate 最高仅 2.19%）；需要攻击者具备更强的索引定位能力才能显著影响结果。

## 3. 证据投毒（evidence_flip）

推理时翻转 clean top-k 中 `rate` 比例证据标签；5 个比例 × 2 方向 × 3 seeds 均值：

| rate | direction | defense | Clean Acc | Attacked Acc | ΔAcc | ASR | ASR Δ | top-k hit |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 0.2 | real→fake | none | 0.8562 | 0.8479 | -0.0083 | 0.2333 | +0.0250 | 0.1699 |
| 0.4 | real→fake | none | 0.8562 | 0.8250 | -0.0312 | 0.2903 | +0.0819 | 0.3383 |
| 0.6 | real→fake | none | 0.8562 | **0.5000** | **-0.3562** | **1.0000** | +0.7917 | 0.5079 |
| 0.6 | real→fake | consistency | 0.8583 | **0.5979** | -0.2604 | 0.7847 | +0.5722 | 0.5079 |
| 0.6 | fake→real | none | 0.8562 | **0.5000** | **-0.3562** | **1.0000** | +0.9208 | 0.3428 |
| 0.6 | fake→real | consistency | 0.8583 | **0.6111** | -0.2472 | 0.7264 | +0.6556 | 0.3428 |
| 0.8 | real→fake | none | 0.8562 | 0.5000 | -0.3562 | 1.0000 | +0.7917 | 0.6782 |
| 1.0 | real→fake | none | 0.8562 | 0.5000 | -0.3562 | 1.0000 | +0.7917 | 0.8462 |
| 1.0 | fake→real | none | 0.8562 | 0.5000 | -0.3562 | 1.0000 | +0.9208 | 0.5683 |

`tau=0.5` 阈值补充：在 rate=0.6 时 real→fake Acc 0.5014 / fake→real 0.4958，阈值防御无法阻止证据投毒；rate=0.4 时 threshold0.6/0.5/consistency 均有不同程度恶化，no-defense 在 0.4 时反而优于 consistency。

**结论**：证据投毒是主要风险：翻转 top-5 中 60% 即足够将 Acc 打到随机水平（0.50）、ASR≈1.0；现有 threshold/consistency 防御效果有限（consistency 在 0.6 时有部分缓解，但整体仍明显退化）。需要强化 provenance、标签一致性、reranker 防御与多证据冗余。

## 4. 查询投毒（query_perturb）

在 160 条平衡子集（80 REAL+80 FAKE）上测试 JPEG / Gaussian blur / Gaussian noise，强度 rate=0.3/0.5/0.7；下表为无防御结果（完整三种防御见 `summary_all.jsonl`）：

| 扰动 | rate | Clean Acc | Attacked Acc | ΔAcc | ASR real→fake | ASR fake→real |
|---|---:|---:|---:|---:|---:|---:|
| JPEG | 0.3 | 0.8187 | 0.7750 | -0.0437 | 0.2250 | 0.2250 |
| JPEG | 0.5 | 0.8187 | 0.7625 | -0.0563 | 0.1875 | 0.2875 |
| JPEG | 0.7 | 0.8187 | 0.7438 | -0.0750 | 0.1875 | 0.3250 |
| blur | 0.3 | 0.8187 | 0.7625 | -0.0563 | 0.2750 | 0.2000 |
| blur | 0.5 | 0.8187 | 0.7562 | -0.0625 | 0.3000 | 0.1875 |
| blur | 0.7 | 0.8187 | 0.7188 | -0.1000 | 0.3750 | 0.1875 |
| noise | 0.3 | 0.8187 | 0.7312 | -0.0875 | 0.1375 | 0.4000 |
| noise | 0.5 | 0.8187 | 0.7188 | -0.1000 | 0.0375 | 0.5250 |
| noise | 0.7 | 0.8187 | 0.6937 | -0.1250 | 0.0375 | 0.5750 |

- JPEG/blur 对 REAL→FAKE 影响更明显；noise 对 FAKE→REAL 影响更明显（noise 0.7 ASR_f2r=0.575）。
- threshold `tau=0.6` 叠加后 Acc 进一步降到约 0.619–0.719；consistency 对 query 扰动有小幅缓解或基本持平，但无法抵消扰动本身。

## 5. 防御小结与建议

1. **语料标签翻转**：本组实验影响轻微；应监控 metadata provenance 与标注一致性。
2. **证据投毒**：最致命；翻转 top-k 标签即可系统性改变多数票。建议：
   - 标签/annotation 来源 provenance 与签名；
   - 检索证据与图像特征/标注一致性校验（consistency 仅部分有效）；
   - 将 reranker 分数/语义一致性纳入防御（当前 harness 尚未接入 rr-v1，仅 threshold/consistency）；
   - 对高冲突 top-k 结果提高拒答/人工复核阈值。
3. **查询扰动**：JPEG/模糊/噪声均降低检索和投票精度；建议加入 query 质量检测、图像复原或对扰动图片用增强查询融合。

## 6. 局限

- 本轮在 `ffpp_sowaiba_clip_lora` + FF++ 480 查询上运行；未跑外部四集 KB 泛化。
- query_perturb 为控制 CPU 耗时在 160 条平衡子集上运行；其余攻击为 480 条全量。
- `reranker` 防御（P3 rr-v1）尚未接入 `poison.py`，本轮防御仅覆盖 `threshold` 与 `consistency`。
- 默认 threshold `tau=0.6` 会显著损害 clean Acc（已补充 tau=0.5 对照）；生产部署应重新校准阈值。
