# F-CoT 冲突样本审计报告（全量 8,679 条）

> 数据侧（P2 黎坤朗）· 2026-12-29
> 配套产物：`data/fcot_qwen35_plus/conflict_registry.jsonl`（逐条登记）、`conflict_audit.json`（汇总）、
> `data/fcot_qwen35_plus/generation/audit_conflict.py`（可复算脚本）。
> 输入：HF 数据集 `Surko2609/VRAG-DFD-Stage2-FCoT-Qwen3-VL-Plus-20261228` 的
> `fcot_qwen35_plus_ffpp_balanced.jsonl`、`fcot_qwen35_plus_ext2000.jsonl`，以及仓库内 `generation_manifest.jsonl`。

---

## 0. 一句话结论

原来只统计了「外部 2,000 条里 541 条冲突（27.1%）」；这次对**全部 8,679 条有效 F-CoT**做同样的审计，
发现 **FF++ 里也有 541 个唯一 id 冲突（8.1%）**——两类合计 **1,082 / 8,676（12.47%）**。
冲突不是外部集特有的现象；放进 Stage2 mixed 的 F-CoT 部分（12,816 行）里，**1,207 行（9.4%）是冲突样本**，
此前其中 FF++ 的 666 行没有任何标记（`generation_manifest.jsonl` 的 `retrieval_conflict` 对 FF++ 全是 null）。

---

## 1. 背景：原来统计了什么

- `postprocess_fcot.py` 只在**外部四集**（cdf_v1 / cdf_v2 / dfdc / wdf，共 2,000 条）上统计：
  `labs = [ref.label]`，`nf = 非 "real" 的个数`，若 `("FAKE" if nf>=3 else "REAL") != label` 则 `ext_conflict += 1`。
- 结果写进 `generation_manifest.jsonl` 的 `retrieval_conflict` 字段：外部 2,000 条里 `True` **541**、`False` **1459**；
  **FF++ 6,719 行全是 `null`**（从未统计）。
- `README` 的结论只写了「外部 2,000 条中 541 条（27.1%）」。

---

## 2. 方法（可复算）

发布的 F-CoT jsonl 里没有 `refs.label` 字段，但 user 文本中每条 `[Reference k]` 的注记有稳定的两类标记：

| 注记首行 | 判为参考的标签 | 出现 |
|---|---|---|
| `Manipulated Regions:` 或含 `Forgery Artifacts` | Fake 型 | FF++ / 外部相同 |
| `Indicators of Authenticity:` | Real 型 | FF++ / 外部相同 |

对每条样本数 top-5 参考的 F/R 个数：**≥3 为多数票**（同原 `postprocess` 的阈值规则），多数票 ≠ 真标签（manifest 的 `label`）记为冲突。
**方法校验**：外部 2,000 条上本方法推出的 conflict 与原 `manifest.retrieval_conflict` **2000/2000 一致**（0 分歧）。

- FF++ 用 `fcot_qwen35_plus_ffpp_balanced.jsonl`（10,816 行）**按 id 去重**得 6,679 个唯一 id（balanced 对 REAL 做过过采样）；
- 外部用 `fcot_qwen35_plus_ext2000.jsonl`（2,000 行）。

---

## 3. 全量结果

### 3.1 总表

| 范围 | 唯一 id | 可判多数票 | 冲突 | 冲突率 |
|---|---:|---:|---:|---:|
| FF++（balanced 去重） | 6,679 | 6,676 | **541** | **8.10%** |
| 外部四集（ext2000） | 2,000 | 2,000 | **541** | **27.05%** |
| **全部** | **8,679** | **8,676** | **1,082** | **12.47%** |

> 3 条不可判（`?F?RR` / `?FR?R` / `??FRR`，全是 gold=FAKE）：它们的参考注记是「卡通插画、分析失败、两图相同」之类的非标准文字，
> 没有 F/R 标记 → 多数票未知。id：`ff_5942`、`ff_5474`、`ff_2944`。

### 3.2 按数据集 / 真标签

| 维度 | FF++ | ext 合计 | cdf_v1 | cdf_v2 | dfdc | wdf |
|---|---:|---:|---:|---:|---:|---:|
| 冲突数 | 541 | 541 | 122 | 103 | 189 | 127 |

| 真标签 | FF++ 冲突 | 外部冲突 | 合计 |
|---|---:|---:|---:|
| REAL | 39 | 264 | 303 |
| FAKE | **502** | 277 | **779** |

- FF++：冲突的 **92.8% 是 FAKE 被检索成 REAL 多数**（502/541），是「真伪造被检索证据洗白」的方向。
- 外部：两个方向几乎各半（REAL 264 / FAKE 277）。

### 3.3 冲突的形态（top-5 里多数票有多强）

- FF++（541）：`RRRRR`（全票 REAL，gold FAKE）185；`RRRRF` 158；`RRRFF` 157；`FFFRR` 21；`FFFFR` 10；`FFFFF` 8；另有 2 条 4R+1 未知。
- 外部（541）：`RRRRR`（gold FAKE）187；`FFFFF`（gold REAL）185；`RRRRF` 57；`FFFFR` 43；`FFFRR` 36；`RRRFF` 33。
- 即：**大量冲突是 5-0 一致地指错**（FF++ 185、外部 372 条全票冲突），不是 3-2 的勉强多数。

### 3.4 进入 Stage2 mixed 数据后的行数

Stage2 mixed（17,376 条）的 F-CoT 部分 = FF++ balanced 10,816 行 + ext2000 2,000 行 = **12,816 行**：

| 部分 | 行数 | 其中冲突行 |
|---|---:|---:|
| FF++ balanced（REAL 过采样） | 10,816 | **666** |
| 外部四集 | 2,000 | **541** |
| **合计** | **12,816** | **1,207（9.4%）** |

> 行数多于唯一 id 数，是因为 balanced 把 REAL 类重复采样（冲突 id 里的 REAL 也一同被重复）。

---

## 4. 生成文本有没有真的「拒绝检索噪声」？（关键词抽查，仅外部 541）

生成时的监督约束（`generation/gen_fcot_qwen.py`）明确要求：检索与视觉/真标签冲突时，「explicitly identify the conflicting reference(s) as retrieval noise / unreliable evidence and reject them」。

用一个**否定感知的关键词口径**（同句含 `noise`、且含 reject/unreliable/flag/ignore/disregard/… 之类的拒绝词、且不是 `no retrieval noise` 这类否定句）统计：

| 组 | 命中 | 比例 |
|---|---:|---:|
| 冲突 541 | **353** | **65.2%** |
| 非冲突 1,459 | 389 | 26.7% |

- 冲突组的例子：`Therefore, the RAG evidence must be rejected as retrieval noise.`（ext_0001）；`Thus, the RAG evidence is unreliable and constitutes retrieval noise.`（ext_0010）。
- **没有命中这个词面口径的 188 条冲突样本，不少其实也在拒绝，只是换了说法**——例如 ext_0016「overriding misleading RAG matches」、
  ext_0020「the RAG annotations must be rejected as unreliable」。所以 65.2% **不是**「只有 65% 的样本拒了」，只是词面口径的下界。
- 非冲突组的命中来自对个别参考的合理质疑（如 Reference 3 与场景不符），不代表误标。
- **结论**：词面抽查说明「拒绝检索噪声」的表述在冲突样本里大量存在，但不能代替语义/人工的忠实度评估。
- **必须声明的混杂**：生成 API 调用时的 user 末尾附了 `[Ground-Truth Supervision Constraint]`（给出真标签并指示冲突时拒绝检索报告）；
  发布的 jsonl 里不含这段文字，但生成过程是有真标签监督的——因此这些 F-CoT 的「批判」是**被真标签引导出来的**，不等于模型独立识别出了噪声。

---

## 5. 交付物与使用建议

| 产物 | 内容 |
|---|---|
| `data/fcot_qwen35_plus/conflict_registry.jsonl` | **8,679 行**，每行：`id, dataset, gold, refs_top5, n_fake_ref, n_real_ref, n_unknown_ref, majority, conflict(null/true/false), manifest_conflict, n_rows_in_dataset_file, verdict_ok` |
| `data/fcot_qwen35_plus/conflict_audit.json` | 汇总（按范围/数据集/真标签/形态） |
| `data/fcot_qwen35_plus/generation/audit_conflict.py` | 生成以上两份文件的脚本（带路径参数；可复算） |
| 本报告 | 口径、数字、例子、限制 |

**怎么用**：
1. **Stage3 RFT / DPO 的采样加权**：现在可以直接用 registry 的 `conflict=true` 覆盖 **FF++ 的 541 个唯一 id**（原来只对外部 541 有标记）；建议冲突样本加权与外部集分开统计。
2. **Stage2 mixed 复核**：若按冲突加权/重采样，先看 §3.4：现有 mixed 里已有 1,207 行冲突（9.4%），不要重复叠加。
3. **评测**：可把 1,082 个冲突 id 当成「冲突专项子集」报 Acc/拒绝率——但要用模型自己生成的输出评，不能用本表的 `verdict_ok`（它只表示 F-CoT 文本的 `<verdict>` 与 gold 一致，all 8,676 均一致，因为生成时给了真标签）。

---

## 6. 限制

1. 多数票只看 **top-5 参考的注记类型**（由文本标记推断），不是检索时的真实 label 元数据；在外部 2,000 上与 manifest 2000/2000 一致，但 FF++ 无 manifest 字段可校，只能靠同一标记法。
2. 3 条 FF++ 样本不可判（卡通图的非标准注记），已列出 id，未计入 1,082。
3. 「拒绝检索噪声」的词面命中率（65.2% / 26.7%）只是启发式，不是人工/语义评估；非冲突组的命中也不是错误。
4. 生成时有 Ground-Truth Supervision Constraint（§4 末尾），F-CoT 的批判文本不等价于模型的独立识别能力。
5. 本报告没有改任何原始 jsonl；registry 是旁路文件（sidecar）。
