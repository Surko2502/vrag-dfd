# 结题答辩 Q&A 与口径清单（2027-01-02）

## 核心口径

1. **最终检测模型**
   - 综合最佳 RAG 模型：Stage3 RFT FoCT（checkpoint-4027），RAG Macro Acc 0.8079 / Frame AUC 0.8507 / Video AUC 0.9274；外部四集 0.7729 / 0.8203 / 0.9121。
   - Stage3 Full RFT：0.8037 / 0.8475 / 0.9202；Stage3 RFT+GRPO (unseen 4,817)：0.8067 / 0.8469 / 0.9226；二者均未超过 Stage3 RFT。
   - DPO 对照失败（输出循环、解析失败），仅作负结果。

2. **为什么演示系统用 GRPO？**
   - 按最新要求在 2027-01-02 将演示系统切换到 Stage3 RFT+GRPO 合并模型（`/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged`），检索保持 CLIP-LoRA top-5。
   - 指标对比：RFT 综合最优，GRPO 与其差距很小（Acc -0.12 pt，Frame -0.38 pt，Video -0.48 pt）；演示用于展示微调后的 GRPO 模型，论文主表仍应以 RFT 为准，需明确说明。

3. **为什么基线 AUC/Acc 看起来偏低？**
   - 统一用项目现有裁剪图，未严格复现 DeepfakeBench 人脸对齐/关键点裁剪；FF++ 全帧 dlib scale1.3，外部四集复用已有 224/256 裁剪图 resize 到 224。
   - M2F2 使用官方 HF 全量 checkpoint 的 densenet121 检测分支，官方 Google Drive detector-only EfficientNet-B4 权重未验证；补充社区 stage1 densenet121 权重结果更低。
   - 结论应表述为“同一裁剪图、同一评估协议下的相对对照”，不要当严格的论文复现值。

4. **投毒实验结论**
   - 知识库 `ffpp_sowaiba_clip_lora`，FF++ 480 查询，top-5 count 投票，Clean Acc 0.8562。
   - 语料标签翻转 0.1–5% 影响很小（5% 时 ΔAcc -0.42 pt，top-k 命中 2.19%）。
   - 证据投毒最危险：top-k 60% 翻转即 Acc 0.50、ASR 1.0；threshold/consistency 防御有限。
   - 查询扰动 JPEG/blur/noise 使 Acc 降 4.4–12.5 pt；noise 对 FAKE→REAL 影响最大。
   - 报告：`POISON_REPORT.md`。

5. **忠实度评估（faith-v1，已完成修正输入后的 LLM-as-a-Judge）**
   - 2027-01-02 修正：改用实际 GRPO 评估输入（每条固定 5 条 Reference），重建 160 条分层样本；此前误用 rerank 输入包（3/6 条 Reference）的旧 judge 分数已作废。
   - Codex GPT-6 两轮独立 judge A/B 各 160 条、0 错误；A/B 平均二次加权 κ=0.5566。
   - 均值：visual_grounding 3.419/3.400；rag_citation **4.631/4.581**；conflict_handling 3.994/4.056；verdict_consistency 3.231/3.875；hallucination **2.700/3.219**。
   - 结论：rag_citation 实际较高；短板是 hallucination 和 verdict_consistency。
   - 快速 citation-constrained prompt mitigation：客观审计错误 similarity 14.38%→9.38%、条数声称 7.50%→5.63%，但 judge 复评无稳定提升（Judge A 多数小幅+0.03~+0.04；Judge B rag -0.094/verdict -0.131/halluc -0.144）；需引用校验后处理/定向监督训练。
   - 口径：LLM-as-a-Judge，非人工标注（human_annotators=0）。
   - 报告：`evaluation/results/faithfulness/faith-v1/report.md`、`mitigation/report.md`。

6. **Rerank / 自适应 top-k**
   - 固定 top-5（相似度）基线 Macro Acc 0.8079 / Frame 0.8507 / Video 0.9274；
   - rr-v1+自适应：Acc 0.8150 / Frame 0.8465 / Video 0.9181（外部 DFDC Video 下降明显）；
   - 只 rerank 固定 top-5：0.8092 / 0.8610 / 0.9200；
   - 实际部署建议：FF++ 可启用 rr-v1+自适应，外部建议自适应或保持固定 top-5。

7. **演示系统解析错误如何解决？**
   - 现象：`UNPARSED`；原因是 GRPO 输出在 `max_tokens=512` 时在 `<verdict>` 前被截断；
   - 修复：`demo/app.py` 默认 `max_tokens=2048`（`DEMO_MAX_TOKENS` 可覆盖）；本地实测输出 `<verdict>Real</verdict>`，约 21s；
   - 注意：若云端实例重启导致 `/dev/shm` 清空，需从私有 HF 仓库 `Surko2609/VRAG-DFD-Stage3-RFT-GRPO-Unseen4817-Qwen3.5-2B-20270102` 恢复 Adapter 并重新合并到 `/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged`。

## 可能追问

- **为什么不使用更大模型？** 资源限制（单卡 24GB / 5 天窗口）与项目目标是验证 RAG + F-CoT + 弱监督可解释检测流水线；Qwen3.5-2B 支持单卡训练/推理。
- **GRPO 为什么没提升？** 奖励饱和/任务简单（RFT 已接近当前数据上限），Full RFT/GRPO 均未超过 RFT；已作为消融和负结果记录。
- **数据泄漏？** FF++ 测试按 20 个源级剔除，外部四集训练/测试按视频排除；五集各 480 帧。
- **忠实度低是不是模型没用？** 检测 AUC/Acc 正常，但解释对检索报告细节的引用不可靠是实际短板；这是可解释检测系统中“检测与解释解耦”的常见问题，需要引用约束/校验与人工小样本复核。
- **投毒防御怎么补？** provenance/标签一致性/reranker 分数融合/高冲突拒答是后续方向；当前 threshold/consistency 只是基线。
