# VRAG-DFD 实验各阶段用时汇总

统计时间：2027-01-02；数据来源：项目报告与云端训练/评估链日志（`/root/autodl-tmp/logs/`）。

## 1. Stage1 / Stage2 / Stage3 训练用时

| 阶段 | 版本 / 配置 | 训练用时 | 其他 |
|---|---|---:|---|
| Stage1 | cap8_bal，3 epoch | 6h15m | - |
| Stage1 | full85k+aug 1:1，1 epoch | 4h38m | - |
| Stage1 | full85k+aug+裁块续训，1 epoch | 4h43m | - |
| Stage1 | full85k+aug+裁块，3 epoch（补充） | 10h36m42s | 3.01 s/it |
| Stage1 | 外部 1000 对微调 1 epoch | 10m42s | - |
| Stage1 | 外部 1000 对微调 5 epoch | 52m47s | 2.53 s/it |
| Stage2 | CLIP-LoRA pilot（2,558 步） | 59m24s | - |
| Stage2 | CLIP-LoRA full（10,880 步，2 epoch） | 未在报告/日志中单列 | - |
| Stage2 | mixed（17,376 条，2 epoch） | 7h17m | 1.51 s/it；数据抽取/校验另约 42m |
| Stage2 | ext5（2,000 条 ×5 epoch，5,000 步） | 1h57m40s | 1.41 s/it |
| Stage3 | 旧 CLIP-LoRA RFT（2,560 prompts） | 2h27m14s | 采样 5,250s（约 87m） |
| Stage3 | RFT FoCT（1,500 prompts，checkpoint-4027） | 1h38m47s | 采样约 38m01s；build 5s |
| Stage3 | DPO 对照（失败，不采用） | 52m41s | 3.56 s/it |
| Stage3 | Full RFT（8,679 prompts，checkpoint-8723） | 3h32m23s | 采样约 3h19m34s；build 15s |
| Stage3 | RFT + GRPO（unseen 4,817，checkpoint-4817） | 13h40m49s | 10.22 s/it；1 epoch 4,817 步 |

## 2. 完整评估链用时（full480 × 5 集，vLLM RAG + shortQA）

| 模型 | 合并 | RAG vLLM 生成 | RAG rescore | ShortQA vLLM | ShortQA rescore | 评估总计（合并后） |
|---|---:|---:|---:|---:|---:|---:|
| Stage2 ext5 | 1m07s | 2h30m04s | 10m20s | - | - | 约 2h41m32s |
| Stage3 RFT (1,500) | 1m15s | 42m49s | 10m22s | 2m23s | 5m44s | RAG 54m28s + shortQA 8m09s |
| Stage3 DPO | 1m12s | 1h18m49s | 3m36s | 2m29s | 6m01s | 约 1h32m11s |
| Stage3 Full RFT | 1m21s | 44m36s | 10m21s | 2m24s | 5m43s | 约 1h04m29s |
| Stage3 RFT+GRPO (unseen 4,817) | 1m12s | 47m33s | 10m26s | 2m37s | 6m38s | 约 1h08m28s |

补充：
- Stage3 RFT 整条链（采样 + 训练 + 合并 + RAG eval）17:07:19–20:19:27，约 3h12m；另 shortQA 评估 8m09s。
- Stage3 Full RFT 整条链 00:01:52–07:59:20，约 7h57m28s（含采样、训练、合并、RAG+shortQA 评估）。
- Stage3 RFT+GRPO 训练墙钟约 13h44m（含加载启动），其中 train_runtime 13h40m49s；训练后评估链 02:54:18–04:02:46，约 1h08m28s。
- 其他下游评估：rerank+自适应 top-k 链 51m14s；rerank-only 链 55m11s。

## 3. 外部检测器基线对照（2027-01-01）

| 方法 | 评估设置 | 用时记录 |
|---|---|---|
| M2F2-Det（HF full ckpt densenet121 分支） | 5×480，单 GPU | 未单独记录日志（分钟级） |
| M2F2 stage1 densenet121 补测 | 5×480，单 GPU | 约 2m55s（每集约 34s，含加载另计） |
| KFD / LVLM-DFD | 5×480，单 GPU | 约 5 分钟量级（未单独记录总时长） |
| χ²-DFD / X2-DFD（LoRA + 双专家） | 5×480，单 GPU | 约 8 分钟量级（run 起始 16:16:57，五集完整输出） |

注：基线对照只评估检测分数（不生成完整解释文本），因此时间为检测推理时间，不含可解释性生成。
