# Qwen3.5-2B 阶段训练与评估脚本

本目录保存 2026-12-28 至 2026-12-29 复现实验使用的脚本副本，原始运行环境在云端 `/root/autodl-tmp/work/`，数据集与权重在云端 `/root/autodl-tmp/` 或 HuggingFace 私有仓库。

## 文件对应

| 脚本 | 用途 |
|---|---|
| `stage2_qwen35_mixed.sh` | Stage2 mixed：17,376 条混合 F-CoT + 短问答回放，2 epoch |
| `stage2_ext5_train.sh` | Stage2 ext5：外部四集 F-CoT 2,000 条单独继续微调 5 epoch |
| `stage3_rft_ext5_train.sh` | Stage3 RFT：从 Stage2 ext5 初始化，混合 RFT SFT 1 epoch |
| `vllm_rft_gen_stage3.py` | Stage3 vLLM N=4 候选采样（1,500 prompts） |
| `build_stage3_rft_sft.py` | RFT 候选过滤与混合 SFT 数据构造 |
| `merge_stage2_ext5.py` | 合并 LoRA adapter 为完整模型（供 vLLM 评估） |
| `build_rag_eval_full480.py` | 外部四集 480 帧 × 5 集 RAG 评估输入构造 |
| `compute_stage2_mixed_metrics.py` / `compute_stage2_ext5_metrics.py` / `compute_stage3_rft_metrics.py` | 对应阶段指标计算 |
| `run_stage2_ext5_all.sh` / `run_stage3_rft_all.sh` | 云端训练+合并+评估自动链脚本 |

## 说明

- 脚本中的路径均为云端绝对路径（`/root/autodl-tmp/...`、`/dev/shm/...`），本地或新云实例运行时需按实际路径修改。
- 所有脚本不包含 API Key、SSH 密码、HF Token 等凭据，凭据通过环境变量或外部配置注入。
- F-CoT 生成与后处理脚本见 `data/fcot_qwen35_plus/generation/`。
