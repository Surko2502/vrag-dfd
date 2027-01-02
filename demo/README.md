# VRAG-DFD 本地演示系统

- 本地 UI：Flask（`http://127.0.0.1:7860`）
- 本地检索：winner `knowledge_base/ffpp_sowaiba_clip_lora`（若本地无 `models/clip/clip_lora_ffpp_sowaiba_merged` 则自动回退到 `ffpp_sowaiba_effort` + `ckpt_ffpp_sowaiba.pth`）
- 云端大模型：通过 SSH 启动 `/root/autodl-tmp/r5_work/demo/remote_worker.py`，默认模型
  `/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged`（当前默认模型；可用 `CLOUD_MODEL_PATH` 覆盖）

## 启动（推荐：在 UI 里配置）

只需一条启动命令：

```bash
python demo/app.py --host 127.0.0.1 --port 7860
```

浏览器打开 `http://127.0.0.1:7860`，展开页面顶部 **“云端模型与连接设置”**，填写/确认：
- 云端模型路径（默认 `/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged`）
- SSH 主机 / 端口 / 用户 / 密码（本地已有 `demo/ui_config.json` 会预填主机、端口、用户、模型路径和 Python 路径，首次只需输入密码）
- 云端 Python（默认 `/root/autodl-tmp/venv35/bin/python`）

点击 **“保存并重载模型”** 即可保存到本地 `demo/ui_config.json` 并在后台重新加载云端模型；之后再次启动只需 `python demo/app.py`，无需再设置环境变量。`demo/ui_config.json` 包含本地 SSH 配置（密码明文保存在本机），已加入 `.gitignore`，不会提交到 Git。

> 仍支持用环境变量 `CLOUD_SSH_HOST / CLOUD_SSH_PORT / CLOUD_SSH_USER / CLOUD_SSH_PASS / CLOUD_MODEL_PATH / CLOUD_PYTHON` 提供默认值；界面里保存后会持久化到 `demo/ui_config.json`。
>
> 命令行启动示例（Git Bash 注意 `MSYS_NO_PATHCONV=1`）：
> ```bash
> cd /d/VRAG-LLM-DFD
> MSYS_NO_PATHCONV=1 CLOUD_SSH_HOST=connect.westb.seetacloud.com CLOUD_SSH_PORT=52022 \
>   CLOUD_SSH_USER=root CLOUD_SSH_PASS='<password>' \
>   CLOUD_MODEL_PATH='/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged' \
>   python demo/app.py --host 127.0.0.1 --port 7860
> ```

- 浏览器打开 `http://127.0.0.1:7860`，上传一张人脸图即可；
- 首次访问会加载本地 CLIP-LoRA（CPU，几秒）并启动云端 vLLM 加载模型（约 1–2 分钟），页面右上角状态会显示 `ready`；
- 界面会展示：预测 verdict、大模型原始报告、top-k 检索证据（缩略图、相似度、标签、video_id、annotation）。
- 当前演示系统默认大模型已切换为 **Stage3 RFT + GRPO（unseen 4,817）合并模型**（`/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged`，实际指向 `/dev/shm/stage3_rft_grpo_unseen_merged`）；旧基座 Qwen2.5-VL-3B-Instruct 可通过 `CLOUD_MODEL_PATH` 临时切回。

## 当前演示模型（2027-01-02 切换为 GRPO）

演示系统按最新要求接入 **Stage3 RFT + GRPO（unseen 4,817）合并模型**（`/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged`）+ 固定 CLIP-LoRA top-5 检索：

| 候选 | RAG Macro Acc | Frame AUC | Video AUC | 说明 |
|---|---:|---:|---:|---|
| Stage3 RFT FoCT（此前默认） | 0.8079 | 0.8507 | **0.9274** | 综合指标最佳 |
| Stage3 Full RFT | 0.8037 | 0.8475 | 0.9202 | 未超过 Stage3 RFT |
| **Stage3 RFT + GRPO（当前演示模型）** | 0.8067 | 0.8469 | 0.9226 | 与 Full RFT 持平，与 RFT 差异很小 |
| Rerank-only 下游变体 | 0.8092 | **0.8610** | 0.9200 | Frame AUC 最高但 Video AUC 降、外部不稳 |

说明：云端的 `stage3_rft_grpo_unseen4817_merged` 目前是指向 `/dev/shm/stage3_rft_grpo_unseen_merged` 的软链接；若云端实例重启导致 `/dev/shm` 清空，需要用 HF 仓库 `Surko2609/VRAG-DFD-Stage3-RFT-GRPO-Unseen4817-Qwen3.5-2B-20270102` 的 adapter 重新合并或从持久化备份恢复。`demo/ui_config.json` 已指向该模型，检索保持 `knowledge_base/ffpp_sowaiba_clip_lora` 固定 top-5。

## 当前已验证状态（2026-12-25）

- 本地已下载 winner CLIP-LoRA merged 权重：`models/clip/clip_lora_ffpp_sowaiba_merged/`（sha256 `e2bf2543…` 与云端一致）。
- 已实测：上传 `data/test_frames/.../Deepfakes/c23/frames/613_685/040.png`，
  - 本地检索（`ffpp_sowaiba_clip_lora` / `clip` 骨干）：约 1.1s，返回 top-5 证据及可显示缩略图；
  - 云端基座 `Qwen2.5-VL-3B-Instruct`（vLLM over SSH）：约 6.5s，输出四段式报告，`verdict=FAKE`；
- Git Bash 启动示例（注意 `MSYS_NO_PATHCONV=1` 防止 `/root/...` 被转成 Windows 路径）：
  ```bash
  cd /d/VRAG-LLM-DFD
  MSYS_NO_PATHCONV=1 CLOUD_SSH_HOST=connect.westb.seetacloud.com CLOUD_SSH_PORT=52022 \
    CLOUD_SSH_USER=root CLOUD_SSH_PASS='<password>' \
    CLOUD_MODEL_PATH='/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged' \
    python demo/app.py --host 127.0.0.1 --port 7860
  ```
- 云端文件：`/root/autodl-tmp/r5_work/demo/remote_worker.py`（worker 代码）。
- 当前模型：`/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged`（Stage3 RFT FoCT checkpoint-4027 合并模型，全量 RFT 训练的起始模型）。
- 云端 worker 使用 `/root/autodl-tmp/venv35/bin/python`（Qwen3.5 环境），可用 `CLOUD_PYTHON` 覆盖；`demo/remote_worker.py` 已适配 Qwen3.5 的 `AutoProcessor` + `enable_thinking=False`。
