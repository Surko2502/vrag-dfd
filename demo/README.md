# VRAG-DFD 本地演示系统

- 本地 UI：Flask（`http://127.0.0.1:7860`）
- 本地检索：winner `knowledge_base/ffpp_sowaiba_clip_lora`（若本地无 `models/clip/clip_lora_ffpp_sowaiba_merged` 则自动回退到 `ffpp_sowaiba_effort` + `ckpt_ffpp_sowaiba.pth`）
- 云端大模型：通过 SSH 启动 `/root/autodl-tmp/r5_work/demo/remote_worker.py`，默认模型
  `/root/autodl-tmp/models/stage3_rft_fcot_merged`（当前默认模型；可用 `CLOUD_MODEL_PATH` 覆盖）

## 启动

```bash
set CLOUD_SSH_HOST=connect.westb.seetacloud.com
set CLOUD_SSH_PORT=52022
set CLOUD_SSH_USER=root
set CLOUD_SSH_PASS=<password>
set CLOUD_MODEL_PATH=/root/autodl-tmp/models/stage3_rft_fcot_merged
python demo/app.py --host 127.0.0.1 --port 7860
```

- 浏览器打开 `http://127.0.0.1:7860`，上传一张人脸图即可；
- 首次访问会加载本地 CLIP-LoRA（CPU，几秒）并启动云端 vLLM 加载基座模型（约 1–2 分钟），页面右上角状态会显示 `ready`；
- 界面会展示：预测 verdict、大模型原始报告、top-k 检索证据（缩略图、相似度、标签、video_id、annotation）。
- 当前默认大模型已切换为 **Stage3 RFT FoCT 合并模型**（`/root/autodl-tmp/models/stage3_rft_fcot_merged`，即全量 RFT 训练的起始模型）；旧基座 Qwen2.5-VL-3B-Instruct 可通过 `CLOUD_MODEL_PATH` 临时切回。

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
    CLOUD_MODEL_PATH='/root/autodl-tmp/models/stage3_rft_fcot_merged' \
    python demo/app.py --host 127.0.0.1 --port 7860
  ```
- 云端文件：`/root/autodl-tmp/r5_work/demo/remote_worker.py`（worker 代码）。
- 当前模型：`/root/autodl-tmp/models/stage3_rft_fcot_merged`（Stage3 RFT FoCT checkpoint-4027 合并模型，全量 RFT 训练的起始模型）。
- 云端 worker 使用 `/root/autodl-tmp/venv35/bin/python`（Qwen3.5 环境），可用 `CLOUD_PYTHON` 覆盖；`demo/remote_worker.py` 已适配 Qwen3.5 的 `AutoProcessor` + `enable_thinking=False`。
