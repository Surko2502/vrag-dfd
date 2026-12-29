# VRAG-DFD 本地演示系统

- 本地 UI：Flask（`http://127.0.0.1:7860`）
- 本地检索：winner `knowledge_base/ffpp_sowaiba_clip_lora`（若本地无 `models/clip/clip_lora_ffpp_sowaiba_merged` 则自动回退到 `ffpp_sowaiba_effort` + `ckpt_ffpp_sowaiba.pth`）
- 云端大模型：通过 SSH 启动 `/root/autodl-tmp/r5_work/demo/remote_worker.py`，默认模型
  `/root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct`（可用 `CLOUD_MODEL_PATH` 切换为后续微调模型）

## 启动

```bash
set CLOUD_SSH_HOST=connect.nmb2.seetacloud.com
set CLOUD_SSH_PORT=44656
set CLOUD_SSH_USER=root
set CLOUD_SSH_PASS=<password>
set CLOUD_MODEL_PATH=/root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct
python demo/app.py --host 127.0.0.1 --port 7860
```

- 浏览器打开 `http://127.0.0.1:7860`，上传一张人脸图即可；
- 首次访问会加载本地 CLIP-LoRA（CPU，几秒）并启动云端 vLLM 加载基座模型（约 1–2 分钟），页面右上角状态会显示 `ready`；
- 界面会展示：预测 verdict、大模型原始报告、top-k 检索证据（缩略图、相似度、标签、video_id、annotation）。
- 当前大模型接的是**未训练的基座 Qwen2.5-VL-3B-Instruct**，报告质量有限；后续将 `CLOUD_MODEL_PATH` 指向微调后的 merged RFT 模型即可切换。

## 当前已验证状态（2026-12-25）

- 本地已下载 winner CLIP-LoRA merged 权重：`models/clip/clip_lora_ffpp_sowaiba_merged/`（sha256 `e2bf2543…` 与云端一致）。
- 已实测：上传 `data/test_frames/.../Deepfakes/c23/frames/613_685/040.png`，
  - 本地检索（`ffpp_sowaiba_clip_lora` / `clip` 骨干）：约 1.1s，返回 top-5 证据及可显示缩略图；
  - 云端基座 `Qwen2.5-VL-3B-Instruct`（vLLM over SSH）：约 6.5s，输出四段式报告，`verdict=FAKE`；
- Git Bash 启动示例（注意 `MSYS_NO_PATHCONV=1` 防止 `/root/...` 被转成 Windows 路径）：
  ```bash
  cd /d/VRAG-LLM-DFD
  MSYS_NO_PATHCONV=1 CLOUD_SSH_HOST=connect.nmb2.seetacloud.com CLOUD_SSH_PORT=44656 \
    CLOUD_SSH_USER=root CLOUD_SSH_PASS='<password>' \
    CLOUD_MODEL_PATH='/root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct' \
    python demo/app.py --host 127.0.0.1 --port 7860
  ```
- 云端文件：`/root/autodl-tmp/r5_work/demo/remote_worker.py`（worker 代码）。
- 后续切换训练后的模型：把 `CLOUD_MODEL_PATH` 指向 merged RFT / Stage2 merged 目录即可（若模型不在云端，先上传/下载到云端）。
