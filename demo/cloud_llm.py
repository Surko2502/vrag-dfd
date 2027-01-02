"""本地 demo 通过 SSH 启动/调用云端 vLLM worker（JSONL over stdin/stdout）。"""
import base64, json, os, shlex, threading, time, uuid
import paramiko

class CloudLLM:
    def __init__(self, host=None, port=None, user=None, password=None,
                 model_path=None, remote_worker=None, remote_workdir=None,
                 python_bin=None, conda_env="vrag", ready_timeout=600):
        self.host = host or os.environ.get("CLOUD_SSH_HOST", "")
        self.port = int(port or os.environ.get("CLOUD_SSH_PORT", "22"))
        self.user = user or os.environ.get("CLOUD_SSH_USER", "root")
        self.password = password or os.environ.get("CLOUD_SSH_PASS", "")
        self.model_path = model_path or os.environ.get("CLOUD_MODEL_PATH", "/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged")
        self.remote_worker = remote_worker or os.environ.get("CLOUD_WORKER", "/root/autodl-tmp/r5_work/demo/remote_worker.py")
        self.remote_workdir = remote_workdir or os.environ.get("CLOUD_WORKDIR", "/root/autodl-tmp/r5_work")
        self.python_bin = python_bin or os.environ.get("CLOUD_PYTHON", "/root/autodl-tmp/venv35/bin/python")
        self.conda_env = conda_env
        self.ready_timeout = ready_timeout
        self.client = None; self.stdin = None; self.stdout = None; self.channel = None
        self.lock = threading.Lock(); self.ready = False; self.last_error = ""
        self.log_lines = []

    def _start(self):
        if not self.host or not self.password:
            raise RuntimeError("未配置云端 SSH：请设置 CLOUD_SSH_HOST / CLOUD_SSH_PORT / CLOUD_SSH_USER / CLOUD_SSH_PASS")
        self.client = paramiko.SSHClient(); self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self.client.connect(self.host, port=self.port, username=self.user, password=self.password, timeout=30)
        cmd = (f"cd {shlex.quote(self.remote_workdir)} && VLLM_LOGGING_LEVEL=ERROR {shlex.quote(self.python_bin)} -u "
               f"{shlex.quote(self.remote_worker)} --model {shlex.quote(self.model_path)}")
        self.stdin, self.stdout, stderr = self.client.exec_command(cmd, timeout=None)
        self.channel = self.stdout.channel; self.channel.settimeout(self.ready_timeout)
        def drain_err():
            try:
                for line in stderr:
                    self.log_lines.append(line.rstrip("\n"))
                    if len(self.log_lines) > 200: self.log_lines = self.log_lines[-200:]
            except Exception:
                pass
        threading.Thread(target=drain_err, daemon=True).start()
        deadline = time.time() + self.ready_timeout
        while time.time() < deadline:
            line = self.stdout.readline()
            if not line:
                raise RuntimeError("云端口进程退出：" + " | ".join(self.log_lines[-3:]))
            line = line.strip()
            if not line: continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("ready"):
                self.ready = True; return
        raise RuntimeError("云端模型加载超时")

    def ensure_ready(self):
        with self.lock:
            if self.ready: return
            self._start()

    def generate(self, image_path, system_prompt, user_text, max_tokens=512, temperature=0.0):
        b64 = base64.b64encode(open(image_path, "rb").read()).decode() if image_path else None
        return self._request(b64, system_prompt, user_text, max_tokens, temperature)

    def generate_text(self, system_prompt, user_text, max_tokens=700, temperature=0.0):
        return self._request(None, system_prompt, user_text, max_tokens, temperature)

    def _request(self, image_b64, system_prompt, user_text, max_tokens=512, temperature=0.0):
        with self.lock:
            if not self.ready:
                self._start()
            req_id = uuid.uuid4().hex
            payload = {"id": req_id, "image_b64": image_b64, "system_prompt": system_prompt,
                       "user_text": user_text, "max_tokens": max_tokens, "temperature": temperature}
            try:
                self.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n"); self.stdin.flush()
            except Exception as e:
                self.ready = False
                raise RuntimeError(f"发送云端请求失败: {e}")
            self.channel.settimeout(600)
            while True:
                line = self.stdout.readline()
                if not line:
                    self.ready = False
                    raise RuntimeError("云端 worker 断开：" + " | ".join(self.log_lines[-3:]))
                line = line.strip()
                if not line: continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("id") != req_id:
                    continue
                if obj.get("error"):
                    raise RuntimeError("云端推理错误：" + obj["error"])
                return obj.get("text", "")

    def close(self):
        try:
            if self.client: self.client.close()
        except Exception:
            pass
        self.ready = False
