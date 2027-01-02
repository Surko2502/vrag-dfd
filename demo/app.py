"""VRAG-DFD 本地演示系统（Flask UI + 本地检索 + 云端 Qwen3.5-2B Stage3 RFT FoCT 模型）。"""
import argparse, json, os, re, threading, time, uuid
from urllib.parse import quote
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file, abort
from preprocess import prepare_query_image

ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
CONFIG_FILE = Path(__file__).resolve().parent / "ui_config.json"
UI_CONFIG = {
    "model_path": os.environ.get("CLOUD_MODEL_PATH", "/root/autodl-tmp/models/stage3_rft_fcot_merged"),
    "ssh_host": os.environ.get("CLOUD_SSH_HOST", ""),
    "ssh_port": os.environ.get("CLOUD_SSH_PORT", "22"),
    "ssh_user": os.environ.get("CLOUD_SSH_USER", "root"),
    "ssh_pass": os.environ.get("CLOUD_SSH_PASS", ""),
    "python_bin": os.environ.get("CLOUD_PYTHON", "/root/autodl-tmp/venv35/bin/python"),
    "remote_worker": os.environ.get("CLOUD_WORKER", "/root/autodl-tmp/r5_work/demo/remote_worker.py"),
    "remote_workdir": os.environ.get("CLOUD_WORKDIR", "/root/autodl-tmp/r5_work"),
}
if CONFIG_FILE.exists():
    try:
        saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            for k in UI_CONFIG:
                if k in saved and saved[k] not in (None, ""):
                    UI_CONFIG[k] = saved[k]
    except Exception as e:
        print("load ui_config failed:", e, flush=True)
STATE = {"retrieval": "loading", "llm": "loading", "error": "", "llm_model": UI_CONFIG["model_path"]}
ENGINE = None
CLOUD = None
ENGINE_LOCK = threading.Lock(); CLOUD_LOCK = threading.Lock()

def get_engine():
    global ENGINE
    with ENGINE_LOCK:
        if ENGINE is None:
            from retrieval import RetrievalEngine
            ENGINE = RetrievalEngine(ROOT)
            STATE["retrieval"] = "ready"
            STATE["kb"] = ENGINE.name; STATE["backbone"] = ENGINE.backbone
        return ENGINE

def get_cloud():
    global CLOUD
    with CLOUD_LOCK:
        if CLOUD is None:
            from cloud_llm import CloudLLM
            CLOUD = CloudLLM(
                host=UI_CONFIG.get("ssh_host") or None,
                port=int(UI_CONFIG.get("ssh_port") or 22),
                user=UI_CONFIG.get("ssh_user") or None,
                password=UI_CONFIG.get("ssh_pass") or None,
                model_path=UI_CONFIG.get("model_path"),
                remote_worker=UI_CONFIG.get("remote_worker"),
                remote_workdir=UI_CONFIG.get("remote_workdir"),
                python_bin=UI_CONFIG.get("python_bin"),
            )
        return CLOUD

def _warmup_llm():
    STATE["llm_model"] = UI_CONFIG["model_path"]
    try:
        CLOUD_ = get_cloud(); CLOUD_.ensure_ready(); STATE["llm"] = "ready"; STATE["error"] = ""
    except Exception as e:
        STATE["llm"] = "error"; STATE["error"] = f"llm: {e}"; print("llm error:", e, flush=True)

def warmup():
    try:
        get_engine(); STATE["retrieval"] = "ready"
    except Exception as e:
        STATE["retrieval"] = "error"; STATE["error"] = f"retrieval: {e}"; print("retrieval error:", e, flush=True)
    _warmup_llm()

def build_user_text(top_k):
    items = []
    for i, r in enumerate(top_k, 1):
        items.append(f"[Reference {i}]\n- Similarity: {r['similarity']:.3f}\n- Reference annotation: {r['annotation']}")
    report = "\n\n".join(items)
    return ("<image>\nThe query image to be analyzed is shown above.\n\n"
            "========================\n[Retrieval Report (RAG Context)]\n========================\n"
            f"{report}\n\n========================\n"
            "Based on the visual evidence and the retrieval report above, strictly execute the three-step "
            "cross-validation reasoning process (Preliminary Visual Analysis -> RAG Reference Information Analysis "
            "-> Fusion, Reasoning, and Decision) and provide the final verdict.")

def parse_verdict(text):
    m = re.search(r"<\s*verdict\s*>\s*(real|fake)", text or "", re.I)
    if m: return "FAKE" if m.group(1).lower() == "fake" else "REAL"
    m = re.search(r"verdict\s*[:\-]\s*(real|fake)", text or "", re.I)
    if m: return "FAKE" if m.group(1).lower() == "fake" else "REAL"
    up = (text or "").upper()
    if "FAKE" in up and "REAL" not in up: return "FAKE"
    if "REAL" in up and "FAKE" not in up: return "REAL"
    return "UNPARSED"

@app.route("/")
def index():
    return render_template("index.html", state=STATE)

@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    global CLOUD
    if request.method == "GET":
        return jsonify({
            "model_path": UI_CONFIG.get("model_path", ""),
            "ssh_host": UI_CONFIG.get("ssh_host", ""),
            "ssh_port": UI_CONFIG.get("ssh_port", "22"),
            "ssh_user": UI_CONFIG.get("ssh_user", "root"),
            "has_password": bool(UI_CONFIG.get("ssh_pass")),
            "python_bin": UI_CONFIG.get("python_bin", ""),
            "remote_worker": UI_CONFIG.get("remote_worker", ""),
            "remote_workdir": UI_CONFIG.get("remote_workdir", ""),
            "llm_model": STATE.get("llm_model", ""),
            "llm": STATE.get("llm", ""),
        })
    data = request.get_json(silent=True) or {}
    if "model_path" in data:
        mp = str(data.get("model_path") or "").strip()
        if not mp:
            return jsonify({"error": "模型路径不能为空"}), 400
        UI_CONFIG["model_path"] = mp
    for key in ("ssh_host", "ssh_user", "python_bin", "remote_worker", "remote_workdir"):
        if key in data and data[key] is not None:
            UI_CONFIG[key] = str(data[key]).strip()
    if "ssh_port" in data:
        try:
            UI_CONFIG["ssh_port"] = str(int(data["ssh_port"]))
        except Exception:
            return jsonify({"error": "SSH 端口必须是数字"}), 400
    if data.get("ssh_pass"):
        UI_CONFIG["ssh_pass"] = str(data["ssh_pass"])
    try:
        CONFIG_FILE.write_text(json.dumps(UI_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        return jsonify({"error": f"保存配置失败: {e}"}), 500
    STATE["llm_model"] = UI_CONFIG["model_path"]
    if data.get("restart", True):
        with CLOUD_LOCK:
            if CLOUD is not None:
                try: CLOUD.close()
                except Exception: pass
            CLOUD = None
        STATE["llm"] = "loading"; STATE["error"] = ""
        threading.Thread(target=_warmup_llm, daemon=True).start()
    return jsonify({"ok": True, "model_path": UI_CONFIG["model_path"], "ssh_host": UI_CONFIG["ssh_host"],
                    "ssh_port": UI_CONFIG["ssh_port"], "ssh_user": UI_CONFIG["ssh_user"],
                    "has_password": bool(UI_CONFIG.get("ssh_pass")), "python_bin": UI_CONFIG["python_bin"],
                    "llm_model": STATE["llm_model"], "llm": STATE["llm"]})

@app.route("/api/status")
def api_status():
    return jsonify(STATE)

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    if "image" not in request.files: return jsonify({"error": "没有上传图片"}), 400
    f = request.files["image"]
    if not f.filename: return jsonify({"error": "文件名为空"}), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in (".png", ".jpg", ".jpeg", ".bmp", ".webp"): ext = ".png"
    name = f"query_{uuid.uuid4().hex[:12]}{ext}"
    path = UPLOAD_DIR / name; f.save(str(path))
    # Face-crop untrimmed / full-body uploads so retrieval and the VLM see the same 224-face distribution as training/eval.
    preprocess_meta = {}
    model_path = str(path)
    try:
        model_path, preprocess_meta = prepare_query_image(str(path), str(UPLOAD_DIR))
    except Exception as e:
        preprocess_meta = {"face_crop_used": False, "error": str(e)}
    k = int(request.form.get("k", 5) or 5); k = max(1, min(10, k))
    t0 = time.time()
    try:
        eng = get_engine()
        results = eng.search(model_path, k=k)
    except Exception as e:
        return jsonify({"error": f"检索失败: {e}"}), 500
    t_ret = time.time() - t0
    system_prompt = (ROOT / "scripts_run" / "prompts.txt").read_text(encoding="utf-8")
    user_text = build_user_text(results)
    llm_text = ""; llm_error = ""; t_llm = 0.0
    try:
        t1 = time.time(); cloud = get_cloud()
        llm_text = cloud.generate(model_path, system_prompt, user_text, max_tokens=int(os.environ.get("DEMO_MAX_TOKENS", "2048")), temperature=0.0)
        t_llm = time.time() - t1; STATE["llm"] = "ready"
    except Exception as e:
        llm_error = str(e); STATE["llm"] = "error"; STATE["error"] = f"llm: {e}"
    # 中文翻译（可选）
    llm_text_zh = ""; zh_error = ""; do_translate = str(request.form.get("translate", "1")) != "0"
    if do_translate and llm_text and not llm_error:
        try:
            zh_sys = "你是一名专业的多模态取证报告翻译。请把用户给出的英文深度伪造检测报告完整翻译成中文，保留所有尖括号标签（如 <Preliminary Visual Analysis>、<RAG Reference Information Analysis>、<Fusion, Reasoning, and Decision>、<verdict>Real/Fake</verdict>）的原始写法不要翻译标签名，只翻译标签之间的正文；不要添加或删除内容。"
            llm_text_zh = cloud.generate_text(zh_sys, llm_text, max_tokens=900, temperature=0.0)
        except Exception as e:
            zh_error = str(e)
    verdict = parse_verdict(llm_text) if llm_text else "UNPARSED"
    # human-readable retrieval report
    return jsonify({
        "query_image": f"/media?path={name}", "query_filename": f.filename,
        "preprocess": preprocess_meta, "model_input_image": (f"/media?path={Path(model_path).name}" if model_path != str(path) else f"/media?path={name}"),
        "retrieval_engine": eng.name, "backbone": eng.backbone,
        "k": k, "retrieval_time": round(t_ret, 2), "llm_time": round(t_llm, 2),
        "llm_model": STATE.get("llm_model", ""), "llm_error": llm_error,
        "verdict": verdict, "llm_text": llm_text,
        "llm_text_zh": llm_text_zh, "zh_error": zh_error,
        "retrieval": [{**r, "similarity": round(r["similarity"], 4),
                       "image_url": (f"/media?path={quote(r['display_path'], safe='')}" if r["display_path"] else "")} for r in results],
    })

@app.route("/media")
def media():
    rel = request.args.get("path", "")
    # uploaded files in demo/uploads
    p = (UPLOAD_DIR / rel).resolve()
    if p.is_file() and str(p).startswith(str(UPLOAD_DIR.resolve())):
        return send_file(str(p))
    # project-relative paths (KB images)
    p2 = (ROOT / rel).resolve()
    if p2.is_file() and str(p2).startswith(str(ROOT.resolve())):
        return send_file(str(p2))
    abort(404)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()
    if not args.no_warmup:
        threading.Thread(target=warmup, daemon=True).start()
    print(f"打开浏览器访问: http://{args.host}:{args.port}", flush=True)
    app.run(host=args.host, port=args.port, threaded=True)

if __name__ == "__main__":
    main()
