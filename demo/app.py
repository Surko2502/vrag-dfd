"""VRAG-DFD 本地演示系统（Flask UI + 本地检索 + 云端 Qwen2.5-VL 基座）。"""
import argparse, json, os, re, threading, time, uuid
from urllib.parse import quote
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file, abort

ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
STATE = {"retrieval": "loading", "llm": "loading", "error": "", "llm_model": os.environ.get("CLOUD_MODEL_PATH", "/root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct")}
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
            CLOUD = CloudLLM()
        return CLOUD

def warmup():
    try:
        get_engine(); STATE["retrieval"] = "ready"
    except Exception as e:
        STATE["retrieval"] = "error"; STATE["error"] = f"retrieval: {e}"; print("retrieval error:", e, flush=True)
    try:
        CLOUD_ = get_cloud(); CLOUD_.ensure_ready(); STATE["llm"] = "ready"
    except Exception as e:
        STATE["llm"] = "error"; STATE["error"] = f"llm: {e}"; print("llm error:", e, flush=True)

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
    k = int(request.form.get("k", 5) or 5); k = max(1, min(10, k))
    t0 = time.time()
    try:
        eng = get_engine()
        results = eng.search(str(path), k=k)
    except Exception as e:
        return jsonify({"error": f"检索失败: {e}"}), 500
    t_ret = time.time() - t0
    system_prompt = (ROOT / "scripts_run" / "prompts.txt").read_text(encoding="utf-8")
    user_text = build_user_text(results)
    llm_text = ""; llm_error = ""; t_llm = 0.0
    try:
        t1 = time.time(); cloud = get_cloud()
        llm_text = cloud.generate(str(path), system_prompt, user_text, max_tokens=512, temperature=0.0)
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
