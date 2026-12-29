"""R3（Sowaiba 版）：双图对比给 fake 生成 annotation，REAL prompt 给 real 生成 annotation。

- fake：utils/prompt.py 的 system_prompt_FS + user_prompt_FS，输入顺序 [Manipulated(fake), Original(real)]（双图）
- real：utils/prompt.py 的 system_prompt_REAL + user_prompt_REAL，单图
- 模型：DashScope OpenAI-compatible（默认 qwen3-vl-plus，需 DASHSCOPE_API_KEY 余额正常）
- 缓存：annotations/_sowaiba_annotation_cache.jsonl（可按 image_path 续跑）
"""
import argparse, base64, concurrent.futures, csv, importlib.util, json, os, re, sys, threading, time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("prompt_mod", ROOT / "utils" / "prompt.py")
prompt_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(prompt_mod)
PA = prompt_mod.prompt_anno

def clean(text):
    return (text or "").strip()

def call_api(sess, key, model, sys_p, user_p, images_b64, max_tokens=700, timeout=180):
    content = []
    for tag, b64 in images_b64:
        content.append({"type": "text", "text": tag})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    content.append({"type": "text", "text": user_p})
    payload = {"model": model, "messages": [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": content},
    ], "temperature": 0.2, "max_tokens": max_tokens}
    r = sess.post("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                  json=payload, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"http {r.status_code}: {r.text[:200]}")
    return r.json()["choices"][0]["message"]["content"].strip()

def log(*a): print(*a, flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/external/manifests/sowaiba_manifest.csv")
    ap.add_argument("--out", default="annotations/annotations_sowaiba.json")
    ap.add_argument("--cache", default="annotations/_sowaiba_annotation_cache.jsonl")
    ap.add_argument("--model", default="qwen3-vl-plus")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-kind", choices=["real", "fake", ""], default="")
    args = ap.parse_args()
    key = os.environ.get("DASHSCOPE_API_KEY", "")
    if not key: raise SystemExit("DASHSCOPE_API_KEY not set")
    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    if args.only_kind:
        want = args.only_kind == "real"
        rows = [r for r in rows if (str(r["is_real"]).lower() == "true") == want]
    if args.limit: rows = rows[:args.limit]
    log("rows", len(rows), "model", args.model)
    cache_path = Path(args.cache); cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cache_path.is_file():
        for l in open(cache_path, encoding="utf-8"):
            if l.strip(): rec = json.loads(l); cache[rec["image_path"]] = rec
    pending = [r for r in rows if r["image_path"] not in cache or not cache[r["image_path"]].get("annotation")]
    log("cache", len(cache), "pending", len(pending))
    tls = threading.local()
    def sess():
        if not hasattr(tls, "s"):
            tls.s = requests.Session(); tls.s.trust_env = False
        return tls.s
    lock = threading.Lock(); cf = open(cache_path, "a", encoding="utf-8")
    def work(row):
        try:
            is_real = str(row["is_real"]).lower() == "true"
            if is_real:
                sys_p = PA["system_prompt_REAL"].strip(); user_p = PA["user_prompt_REAL"].strip()
                imgs = [(f"[Real Image] ({row['label']})", base64.b64encode(Path(row["image_path"]).read_bytes()).decode())]
                ver = "REAL-single-v1"
            else:
                sys_p = PA["system_prompt_FS"].strip(); user_p = PA["user_prompt_FS"].strip()
                fake_b = base64.b64encode(Path(row["image_path"]).read_bytes()).decode()
                orig = row["original_path"]; real_b = base64.b64encode(Path(orig).read_bytes()).decode()
                imgs = [("[Manipulated Image]", fake_b), ("[Original Image]", real_b)]
                ver = "dual-image-FS-v1"
            last = None
            for attempt in range(5):
                try:
                    text = clean(call_api(sess(), key, args.model, sys_p, user_p, imgs))
                    if len(text) < 50: raise RuntimeError("too short: " + text[:100])
                    rec = {"image_path": row["image_path"], "annotation": text, "model": args.model,
                           "prompt_version": ver}
                    with lock:
                        cache[row["image_path"]] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n"); cf.flush()
                    return row["image_path"], True, None
                except Exception as e:
                    last = e; se = str(e).lower()
                    time.sleep(8 * (attempt + 1) if ("429" in se or "rate" in se) else (2 + attempt * 3))
            return row["image_path"], False, str(last)
        except Exception as e:
            return row["image_path"], False, str(e)
    ok = 0; fails = []
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for p, good, err in ex.map(work, pending):
            if good:
                ok += 1
                if ok % 20 == 0: log(f"annotated {ok}/{len(pending)} ({time.time()-t0:.0f}s)")
            else:
                fails.append((p, err)); log("FAIL", p, (err or "")[:160])
    cf.close()
    log("new_ok", ok, "fail", len(fails))
    out = []; missing = 0
    for r in rows:
        c = cache.get(r["image_path"])
        if not c or not c.get("annotation"): missing += 1; continue
        out.append({
            "image_path": r["image_path"], "original_path": r.get("original_path") or None,
            "label": r["label"], "video_id": r["video_id"], "source_id": r["source_id"],
            "source_dataset": "sowaiba", "manipulation_type": r["manipulation_type"],
            "annotation": c["annotation"], "annotation_source": "qwen",
            "annotation_model": c.get("model", args.model),
            "guideline": r.get("guideline", "") if str(r["is_real"]).lower() != "true" else "",
            "split": "train", "is_real": str(r["is_real"]).lower() == "true",
            "annotation_prompt_version": c.get("prompt_version", ""),
            "person_pair": r.get("person_pair", ""), "license": r.get("license", "MIT"),
            "source": r.get("source", "HuggingFace Sowaiba01/Deepfake"),
        })
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("wrote", args.out, "rows", len(out), "missing", missing)

if __name__ == "__main__":
    main()
