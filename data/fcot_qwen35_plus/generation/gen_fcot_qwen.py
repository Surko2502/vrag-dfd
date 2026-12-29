# -*- coding: utf-8 -*-
"""Generate our own F-CoT assistant answers with qwen3-vl-plus (DashScope OpenAI-compatible API).

Input JSONL rows: {id, dataset, images:[path], label: REAL/FAKE, user_content, [refs]}
Output cache JSONL: generated assistant content + metadata + token usage (resumable).
"""
import argparse
import base64
import io
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
TAGS = [
    ("<Preliminary Visual Analysis>", "</Preliminary Visual Analysis>"),
    ("<RAG Reference Information Analysis>", "</RAG Reference Information Analysis>"),
    ("<Fusion, Reasoning, and Decision>", "</Fusion, Reasoning, and Decision>"),
]
VERDICT_RE = re.compile(r"<verdict>\s*(Real|Fake)\s*</verdict>", re.I)
_tls = threading.local()


def session():
    s = getattr(_tls, "s", None)
    if s is None:
        s = requests.Session()
        s.trust_env = False
        _tls.s = s
    return s


def image_b64(path, max_pixels=1003520):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if w * h > max_pixels:
        scale = (max_pixels / float(w * h)) ** 0.5
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_messages(rec, sys_prompt):
    label = rec["label"].upper()
    target = "Fake" if label == "FAKE" else "Real"
    user = rec["user_content"].replace("<image>", "", 1).lstrip("\n")
    extra = (
        f"\n\n[Ground-Truth Supervision Constraint]\n"
        f"The ground-truth label for this query image is: {target}.\n"
        f"- Your final verdict must be exactly <verdict>{target}</verdict> and must be supported by the visual/retrieval evidence.\n"
        f"- If the retrieval report conflicts with the visual evidence or the ground-truth label, explicitly identify the conflicting reference(s) as retrieval noise / unreliable evidence and reject them instead of blindly following the report.\n"
        f"- Do not state in the output that a ground-truth label was provided.\n"
        f"- Output ONLY the three sections in the exact required tags, then the final verdict tag."
    )
    user = user + extra
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64(rec["images"][0])}},
            {"type": "text", "text": user},
        ]},
    ]
    return msgs, target


def call_api(key, model, messages, temperature=0.2, max_tokens=2000, timeout=240):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    r = session().post(ENDPOINT, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                       json=payload, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"http {r.status_code}: {r.text[:300]}")
    j = r.json()
    return j["choices"][0]["message"]["content"].strip(), j.get("usage", {})


def validate(text, target):
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t).strip()
    if len(t) < 200 or len(t) > 8000:
        return False, "length"
    if "Ground-Truth" in t or "ground-truth label was provided" in t:
        return False, "leak_gt"
    for op, cl in TAGS:
        if op not in t:
            return False, f"missing_{op}"
    if t.count("<verdict>") != 1:
        return False, "verdict_count"
    ms = list(VERDICT_RE.finditer(t))
    if not ms:
        return False, "missing_verdict"
    v = ms[0].group(1).lower()
    if v != target.lower():
        return False, f"wrong_verdict_{v}vs{target}"
    if "<think" in t.lower():
        return False, "has_think"
    return True, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="qwen3-vl-plus")
    ap.add_argument("--system_prompt", default="D:/VRAG-LLM-DFD/scripts_run/prompts.txt")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--max_tokens", type=int, default=2000)
    args = ap.parse_args()
    key = os.environ.get("DASHSCOPE_API_KEY", "")
    if not key:
        raise SystemExit("DASHSCOPE_API_KEY not set")
    sys_prompt = open(args.system_prompt, encoding="utf-8").read()
    rows = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    cache = {}
    outp = Path(args.output); outp.parent.mkdir(parents=True, exist_ok=True)
    if outp.exists():
        for l in open(outp, encoding="utf-8"):
            if l.strip():
                try:
                    r = json.loads(l); cache[r["id"]] = r
                except Exception:
                    pass
    pending = [r for r in rows if r["id"] not in cache or not cache[r["id"]].get("content")]
    print(f"rows={len(rows)} cached={len(rows)-len(pending)} pending={len(pending)} model={args.model}", flush=True)
    lock = threading.Lock()
    fout = open(outp, "a", encoding="utf-8")
    token_in = token_out = 0
    ok = fail = 0
    t0 = time.time()

    def work(rec):
        target = "Fake" if rec["label"].upper() == "FAKE" else "Real"
        messages, target = build_messages(rec, sys_prompt)
        last_msg = ""
        for attempt in range(1, args.retries + 1):
            try:
                text, usage = call_api(key, args.model, messages, temperature=0.2 if attempt == 1 else 0.1,
                                       max_tokens=args.max_tokens)
                good, why = validate(text, target)
                if good:
                    return rec, text, usage, attempt, None
                last_msg = why
                # add correction reminder for retry
                if attempt < args.retries:
                    messages = messages[:-1] + [{
                        "role": "user",
                        "content": messages[-1]["content"] + [
                            {"type": "text", "text": f"\n\nYour previous answer was rejected ({why}). Output the exact required three sections and final <verdict>{target}</verdict> only."}
                        ],
                    }]
            except Exception as e:
                last_msg = f"{type(e).__name__}: {str(e)[:200]}"
                time.sleep(min(20, 3 * attempt))
        return rec, None, {}, args.retries, last_msg or "unknown"

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, r) for r in pending]
        for j, fut in enumerate(as_completed(futs)):
            rec, text, usage, attempts, err = fut.result()
            if text is not None:
                ok += 1
                uin = int(usage.get("prompt_tokens", 0) or 0)
                uout = int(usage.get("completion_tokens", 0) or 0)
                token_in += uin; token_out += uout
                out_rec = {
                    "id": rec["id"], "dataset": rec["dataset"], "label": rec["label"],
                    "image_path": rec["images"][0], "source_rel": rec.get("source_rel", ""),
                    "content": text, "model": args.model, "attempts": attempts,
                    "prompt_tokens": uin, "completion_tokens": uout,
                }
                with lock:
                    cache[rec["id"]] = out_rec
                    fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n"); fout.flush()
            else:
                fail += 1
                print("FAIL", rec["id"], rec.get("dataset"), err, flush=True)
            if (j + 1) % 20 == 0 or j + 1 == len(pending):
                cost = token_in / 1e6 * 1.0 + token_out / 1e6 * 10.0
                print(f"[{j+1}/{len(pending)}] ok={ok} fail={fail} tok_in={token_in} tok_out={token_out} est_cost=RMB {cost:.2f} {time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(f"DONE ok={ok} fail={fail} tok_in={token_in} tok_out={token_out} est_cost=RMB {token_in/1e6*1.0+token_out/1e6*10.0:.2f}", flush=True)


if __name__ == "__main__":
    main()
