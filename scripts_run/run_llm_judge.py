"""Run LLM-as-a-judge faithfulness scoring from llm_judge_prompts.jsonl.

Supports OpenAI-compatible Chat Completions endpoints (OpenAI, Azure-compatible gateways, OpenRouter, vLLM,
Ollama, etc.) and Anthropic Messages API. API key/base URL/model are read from arguments or env vars:
  LLM_JUDGE_BASE_URL, LLM_JUDGE_API_KEY, LLM_JUDGE_MODEL
Run two independent judge prompts (A and B) and aggregate agreement with aggregate_llm_judge.py.
"""
import argparse
import base64
import json
import os
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DIMS = ["visual_grounding", "rag_citation", "conflict_handling", "verdict_consistency", "hallucination"]


def extract_json(text):
    if not isinstance(text, str):
        raise ValueError("empty/non-string response")
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    # try direct
    try:
        return json.loads(t)
    except Exception:
        pass
    # first {...} block
    start = t.find("{")
    if start >= 0:
        depth = 0
        for i in range(start, len(t)):
            if t[i] == "{":
                depth += 1
            elif t[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:i + 1])
                    except Exception:
                        break
    raise ValueError("could not parse JSON: " + t[:300])


def image_data_url(path: str) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    ext = p.suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else ("image/webp" if ext == ".webp" else "image/png")
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f"data:{mime};base64,{b64}"


def call_openai(base_url, api_key, model, system_prompt, user_prompt, image_path, max_tokens, temperature, timeout):
    url = base_url.rstrip("/") + "/chat/completions"
    content = [{"type": "text", "text": user_prompt}]
    if image_path:
        content.append({"type": "image_url", "image_url": {"url": image_data_url(image_path)}})
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    r = requests.post(url, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                      json=payload, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
    d = r.json()
    msg = d["choices"][0]["message"]["content"]
    if isinstance(msg, list):
        msg = "".join(x.get("text", "") for x in msg if isinstance(x, dict))
    return msg, d.get("usage")


def call_anthropic(base_url, api_key, model, system_prompt, user_prompt, image_path, max_tokens, temperature, timeout):
    url = base_url.rstrip("/") + "/messages"
    content = [{"type": "text", "text": user_prompt}]
    if image_path:
        data = image_data_url(image_path)
        header, b64 = data.split(",", 1)
        content.insert(0, {"type": "image", "source": {"type": "base64",
                                                       "media_type": header.split(":")[1].split(";")[0],
                                                       "data": b64}})
    payload = {"model": model, "max_tokens": max_tokens, "temperature": temperature,
               "system": system_prompt, "messages": [{"role": "user", "content": content}]}
    r = requests.post(url, headers={"x-api-key": api_key, "anthropic-version": "2023-06-01",
                                    "Content-Type": "application/json"}, json=payload, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
    d = r.json()
    parts = [x.get("text", "") for x in d.get("content", []) if isinstance(x, dict) and x.get("type") == "text"]
    return "\n".join(parts), d.get("usage")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/llm_judge/llm_judge_prompts.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/llm_judge"))
    ap.add_argument("--variant", default="both", choices=["A", "B", "both"])
    ap.add_argument("--api-format", default="openai", choices=["openai", "anthropic"])
    ap.add_argument("--base-url", default=os.environ.get("LLM_JUDGE_BASE_URL", ""))
    ap.add_argument("--api-key", default=os.environ.get("LLM_JUDGE_API_KEY", ""))
    ap.add_argument("--model", default=os.environ.get("LLM_JUDGE_MODEL", ""))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="print request metadata without sending")
    args = ap.parse_args()

    packets = [json.loads(l) for l in open(args.packet, encoding="utf-8") if l.strip()]
    if args.limit > 0:
        packets = packets[:args.limit]
    outdir = Path(args.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    variants = ["A", "B"] if args.variant == "both" else [args.variant]
    if not args.dry_run and (not args.api_key or not args.base_url or not args.model):
        raise SystemExit("Missing API config. Set --base-url/--api-key/--model or env LLM_JUDGE_BASE_URL/LLM_JUDGE_API_KEY/LLM_JUDGE_MODEL; use --dry-run to inspect packets.")

    for variant in variants:
        out_path = outdir / f"llm_judge_{variant}.jsonl"
        done = set()
        if out_path.exists():
            for l in open(out_path, encoding="utf-8"):
                try:
                    r = json.loads(l)
                    if not r.get("error"):
                        done.add(r["sample_id"])
                except Exception:
                    pass
        for idx, p in enumerate(packets):
            sid = p["sample_id"]
            if sid in done:
                continue
            sys_prompt = p["system_prompt_a"] if variant == "A" else p["system_prompt_b"]
            user_prompt = p["user_prompt"]
            img = p.get("query_image_local")
            if args.dry_run:
                print(json.dumps({"variant": variant, "sample_id": sid, "model": args.model,
                                  "image": img, "user_chars": len(user_prompt)}, ensure_ascii=False))
                continue
            last_err = None
            raw = None; usage = None; rec = None
            for attempt in range(args.retries):
                try:
                    if args.api_format == "openai":
                        raw, usage = call_openai(args.base_url, args.api_key, args.model, sys_prompt,
                                                 user_prompt, img, args.max_tokens, args.temperature, args.timeout)
                    else:
                        raw, usage = call_anthropic(args.base_url, args.api_key, args.model, sys_prompt,
                                                    user_prompt, img, args.max_tokens, args.temperature, args.timeout)
                    parsed = extract_json(raw)
                    scores = {}
                    for d in DIMS:
                        if d not in parsed:
                            raise ValueError(f"missing dimension {d}")
                        v = int(parsed[d])
                        if not (1 <= v <= 5):
                            raise ValueError(f"{d} out of range: {v}")
                        scores[d] = v
                    rec = {"sample_id": sid, "variant": variant, "annotator": f"llm_judge_{variant}",
                           "model": args.model, "scores": scores,
                           "evidence": parsed.get("evidence", {}), "usage": usage,
                           "raw_text": raw, "error": None}
                    break
                except Exception as e:
                    last_err = f"{type(e).__name__}: {e}"
                    time.sleep(1.5 * (attempt + 1))
            if rec is None:
                rec = {"sample_id": sid, "variant": variant, "annotator": f"llm_judge_{variant}",
                       "model": args.model, "scores": None, "evidence": {}, "usage": usage,
                       "raw_text": raw, "error": last_err}
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (idx + 1) % 10 == 0 or idx + 1 == len(packets):
                print(f"[{variant}] {idx+1}/{len(packets)} sample={sid} err={rec.get('error')}", flush=True)


if __name__ == "__main__":
    main()
