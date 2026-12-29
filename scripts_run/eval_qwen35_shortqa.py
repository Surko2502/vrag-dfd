# -*- coding: utf-8 -*-
"""Zero-shot / fine-tuned short-QA evaluation for Qwen3.5 (Qwen3_5ForConditionalGeneration).

Same protocol as scripts_run/eval_stage1.py (short-QA prompt, parse `Verdict: REAL/FAKE`,
continuous P(Fake) from the Real/Fake token logprobs) but uses transformers instead of
vLLM because vLLM 0.10.1 does not implement qwen3_5.

Usage:
  python scripts_run/eval_qwen35_shortqa.py \
    --model_path /root/autodl-tmp/models/Qwen3.5-2B \
    --input_jsonl /root/autodl-tmp/r5_work/compare_inputs/ffpp.jsonl \
    --output_jsonl /root/autodl-tmp/r5_work/compare_out/qwen35_zeroshot_ffpp.jsonl \
    --system_prompt scripts_run/prompts_stage1.txt --limit 8
"""
import argparse
import json
import math
import os
import re

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

VERDICT_RE = re.compile(r"verdict\s*[:\-]\s*(real|fake)", re.IGNORECASE)


def build_user(it):
    c = it["messages"][0]["content"]
    c = c.replace("<image>", "").lstrip("\n")
    return c


def parse_verdict(text):
    m = VERDICT_RE.search(text)
    if m:
        return m.group(1).upper()
    up = text.upper()
    if "FAKE" in up:
        return "FAKE"
    if "REAL" in up:
        return "REAL"
    return "PARSE_ERROR"


def answer_p_fake(out, prompt_len, tokenizer):
    """Find the first generated token containing Real/Fake; at that position normalize
    probability mass over all tokens whose decoded text contains real/fake."""
    try:
        gen_ids = out.sequences[0, prompt_len:].tolist()
        pos = None
        for i, tid in enumerate(gen_ids):
            tok = tokenizer.decode([tid])
            if re.search(r"real|fake", tok, re.I):
                pos = i
                break
        if pos is None or pos >= len(out.scores):
            return None
        logits = out.scores[pos][0].float()
        probs = torch.softmax(logits, dim=-1)
        top = torch.topk(probs, k=min(50, probs.numel()))
        p_fake = p_real = 0.0
        for p, idx in zip(top.values.tolist(), top.indices.tolist()):
            tok = tokenizer.decode([idx]).lower()
            if "fake" in tok:
                p_fake += p
            if "real" in tok:
                p_real += p
        if p_fake + p_real > 0:
            return p_fake / (p_fake + p_real)
    except Exception:  # noqa: BLE001
        return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--adapter_path", default="")
    ap.add_argument("--input_jsonl", required=True)
    ap.add_argument("--output_jsonl", required=True)
    ap.add_argument("--system_prompt", default="scripts_run/prompts_stage1.txt")
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--min_pixels", type=int, default=0)
    ap.add_argument("--max_pixels", type=int, default=0)
    args = ap.parse_args()

    sys_prompt = ""
    if os.path.isfile(args.system_prompt):
        sys_prompt = open(args.system_prompt, encoding="utf-8").read()
    elif args.system_prompt:
        sys_prompt = args.system_prompt

    items = [json.loads(l) for l in open(args.input_jsonl, encoding="utf-8") if l.strip()]
    if args.limit:
        items = items[: args.limit]
    items = items[args.start:]

    processor = AutoProcessor.from_pretrained(args.model_path)
    ip = processor.image_processor
    if args.min_pixels:
        if hasattr(ip, "min_pixels"):
            ip.min_pixels = args.min_pixels
        elif hasattr(ip, "size"):
            ip.size["shortest_edge"] = args.min_pixels
    if args.max_pixels:
        if hasattr(ip, "max_pixels"):
            ip.max_pixels = args.max_pixels
        elif hasattr(ip, "size"):
            ip.size["longest_edge"] = args.max_pixels
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map=args.device
    ).eval()
    if args.adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=False).eval()
        print(f"loaded adapter: {args.adapter_path}", flush=True)
    tok = processor.tokenizer

    os.makedirs(os.path.dirname(args.output_jsonl) or ".", exist_ok=True)
    fout = open(args.output_jsonl, "w", encoding="utf-8")
    for i, it in enumerate(items):
        img_path = it["images"][0]
        img = Image.open(img_path).convert("RGB")
        messages = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": img_path},
                {"type": "text", "text": build_user(it)},
            ],
        })
        try:
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], return_tensors="pt")
        inputs = {k: (v.to(args.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                return_dict_in_generate=True, output_scores=True,
            )
        gen = out.sequences[:, inputs["input_ids"].shape[1]:]
        gen_text = processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
        verdict = parse_verdict(gen_text)
        p = answer_p_fake(out, inputs["input_ids"].shape[1], tok)
        y_pred = p if p is not None else (
            1.0 if verdict == "FAKE" else (0.0 if verdict == "REAL" else 0.5))
        true_label = str(it.get("label", "")).upper()
        if "FAKE" not in true_label and "REAL" not in true_label:
            m = re.search(r"<verdict>(.*?)</verdict>", str(it.get("solution", "")), re.I)
            true_label = m.group(1).strip().upper() if m else ""
        true_fake = "FAKE" in true_label
        rec = {
            "id": it.get("id", i),
            "query_image": it.get("images", []),
            "label": "FAKE" if true_fake else "REAL",
            "verdict": verdict,
            "y_label": 1 if true_fake else 0,
            "y_pred": y_pred,
            "model_output": gen_text,
        }
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        if (i + 1) % 20 == 0 or i + 1 == len(items):
            print(f"[{i+1}/{len(items)}] {gen_text!r} p_fake={y_pred:.3f}", flush=True)
    fout.close()
    print(f"完成 {len(items)} 条 -> {args.output_jsonl}")


if __name__ == "__main__":
    main()
