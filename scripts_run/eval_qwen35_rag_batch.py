# -*- coding: utf-8 -*-
"""Batched RAG + F-CoT evaluation for Qwen3.5 (transformers + PEFT adapter)."""
import argparse
import json
import os
import re
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

VERDICT_TAG_RE = re.compile(r"<verdict>\s*(real|fake)\s*</verdict>", re.IGNORECASE)
VERDICT_LOOSE_RE = re.compile(r"verdict\s*[:\-]\s*(real|fake)", re.IGNORECASE)


def parse_verdict(text):
    m = VERDICT_TAG_RE.search(text)
    if m:
        return m.group(1).upper()
    m = VERDICT_LOOSE_RE.search(text)
    if m:
        return m.group(1).upper()
    return "PARSE_ERROR"


def answer_p_fake_batch(out_scores_list, prompt_len, tokenizer, bs):
    """out_scores_list[pos] -> tensor [bs, vocab]."""
    res = [None] * bs
    gen_seqs = out_scores_list.seqs  # not used
    return res


def build_user(it):
    c = it["messages"][0]["content"]
    return c.replace("<image>", "").lstrip("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--adapter_path", default="")
    ap.add_argument("--input_jsonl", required=True)
    ap.add_argument("--output_jsonl", required=True)
    ap.add_argument("--system_prompt", default="scripts_run/prompts.txt")
    ap.add_argument("--max_new_tokens", type=int, default=900)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max_pixels", type=int, default=0)
    args = ap.parse_args()

    sys_prompt = ""
    if args.system_prompt and os.path.isfile(args.system_prompt):
        sys_prompt = open(args.system_prompt, encoding="utf-8").read()
    elif args.system_prompt:
        sys_prompt = args.system_prompt

    items = [json.loads(l) for l in open(args.input_jsonl, encoding="utf-8") if l.strip()]
    if args.limit:
        items = items[: args.limit]
    items = items[args.start:]

    processor = AutoProcessor.from_pretrained(args.model_path)
    ip = processor.image_processor
    if args.max_pixels and hasattr(ip, "max_pixels"):
        ip.max_pixels = args.max_pixels
    processor.tokenizer.padding_side = "left"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map=args.device
    ).eval()
    if args.adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=False).eval()
        print("loaded adapter:", args.adapter_path, flush=True)
    tok = processor.tokenizer
    # token id(s) that contain real/fake for scoring
    fake_ids, real_ids = set(), set()
    for s in [" Fake", "Fake", " fake", "fake", " FAKE", "FAKE"]:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            fake_ids.add(ids[0])
    for s in [" Real", "Real", " real", "real", " REAL", "REAL"]:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            real_ids.add(ids[0])

    os.makedirs(os.path.dirname(args.output_jsonl) or ".", exist_ok=True)
    fout = open(args.output_jsonl, "w", encoding="utf-8")
    t0 = time.time()
    bs = args.batch_size
    for start in range(0, len(items), bs):
        batch = items[start:start + bs]
        texts, images = [], []
        for it in batch:
            img_path = it["images"][0]
            images.append(Image.open(img_path).convert("RGB"))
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
            texts.append(text)
        inputs = processor(text=texts, images=images, return_tensors="pt", padding=True)
        inputs = {k: (v.to(args.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                return_dict_in_generate=True, output_scores=True,
            )
        gen = out.sequences[:, prompt_len:]
        gen_texts = processor.batch_decode(gen, skip_special_tokens=True)
        # find per-row position of first generated token containing real/fake
        pos_list = [None] * len(batch)
        for row in range(len(batch)):
            for p in range(gen.shape[1]):
                t = tok.decode([int(gen[row, p])])
                if re.search(r"real|fake", t, re.I):
                    pos_list[row] = p
                    break
        for row, it in enumerate(batch):
            gen_text = gen_texts[row].strip()
            verdict = parse_verdict(gen_text)
            y_pred = None
            p = pos_list[row]
            if p is not None and p < len(out.scores):
                logits = out.scores[p][row].float()
                probs = torch.softmax(logits, dim=-1)
                top = torch.topk(probs, k=min(50, probs.numel()))
                pf = pr = 0.0
                for prob, idx in zip(top.values.tolist(), top.indices.tolist()):
                    if idx in fake_ids or "fake" in tok.decode([idx]).lower():
                        pf += prob
                    if idx in real_ids or "real" in tok.decode([idx]).lower():
                        pr += prob
                if pf + pr > 0:
                    y_pred = pf / (pf + pr)
            if y_pred is None:
                y_pred = 1.0 if verdict == "FAKE" else (0.0 if verdict == "REAL" else 0.5)
            true_label = str(it.get("label", "")).upper()
            if "FAKE" not in true_label and "REAL" not in true_label:
                m = re.search(r"<verdict>(.*?)</verdict>", str(it.get("solution", "")), re.I)
                true_label = m.group(1).strip().upper() if m else ""
            true_fake = "FAKE" in true_label
            rec = {
                "id": it.get("id", start + row),
                "query_image": it.get("images", []),
                "label": "FAKE" if true_fake else "REAL",
                "verdict": verdict,
                "y_label": 1 if true_fake else 0,
                "y_pred": y_pred,
                "model_output": gen_text,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        done = min(start + bs, len(items))
        el = time.time() - t0
        print(f"[{done}/{len(items)}] {el:.0f}s ({el/max(done,1):.1f}s/img) last_len={len(gen_text)}", flush=True)
    fout.close()
    print(f"done {len(items)} -> {args.output_jsonl} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
