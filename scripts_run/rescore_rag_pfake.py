# -*- coding: utf-8 -*-
"""Teacher-forcing rescore of P(Fake) at the <verdict> token for saved RAG outputs.

Reads an existing eval output jsonl (model_output saved) + the corresponding input jsonl,
reconstructs the exact prompt (system + image + RAG user prompt), appends the saved
model_output tokens, runs one forward pass per sample, and computes P(Fake) at the token
right after <verdict>. No re-generation.

Usage:
  python rescore_rag_pfake.py --model_path ... --adapter_path ... \
    --pairs in1.jsonl:out1.jsonl [in2.jsonl:out2.jsonl ...] \
    --system_prompt scripts_run/prompts.txt --out_suffix _rescored
"""
import argparse
import json
import math
import os
import re
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

TAG_RE = re.compile(r"<verdict>\s*(Real|Fake)", re.IGNORECASE)


def build_user(it):
    c = it["messages"][0]["content"]
    return c.replace("<image>", "").lstrip("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--adapter_path", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--system_prompt", default="scripts_run/prompts.txt")
    ap.add_argument("--out_suffix", default="_rescored")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    sys_prompt = open(args.system_prompt, encoding="utf-8").read() if os.path.isfile(args.system_prompt) else args.system_prompt
    processor = AutoProcessor.from_pretrained(args.model_path)
    tok = processor.tokenizer
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map=args.device
    ).eval()
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=False).eval()
    print("loaded adapter", args.adapter_path, flush=True)

    fake_ids, real_ids = set(), set()
    for s in ["Fake", " Fake", "fake", " fake"]:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            fake_ids.add(ids[0])
    for s in ["Real", " Real", "real", " real"]:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            real_ids.add(ids[0])
    print("fake_ids", fake_ids, "real_ids", real_ids, flush=True)

    for pair in args.pairs:
        in_path, out_path = pair.split(":", 1)
        items = [json.loads(l) for l in open(in_path, encoding="utf-8") if l.strip()]
        outs = [json.loads(l) for l in open(out_path, encoding="utf-8") if l.strip()]
        by_id = {str(it.get("id")): it for it in items}
        if args.limit:
            outs = outs[: args.limit]
        dst = os.path.splitext(out_path)[0] + args.out_suffix + ".jsonl"
        t0 = time.time()
        n_ok = n_skip = 0
        fout = open(dst, "w", encoding="utf-8")
        for j, rec in enumerate(outs):
            it = by_id.get(str(rec.get("id")))
            gen_text = rec.get("model_output", "")
            new_pred = None
            tag_verdict = None
            if it is not None and gen_text:
                img_path = it["images"][0]
                messages = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": [
                        {"type": "image", "image": img_path},
                        {"type": "text", "text": build_user(it)},
                    ]},
                ]
                try:
                    prompt_text = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    prompt_text = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True)
                # locate target token in generated text via offsets
                enc_gen = tok(gen_text, add_special_tokens=False, return_offsets_mapping=True)
                gen_ids = enc_gen["input_ids"]
                offsets = enc_gen["offset_mapping"]
                m = TAG_RE.search(gen_text)
                target_idx = None
                if m is not None:
                    tag_verdict = m.group(1).upper()
                    cstart = m.start(1)
                    for idx, (a, b) in enumerate(offsets):
                        if a <= cstart < b:
                            target_idx = idx
                            break
                if target_idx is not None and target_idx >= 1:
                    # prompt tokens with image
                    p_inputs = processor(text=[prompt_text], images=[Image.open(img_path).convert("RGB")], return_tensors="pt")
                    prompt_len = int(p_inputs["input_ids"].shape[1])
                    gen_t = torch.tensor([gen_ids], dtype=torch.long)
                    input_ids = torch.cat([p_inputs["input_ids"], gen_t], dim=1)
                    attn = torch.ones_like(input_ids)
                    mm = torch.cat([p_inputs["mm_token_type_ids"], torch.zeros_like(gen_t)], dim=1)
                    feed = {
                        "input_ids": input_ids.to(args.device),
                        "attention_mask": attn.to(args.device),
                        "mm_token_type_ids": mm.to(args.device),
                        "pixel_values": p_inputs["pixel_values"].to(args.device),
                        "image_grid_thw": p_inputs["image_grid_thw"].to(args.device),
                    }
                    with torch.inference_mode():
                        logits = model(**feed).logits[0, prompt_len + target_idx - 1].float()
                    probs = torch.softmax(logits, dim=-1)
                    pf = float(sum(probs[i].item() for i in fake_ids))
                    pr = float(sum(probs[i].item() for i in real_ids))
                    if pf + pr > 0:
                        new_pred = pf / (pf + pr)
                        n_ok += 1
                else:
                    n_skip += 1
            rec2 = dict(rec)
            if new_pred is not None:
                rec2["y_pred"] = new_pred
                rec2["rescored_tag_verdict"] = rec.get("verdict")
            else:
                rec2["rescore_failed"] = True
            fout.write(json.dumps(rec2, ensure_ascii=False) + "\n")
            if (j + 1) % 20 == 0 or j + 1 == len(outs):
                print(f"[{os.path.basename(out_path)}] {j+1}/{len(outs)} ok={n_ok} skip={n_skip} {time.time()-t0:.0f}s", flush=True)
        fout.close()
        print("saved", dst, flush=True)


if __name__ == "__main__":
    main()
