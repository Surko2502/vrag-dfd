import argparse, json, math, os, re, time, sys
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

PROMPT = "Is this image real or fake? Answer only Real or Fake"

def normalize_binary(p0, p1):
    s = p0 + p1
    if s <= 0:
        return 0.5, 0.5
    return p0 / s, p1 / s

def probs_from_scores(scores, tokenizer, topk=20):
    lp = torch.log_softmax(scores.float(), dim=-1)
    vals, idxs = torch.topk(lp, k=min(topk, lp.numel()))
    p_real = p_fake = top_sum = 0.0
    for v, i in zip(vals.tolist(), idxs.tolist()):
        p = math.exp(v) if v > -700 else 0.0
        tok = tokenizer.decode([i])
        top_sum += p
        tl = tok.lower()
        if "real" in tl:
            p_real += p
        if "fake" in tl:
            p_fake += p
    top_sum = min(max(top_sum, 0.0), 1.0)
    if p_real > 0 and p_fake > 0:
        _, pf = normalize_binary(p_real, p_fake)
    elif p_real > 0 and p_fake == 0:
        _, pf = normalize_binary(p_real, max(0.0, 1.0 - top_sum))
    elif p_fake > 0 and p_real == 0:
        _, pf = normalize_binary(max(0.0, 1.0 - top_sum), p_fake)
    else:
        pf = 0.5
    return pf, 1.0 - pf

def parse_label(it):
    sol = str(it.get("solution", ""))
    m = re.search(r"<verdict>\s*(real|fake)", sol, re.I)
    if m:
        return "FAKE" if m.group(1).lower() == "fake" else "REAL"
    lab = str(it.get("label", "")).upper()
    return "FAKE" if "FAKE" in lab else "REAL"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--input_jsonl", required=True)
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--output_jsonl", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.input_jsonl, encoding="utf-8") if l.strip()]
    if args.limit:
        items = items[:args.limit]
    print(f"items={len(items)}", flush=True)

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model_path)
    ip = processor.image_processor
    try:
        if hasattr(ip, "min_pixels"):
            ip.min_pixels = 262144
            ip.max_pixels = 2408448
        elif hasattr(ip, "size"):
            ip.size = {"shortest_edge": 262144, "longest_edge": 2408448}
    except Exception as e:
        print("processor size set warn:", e, flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.eval()
    tok = processor.tokenizer
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)

    out_path = args.output_jsonl
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = 0
    if os.path.exists(out_path):
        done = sum(1 for _ in open(out_path, encoding="utf-8"))
        print(f"resume: already {done} rows", flush=True)
    if done >= len(items):
        print("already complete")
        return
    fout = open(out_path, "a", encoding="utf-8")
    t1 = time.time()
    for i in range(done, len(items)):
        it = items[i]
        rel = it["images"][0]
        img_path = rel if os.path.isabs(rel) else os.path.join(args.image_root, rel)
        img = Image.open(img_path).convert("RGB")
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": img_path},
                {"type": "text", "text": PROMPT},
            ],
        }]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], return_tensors="pt")
        inputs = {k: (v.to("cuda:0") if torch.is_tensor(v) else v) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=4, do_sample=False,
                return_dict_in_generate=True, output_scores=True,
            )
        gen = out.sequences[:, inputs["input_ids"].shape[1]:]
        gen_text = processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
        pf, pr = probs_from_scores(out.scores[0][0], tok)
        verdict = "FAKE" if pf >= 0.5 else "REAL"
        rec = {
            "id": it.get("id", i),
            "query_image": [rel],
            "label": parse_label(it),
            "verdict": verdict,
            "generated_text": gen_text,
            "p_fake": round(pf, 6),
            "p_real": round(pr, 6),
            "raw_generation": gen_text,
        }
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        if (i + 1) % 20 == 0 or i + 1 == len(items):
            el = time.time() - t1
            print(f"[{i+1}/{len(items)}] {el:.0f}s ({el/(i+1-done):.2f}s/img) last={gen_text!r} pf={pf:.3f}", flush=True)
    fout.close()

if __name__ == "__main__":
    main()
