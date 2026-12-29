# -*- coding: utf-8 -*-
"""Stage3 RFT candidate generation with vLLM from Stage2 ext5 merged model."""
import argparse, json, os, time
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

ROOT = "/root/autodl-tmp/VRAG-DFD-train/"
SYS = open("/root/autodl-tmp/r5_work/scripts_run/prompts.txt", encoding="utf-8").read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/dev/shm/stage2_ext5_merged")
    ap.add_argument("--src", default="/dev/shm/stage3/stage3_rft_prompts_1500.jsonl")
    ap.add_argument("--out", default="/dev/shm/stage3/rft_candidates.jsonl")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max_tokens", type=int, default=1280)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_model_len", type=int, default=6144)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.src, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    done_ids = set()
    if os.path.exists(args.out):
        for l in open(args.out, encoding="utf-8"):
            try:
                done_ids.add(json.loads(l)["id"])
            except Exception:
                pass
    rows = [r for r in rows if r["id"] not in done_ids]
    print(f"todo {len(rows)} (done {len(done_ids)})", flush=True)

    proc = AutoProcessor.from_pretrained(args.model)
    t0 = time.time()
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=0.88,
              enforce_eager=True)
    print("loaded", round(time.time() - t0, 1), flush=True)
    sp = SamplingParams(n=args.n, temperature=0.8, top_p=0.95, max_tokens=args.max_tokens, seed=42)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fout = open(args.out, "a", encoding="utf-8")
    t_start = time.time(); n_done = 0
    for ci in range(0, len(rows), args.chunk):
        chunk = rows[ci: ci + args.chunk]
        reqs = []
        for r in chunk:
            rel = r["images"][0]
            img_path = rel if rel.startswith("/") else ROOT + rel
            u = r["messages"][0]["content"].replace("<image>", "", 1).lstrip("\n")
            msgs = [{"role": "system", "content": SYS},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": u}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            reqs.append({"prompt": text, "multi_modal_data": {"image": Image.open(img_path).convert("RGB")}})
        t1 = time.time()
        outs = llm.generate(reqs, sp, use_tqdm=False)
        dt = time.time() - t1
        ntok = 0
        for r, o in zip(chunk, outs):
            comps = [x.text for x in o.outputs]
            ntok += sum(len(x.token_ids) for x in o.outputs)
            rec = {"id": r["id"], "dataset": r.get("dataset"), "domain": r.get("domain"),
                   "label": r["label"], "rag_verdict": r.get("rag_verdict"),
                   "n_fake": r.get("n_fake"), "conflict": bool(r.get("conflict")),
                   "images": r["images"], "completions": comps}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        n_done += len(chunk)
        el = time.time() - t_start
        print(f"[{n_done}/{len(rows)}] chunk {len(chunk)} {dt:.1f}s tok={ntok} "
              f"tok/s={ntok/max(dt,1e-6):.0f} overall_tok/s={ntok/el:.0f} elapsed={el:.0f}s", flush=True)
    fout.close()
    print("RFT_GEN_DONE", flush=True)


if __name__ == "__main__":
    main()
