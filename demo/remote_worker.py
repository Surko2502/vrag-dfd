"""云端推理 worker（支持 Qwen3.5 / Qwen3-VL 合并模型），通过 stdin/stdout JSONL 与本地 demo 通信。"""
import argparse, base64, json, os, sys, tempfile
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/stage3_rft_grpo_unseen4817_merged")
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--gpu-mem", type=float, default=0.80)
    args = ap.parse_args()
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    processor = AutoProcessor.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=args.gpu_mem,
              enforce_eager=True)
    print(json.dumps({"ready": True, "model": args.model}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        path = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            sys_p = req.get("system_prompt", "") or ""
            user_text = req.get("user_text", "")
            image_b64 = req.get("image_b64")
            if image_b64:
                raw = base64.b64decode(image_b64)
                path = os.path.join(tempfile.gettempdir(), f"demo_req_{req_id}.png")
                with open(path, "wb") as f:
                    f.write(raw)
                user_content = [{"type": "image"}, {"type": "text", "text": user_text}]
                image = Image.open(path).convert("RGB")
            else:
                user_content = user_text
                image = None
            messages = []
            if sys_p:
                messages.append({"role": "system", "content": sys_p})
            messages.append({"role": "user", "content": user_content})
            try:
                chat = processor.apply_chat_template(messages, tokenize=False,
                                                     add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            sp = SamplingParams(temperature=float(req.get("temperature", 0.0)),
                                max_tokens=int(req.get("max_tokens", 512)))
            if image is not None:
                out = llm.generate([{"prompt": chat, "multi_modal_data": {"image": image}}], sp)
            else:
                out = llm.generate([{"prompt": chat}], sp)
            text = out[0].outputs[0].text
            print(json.dumps({"id": req_id, "text": text}, ensure_ascii=False), flush=True)
            if path:
                try: os.remove(path)
                except OSError: pass
        except Exception as e:
            print(json.dumps({"id": req_id, "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
