"""云端推理 worker（Qwen2.5-VL 基座 / 合并模型），通过 stdin/stdout JSONL 与本地 demo 通信。"""
import argparse, base64, json, os, sys, tempfile, time

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--gpu-mem", type=float, default=0.55)
    args = ap.parse_args()
    from transformers import AutoProcessor
    from qwen_vl_utils import process_vision_info
    from vllm import LLM, SamplingParams
    processor = AutoProcessor.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=args.gpu_mem, max_num_seqs=4)
    print(json.dumps({"ready": True, "model": args.model}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            sys_p = req.get("system_prompt", "") or ""
            user_text = req.get("user_text", "")
            image_b64 = req.get("image_b64")
            path = None
            if image_b64:
                raw = base64.b64decode(image_b64)
                path = os.path.join(tempfile.gettempdir(), f"demo_req_{req_id}.png")
                with open(path, "wb") as f:
                    f.write(raw)
                content = [{"type": "image", "image": path}, {"type": "text", "text": user_text}]
            else:
                content = user_text
            messages = []
            if sys_p:
                messages.append({"role": "system", "content": sys_p})
            messages.append({"role": "user", "content": content})
            chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            sp = SamplingParams(temperature=float(req.get("temperature", 0.0)),
                                max_tokens=int(req.get("max_tokens", 512)))
            if path:
                pil_images, _ = process_vision_info(messages)
                out = llm.generate([{"prompt": chat, "multi_modal_data": {"image": pil_images}}], sp)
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
