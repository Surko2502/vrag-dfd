import os, sys, time, shutil, torch
from transformers import Qwen3_5ForConditionalGeneration
from peft import PeftModel

base = "/root/autodl-tmp/models/Qwen3.5-2B"
ad = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "/dev/shm/stage2_ext5_merged"
t = time.time()
model = Qwen3_5ForConditionalGeneration.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="cpu")
m = PeftModel.from_pretrained(model, ad)
m = m.merge_and_unload()
os.makedirs(out, exist_ok=True)
m.save_pretrained(out, safe_serialization=True)
for f in os.listdir(base):
    if f.endswith((".json", ".txt", ".jinja", ".model")) or f in ["merges.txt", "vocab.json", "chat_template.jinja"]:
        src = os.path.join(base, f); dst = os.path.join(out, f)
        if not os.path.exists(dst):
            shutil.copyfile(src, dst)
idx = os.path.join(out, "model.safetensors.index.json")
if os.path.exists(idx):
    os.remove(idx)
print("merged done", round(time.time() - t, 1), flush=True)
