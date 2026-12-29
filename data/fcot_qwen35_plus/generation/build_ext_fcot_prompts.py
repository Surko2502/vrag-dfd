# -*- coding: utf-8 -*-
"""Build CLIP-LoRA top-5 RAG user prompts for the 2,000 external training images."""
import json
import sys
import time
from pathlib import Path

R5 = Path("/root/autodl-tmp/r5_work")
sys.path.insert(0, str(R5 / "deepfake_RAG"))
from multimodal_rag import RAGSystem  # noqa: E402

KB = str(R5 / "knowledge_base" / "ffpp_sowaiba_clip_lora")
CLIP_MERGED = str(R5 / "models" / "clip" / "clip_lora_ffpp_sowaiba_merged")
OUT = Path("/root/autodl-tmp/external_train/ext_fcot_prompts_2000.jsonl")


def norm_rel(p):
    n = str(p).replace("\\", "/")
    i = n.find("images/")
    if i >= 0:
        n = n[i + len("images/"):]
    return n.lstrip("/")


def build_user(refs):
    items = []
    for i, r in enumerate(refs, 1):
        items.append(
            f"[Reference {i}]\n- Similarity: {r.get('similarity', 0.0):.3f}\n"
            f"- Reference annotation: {r.get('annotation', '')}"
        )
    report = "\n\n".join(items)
    return (
        "<image>\n"
        "The query image to be analyzed is shown above.\n\n"
        "========================\n[Retrieval Report (RAG Context)]\n========================\n"
        f"{report}\n\n"
        "========================\n"
        "Based on the visual evidence and the retrieval report above, strictly execute "
        "the three-step cross-validation reasoning process (Preliminary Visual Analysis "
        "-> RAG Reference Information Analysis -> Fusion, Reasoning, and Decision) and "
        "provide the final verdict."
    )


def main():
    rows = []
    for ds in ["cdf_v1", "cdf_v2", "dfdc", "wdf"]:
        p = Path(f"/root/autodl-tmp/external_train/{ds}/manifest.jsonl")
        for r in (json.loads(l) for l in open(p, encoding="utf-8") if l.strip()):
            rows.append(r)
    print("rows", len(rows), flush=True)
    rag = RAGSystem(backbone="clip", model_path=None, clip_model=CLIP_MERGED,
                    database_dir=KB, device="cuda")
    out = []
    t0 = time.time()
    for i, r in enumerate(rows):
        im = r["local_path"]
        qrel = norm_rel(im)
        res = rag.query_similar_images(im, k=6)
        refs = []
        for x in res["top_k_results"]:
            if norm_rel(x.get("image_path", "")) == qrel:
                continue
            refs.append(x)
            if len(refs) >= 5:
                break
        rec = {
            "id": f"ext_{i:04d}",
            "dataset": r["dataset"],
            "images": [im],
            "label": r["label"],
            "video_id": r.get("video_id", ""),
            "user_content": build_user(refs),
            "refs": refs,
        }
        out.append(rec)
        if (i + 1) % 50 == 0 or i + 1 == len(rows):
            print(f"{i+1}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
        if i == 0:
            print("ref_keys", sorted(refs[0].keys()) if refs else [], flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("WROTE", OUT, len(out), flush=True)


if __name__ == "__main__":
    main()
