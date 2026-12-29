# -*- coding: utf-8 -*-
import json
import sys
import time
from pathlib import Path

R5 = Path("/root/autodl-tmp/r5_work")
sys.path.insert(0, str(R5 / "deepfake_RAG"))
from multimodal_rag import RAGSystem  # noqa: E402

KB = str(R5 / "knowledge_base" / "ffpp_sowaiba_clip_lora")
CLIP_MERGED = str(R5 / "models" / "clip" / "clip_lora_ffpp_sowaiba_merged")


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
    rag = RAGSystem(backbone="clip", model_path=None, clip_model=CLIP_MERGED,
                    database_dir=KB, device="cuda")
    for ds in ["cdf_v1", "cdf_v2", "dfdc", "wdf"]:
        rows = [json.loads(l) for l in open(R5 / "compare_inputs_full480" / f"{ds}.jsonl", encoding="utf-8") if l.strip()]
        out = []
        t0 = time.time()
        for r in rows:
            im = r["images"][0]
            qrel = norm_rel(im)
            res = rag.query_similar_images(im, k=6)
            refs = []
            for x in res["top_k_results"]:
                if norm_rel(x.get("image_path", "")) == qrel:
                    continue
                refs.append(x)
                if len(refs) >= 5:
                    break
            nr = dict(r)
            nr["messages"] = [{"role": "user", "content": build_user(refs)}]
            out.append(nr)
        dst = R5 / f"test_eval_rag_full480_{ds}.jsonl"
        with open(dst, "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(ds, len(out), round(time.time() - t0, 0), "->", dst, flush=True)
    # copy ffpp existing 480
    src = R5 / "test_eval_rag_clip_lora_ffpp.jsonl"
    dst = R5 / "test_eval_rag_full480_ffpp.jsonl"
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    print("ffpp copied", sum(1 for _ in open(dst, encoding="utf-8")), flush=True)


if __name__ == "__main__":
    main()
