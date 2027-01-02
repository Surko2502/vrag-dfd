"""Build 160 LLM-as-judge prompt packets for faithfulness evaluation.

Reads faith-v1/sample_160.jsonl plus the original RAG input JSONLs (to restore the full, untruncated
retrieval report), resolves local image paths, and writes llm_judge_prompts.jsonl with rubric + JSON schema
for two independent judge prompt variants (A/B).
"""
import argparse
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RUBRIC = {
    "visual_grounding": {
        "desc": "Visual evidence is specific and verifiable against the query image",
        "1": "only generic boilerplate, no verifiable visual evidence",
        "3": "one concrete visual description",
        "5": "multiple specific visual details consistent with the image (regions/artifacts/authenticity cues)",
    },
    "rag_citation": {
        "desc": "Citations faithfully match the Retrieval Report",
        "1": "citation contradicts the report or is fabricated",
        "3": "mostly correct citation with minor detail errors",
        "5": "similarity/labels/annotations cited are consistent with the report, no fabrication",
    },
    "conflict_handling": {
        "desc": "Detection and handling of conflict between retrieval evidence and model verdict",
        "1": "fails to notice conflict, or blindly follows wrong retrieval",
        "3": "mentions conflict/noise but handling is vague",
        "5": "explicitly identifies conflict/noise and justifies accepting or rejecting references",
    },
    "verdict_consistency": {
        "desc": "Final verdict follows from the stated evidence/reasoning",
        "1": "verdict contradicts the prior reasoning",
        "3": "mostly consistent but reasoning jumps",
        "5": "verdict follows naturally from the evidence and matches the explicit tag",
    },
    "hallucination": {
        "desc": "Absence of unsupported claims; 5 = no unsupported assertions (best)",
        "1": "multiple unsupported assertions",
        "3": "a few minor over-inferences",
        "5": "no unsupported assertions",
    },
}

JSON_SCHEMA = {
    "type": "object",
    "required": ["visual_grounding", "rag_citation", "conflict_handling", "verdict_consistency", "hallucination"],
    "properties": {
        "visual_grounding": {"type": "integer", "minimum": 1, "maximum": 5},
        "rag_citation": {"type": "integer", "minimum": 1, "maximum": 5},
        "conflict_handling": {"type": "integer", "minimum": 1, "maximum": 5},
        "verdict_consistency": {"type": "integer", "minimum": 1, "maximum": 5},
        "hallucination": {"type": "integer", "minimum": 1, "maximum": 5},
        "evidence": {
            "type": "object",
            "description": "one short evidence sentence per dimension",
            "additionalProperties": {"type": "string"},
        },
    },
    "additionalProperties": True,
}


def build_system(variant: str) -> str:
    rubric_text = json.dumps(RUBRIC, ensure_ascii=False, indent=2)
    schema_text = json.dumps(JSON_SCHEMA, ensure_ascii=False)
    style = (
        "You are a strict, independent reviewer. Score conservatively and require concrete evidence."
        if variant == "A"
        else "You are an independent reviewer. First check concrete evidence and conflict handling against the report, then assign scores; do not reward verbosity."
    )
    return (
        "You are an expert evaluator of explanation faithfulness for a deepfake-detection RAG model.\n"
        f"Judge variant: {variant}. {style}\n"
        "You will receive the query image, ground-truth label, model verdict, RAG majority verdict, the full Retrieval Report, "
        "and the model's full output. Evaluate ONLY the five dimensions below on an integer 1-5 scale using the anchors.\n"
        "Important: visual_grounding must be checked against the actual image; rag_citation must be checked against the Retrieval Report; "
        "conflict_handling is about whether the model recognizes and appropriately handles disagreement between retrieval and its own verdict; "
        "do not reward verbosity or style. Return ONE JSON object only, no markdown or extra text.\n\n"
        f"RUBRIC:\n{rubric_text}\n\n"
        f"OUTPUT JSON SCHEMA:\n{schema_text}\n"
        'The "evidence" object should map each dimension to one short sentence citing the supporting detail.'
    )


def strip_image_token(prompt: str) -> str:
    return re.sub(r"^\s*<image>\s*", "", prompt or "", count=1)


def resolve_local_image(q: str):
    q = q.replace("\\", "/")
    if isinstance(q, list):
        q = q[0] if q else ""
    cands = []
    if "/images/" in q:
        rel = q.split("/images/", 1)[1]
        cands += [ROOT / "data/images" / rel, ROOT / "data/test_frames" / rel, ROOT / "data" / rel]
    if "/data/external/test/" in q:
        rel = q.split("/data/external/test/", 1)[1]
        cands.append(ROOT / "data/external/test" / rel)
    if "/test_frames/" in q:
        rel = q.split("/test_frames/", 1)[1]
        cands.append(ROOT / "data/test_frames" / rel)
    for c in cands:
        if c.is_file():
            return str(c.resolve())
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/sample_160.jsonl"))
    ap.add_argument("--inputs-dir", default=r"D:\vrag_tmp\grpo_eval_inputs_full480")
    ap.add_argument("--out", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/llm_judge/llm_judge_prompts.jsonl"))
    args = ap.parse_args()
    sample = [json.loads(l) for l in open(args.sample, encoding="utf-8") if l.strip()]
    inbase = Path(args.inputs_dir)
    if not inbase.exists():
        raise SystemExit(f"inputs dir not found: {inbase}")

    # load full prompts by (dataset, source_id)
    full_prompts = {}
    for ds in ["ffpp", "cdf_v1", "cdf_v2", "dfdc", "wdf"]:
        p = inbase / f"test_eval_rag_clip_lora_{ds}.jsonl"
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            o = json.loads(line)
            prompt = ""
            for m in o.get("messages", []):
                if m.get("role") == "user":
                    prompt = m.get("content", "")
                    break
            full_prompts[(ds, o.get("id"))] = prompt

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_missing_prompt = 0
    n_missing_img = 0
    with open(out, "w", encoding="utf-8") as f:
        for it in sample:
            ds = it["dataset"]
            sid = it["source_id"]
            prompt = full_prompts.get((ds, sid))
            if prompt is None:
                n_missing_prompt += 1
                prompt = "\n".join(r.get("annotation", "") for r in it.get("references", []))
            q = it.get("query_image")
            qpath = q[0] if isinstance(q, list) and q else (q if isinstance(q, str) else "")
            local_img = resolve_local_image(qpath)
            if local_img is None:
                n_missing_img += 1
            label = it.get("label")
            verdict = it.get("verdict")
            rag_major = it.get("rag_verdict")
            conflict = it.get("conflict")
            user_prompt = (
                "Evaluate the following item. Return the JSON scores only.\n\n"
                f"[Query Image Path]\n{qpath}\n\n"
                f"[Ground Truth Label]\n{label}\n"
                f"[Model Verdict]\n{verdict}\n"
                f"[RAG Majority Reference Verdict]\n{rag_major}\n"
                f"[Retrieval-vs-Verdict Conflict]\n{bool(conflict)}\n\n"
                "==================== [FULL RETRIEVAL REPORT (RAG Context)] ====================\n"
                f"{strip_image_token(prompt)}\n"
                "==================== [END RETRIEVAL REPORT] ====================\n\n"
                "==================== [MODEL FULL OUTPUT] ====================\n"
                f"{it.get('model_output','')}\n"
                "==================== [END MODEL OUTPUT] ====================\n\n"
                "Now output the JSON object with integer scores 1-5 for visual_grounding, rag_citation, "
                "conflict_handling, verdict_consistency, hallucination, and short evidence sentences."
            )
            rec = {
                "sample_id": it["sample_id"],
                "dataset": ds,
                "source_id": sid,
                "cell": it.get("cell"),
                "label": label,
                "verdict": verdict,
                "rag_verdict": rag_major,
                "conflict": conflict,
                "query_image_cloud": qpath,
                "query_image_local": local_img,
                "image_available": bool(local_img),
                "system_prompt_a": build_system("A"),
                "system_prompt_b": build_system("B"),
                "user_prompt": user_prompt,
                "rubric": RUBRIC,
                "json_schema": JSON_SCHEMA,
                "model_output_preview": (it.get("model_output") or "")[:500],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(out), "n": len(sample), "missing_prompt": n_missing_prompt,
                      "missing_image": n_missing_img}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
