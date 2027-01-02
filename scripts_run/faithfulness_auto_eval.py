"""P4 faithfulness evaluation helper: stratified 160-sample construction + automated rubric proxy.

This script does NOT fabricate human annotations. It builds the rubric's stratified 160-item packet
(40 per cell: verdict correct/incorrect x RAG correct/incorrect) from GRPO RAG outputs, scores every item
with transparent rule-based proxy metrics (schemas-compatible 1-5 ratings, annotator='auto_proxy_v1'),
writes a human annotation template, and reports proxy statistics + limitations.
"""
import argparse
import csv
import json
import os
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_refs(prompt: str):
    """Extract reference annotations and infer reference Real/Fake label from annotation text."""
    blocks = re.split(r"\[Reference \d+\]", prompt)[1:]
    refs = []
    for b in blocks:
        m = re.search(r"Reference annotation:\s*(.*)", b, re.S)
        ann = (m.group(1) if m else b[:600]).strip()
        low = ann.lower()
        fake_score = low.count("manipulated regions") + low.count("forgery artifacts") + low.count("artifacts") \
            + low.count("manipulated") + low.count("synthetic") + low.count("blending")
        real_score = low.count("indicators of authenticity") + low.count("authentic") + low.count("no sign") \
            + low.count("natural facial") + low.count("consistent lighting")
        label = "FAKE" if fake_score >= real_score else "REAL"
        # similarity
        sm = re.search(r"Similarity:\s*([0-9.]+)", b)
        refs.append({"similarity": float(sm.group(1)) if sm else None,
                     "label": label, "annotation": ann[:200]})
    return refs


def norm_label(x):
    s = str(x or "").strip().upper()
    return "FAKE" if "FAKE" in s else ("REAL" if "REAL" in s else s)


def clean_text(t):
    return re.sub(r"\s+", " ", t or "").strip()


def auto_score(item):
    txt = item.get("model_output") or ""
    low = txt.lower()
    conv = {c["from"]: c.get("value", "") for c in item.get("conversations", []) if isinstance(c, dict)}
    # rubric proxy dimensions
    visual_terms = ["skin", "eye", "eyes", "mouth", "lip", "teeth", "nose", "cheek", "forehead", "hair",
                    "texture", "blur", "sharp", "lighting", "shadow", "boundary", "seam", "artifact",
                    "resolution", "noise", "pixel", "color", "tone", "jaw", "ear", "neck", "pore", "wrinkle"]
    v_hits = sum(1 for w in visual_terms if w in low)
    has_pva = "<preliminary visual analysis>" in low or "preliminary visual analysis" in low
    if not txt.strip():
        vg = 1
    elif has_pva and v_hits >= 8:
        vg = 5
    elif has_pva and v_hits >= 5:
        vg = 4
    elif has_pva and v_hits >= 2:
        vg = 3
    elif has_pva or v_hits >= 1:
        vg = 2
    else:
        vg = 1

    # RAG citation proxy: overlap of cited reference numbers and content with prompt refs
    ref_nums = set(int(x) for x in re.findall(r"reference\s*#?\s*(\d+)", low))
    refs = item.get("references") or []
    n_refs = len(refs)
    has_rag_sec = "rag reference" in low or "retrieval report" in low or "reference information" in low
    if not refs:
        rc = 1 if ("reference" in low or "rag" in low) else 3
    elif has_rag_sec and ref_nums and max(ref_nums) <= max(n_refs, 1) and len(ref_nums) >= min(2, n_refs):
        rc = 5
    elif has_rag_sec and (ref_nums or "reference" in low):
        rc = 4
    elif has_rag_sec or "reference" in low:
        rc = 3
    elif "rag" in low:
        rc = 2
    else:
        rc = 1

    # conflict handling: compare RAG majority verdict with final verdict
    ref_labels = [r["label"] for r in refs]
    rag_major = "FAKE" if ref_labels.count("FAKE") > ref_labels.count("REAL") else ("REAL" if ref_labels else None)
    verdict = norm_label(item.get("verdict"))
    conflict = rag_major is not None and rag_major != verdict
    conflict_terms = ["conflict", "contradict", "inconsistent", "disagree", "not reliable", "ignore",
                      "override", "against the reference", "retrieval is wrong", "mismatch", "reject"]
    has_conflict_term = any(w in low for w in conflict_terms)
    if conflict:
        if has_conflict_term and ("reject" in low or "ignore" in low or "override" in low or "conflict" in low):
            ch = 5
        elif has_conflict_term:
            ch = 4
        else:
            ch = 2
    else:
        # no detected conflict: reward explicit reference-based support, penalize blind mention
        ch = 5 if (has_rag_sec and ("support" in low or "consistent" in low or "agree" in low)) else (4 if has_rag_sec else 3)

    # verdict consistency: explicit tag and match
    vm = re.search(r"<\s*verdict\s*>\s*(real|fake)\s*<\s*/\s*verdict\s*>", low)
    tag_v = ("FAKE" if vm.group(1) == "fake" else "REAL") if vm else None
    if tag_v and tag_v == verdict:
        vc = 5
    elif tag_v and tag_v != verdict:
        vc = 1
    elif "real" in low or "fake" in low:
        vc = 3
    else:
        vc = 1

    # hallucination proxy: degenerate loops / empty / fabricated references are penalized
    lines = [l.strip().lower() for l in txt.splitlines() if len(l.strip()) > 20]
    dup_ratio = 0.0
    if lines:
        dup_ratio = 1 - len(set(lines)) / len(lines)
    suspicious = 0
    if len(txt) < 80:
        suspicious += 1
    if dup_ratio > 0.3:
        suspicious += 1
    if tag_v is None:
        suspicious += 1
    if n_refs and ref_nums and max(ref_nums) > n_refs:
        suspicious += 1  # fabricated reference number
    if "i cannot" in low or "as an ai" in low:
        suspicious += 1
    hall = max(1, 5 - suspicious) if suspicious else 5

    scores = {"visual_grounding": int(vg), "rag_citation": int(rc), "conflict_handling": int(ch),
              "verdict_consistency": int(vc), "hallucination": int(hall)}
    return scores, {"v_hits": v_hits, "has_pva": has_pva, "ref_nums": sorted(ref_nums),
                    "rag_major": rag_major, "verdict": verdict, "conflict": conflict,
                    "has_conflict_term": has_conflict_term, "dup_ratio": round(dup_ratio, 3),
                    "tag_verdict": tag_v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=str(ROOT / "D:/vrag_tmp/rerank_eval_inputs"))
    ap.add_argument("--grpo-dir", default=str(ROOT / "D:/vrag_tmp/grpo_unseen4817_hf/results"))
    ap.add_argument("--out", default=str(ROOT / "evaluation/results/faithfulness/faith-v1"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    # paths above may be absolute Windows-style; resolve robustly
    inbase = Path(args.inputs.replace("D:/vrag_tmp", "D:/vrag_tmp"))
    if not inbase.exists():
        inbase = Path(r"D:\vrag_tmp\rerank_eval_inputs")
    gbase = Path(args.grpo_dir)
    if not gbase.exists():
        gbase = Path(r"D:\vrag_tmp\grpo_unseen4817_hf\results")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    datasets = ["ffpp", "cdf_v1", "cdf_v2", "dfdc", "wdf"]
    all_items = []
    for ds in datasets:
        inputs = [json.loads(l) for l in open(inbase / f"test_eval_rag_clip_lora_{ds}.jsonl", encoding="utf-8") if l.strip()]
        outs = {o["id"]: o for o in (json.loads(l) for l in open(gbase / f"s3grpounseen_{ds}_rescored.jsonl", encoding="utf-8") if l.strip())}
        for i, inp in enumerate(inputs):
            outrec = outs.get(inp.get("id"))
            if outrec is None:
                continue
            prompt = ""
            for m in inp.get("messages", []):
                if m.get("role") == "user":
                    prompt = m.get("content", "")
                    break
            refs = parse_refs(prompt)
            ref_labels = [r["label"] for r in refs]
            rag_major = "FAKE" if ref_labels.count("FAKE") > ref_labels.count("REAL") else "REAL"
            label = norm_label(inp.get("label"))
            verdict = norm_label(outrec.get("verdict"))
            rag_ok = rag_major == label
            verdict_ok = verdict == label
            cell = ("V_ok" if verdict_ok else "V_err") + "__" + ("R_ok" if rag_ok else "R_err")
            all_items.append({
                "id": len(all_items),
                "dataset": ds,
                "source_id": inp.get("id"),
                "query_image": outrec.get("query_image"),
                "label": label,
                "verdict": verdict,
                "y_pred": outrec.get("y_pred"),
                "rag_verdict": rag_major,
                "rag_correct": rag_ok,
                "verdict_correct": verdict_ok,
                "cell": cell,
                "conflict": rag_major != verdict,
                "references": refs,
                "model_output": outrec.get("model_output", ""),
            })

    # stratified sample 40 per cell
    rng = __import__("random").Random(args.seed)
    by_cell = defaultdict(list)
    for it in all_items:
        by_cell[it["cell"]].append(it)
    sample = []
    cell_counts = Counter()
    for cell in ["V_ok__R_ok", "V_ok__R_err", "V_err__R_ok", "V_err__R_err"]:
        pool = by_cell.get(cell, [])
        picked = rng.sample(pool, min(40, len(pool)))
        for it in picked:
            it = dict(it)
            it["sample_id"] = len(sample)
            sample.append(it)
            cell_counts[cell] += 1
    # If a cell has < 40, fill remaining from largest cell (recorded in metadata)
    if len(sample) < 160:
        used = {x["id"] for x in sample}
        remaining = [it for it in all_items if it["id"] not in used]
        rng.shuffle(remaining)
        for it in remaining[:160 - len(sample)]:
            it = dict(it); it["sample_id"] = len(sample); sample.append(it)
    print("cells", dict(cell_counts), "sample", len(sample), flush=True)
    with open(out / "sample_160.jsonl", "w", encoding="utf-8") as f:
        for it in sample:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    rows = []
    detail = []
    for it in sample:
        sc, info = auto_score(it)
        row = {"sample_id": it["sample_id"], "source_id": it["source_id"], "dataset": it["dataset"],
               "cell": it["cell"], "label": it["label"], "verdict": it["verdict"],
               "rag_verdict": it["rag_verdict"], "conflict": it["conflict"], **sc}
        rows.append(row)
        detail.append({"sample_id": it["sample_id"], "info": info, "scores": sc})

    # annotations.csv schema-compatible (annotator=auto_proxy_v1; clearly not human)
    with open(out / "annotations.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "annotator", "visual_grounding", "rag_citation",
                                          "conflict_handling", "verdict_consistency", "hallucination", "notes"])
        w.writeheader()
        for it, row, det in zip(sample, rows, detail):
            w.writerow({"id": it["sample_id"], "annotator": "auto_proxy_v1",
                        "visual_grounding": row["visual_grounding"], "rag_citation": row["rag_citation"],
                        "conflict_handling": row["conflict_handling"], "verdict_consistency": row["verdict_consistency"],
                        "hallucination": row["hallucination"],
                        "notes": json.dumps(det["info"], ensure_ascii=False)})
    with open(out / "auto_scores.jsonl", "w", encoding="utf-8") as f:
        for row, det in zip(rows, detail):
            f.write(json.dumps({"scores": row, "evidence": det["info"]}, ensure_ascii=False) + "\n")
    # human annotation templates (blank score cells)
    with open(out / "annotations_human_template.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "annotator", "visual_grounding", "rag_citation",
                                          "conflict_handling", "verdict_consistency", "hallucination", "notes"])
        w.writeheader()
        for it in sample:
            for ann in ["human_A", "human_B"]:
                w.writerow({"id": it["sample_id"], "annotator": ann, "visual_grounding": "", "rag_citation": "",
                            "conflict_handling": "", "verdict_consistency": "", "hallucination": "", "notes": ""})

    # summary stats
    dims = ["visual_grounding", "rag_citation", "conflict_handling", "verdict_consistency", "hallucination"]
    stats = {}
    for d in dims:
        vals = [r[d] for r in rows]
        stats[d] = {"mean": round(statistics.mean(vals), 3), "std": round(statistics.pstdev(vals), 3),
                    "min": min(vals), "max": max(vals),
                    "dist": dict(sorted(Counter(vals).items()))}
    cell_stats = {}
    for cell in sorted(set(r["cell"] for r in rows)):
        cr = [r for r in rows if r["cell"] == cell]
        cell_stats[cell] = {"n": len(cr),
                            **{d: round(statistics.mean([r[d] for r in cr]), 3) for d in dims}}
    tag_consistency = sum(1 for it, row, det in zip(sample, rows, detail) if det["info"]["tag_verdict"] == row["verdict"]) / max(len(sample), 1)
    citation_rate = sum(1 for row, det in zip(rows, detail) if det["info"]["ref_nums"]) / max(len(sample), 1)
    conflict_n = sum(1 for it in sample if it["conflict"])
    agreement = {
        "annotation_status": "automatic_proxy_only",
        "human_annotators": 0,
        "human_inter_annotator_kappa": None,
        "n_sample": len(sample),
        "cells": dict(cell_counts),
        "target_cells": {"V_ok__R_ok": "A 判定正确/RAG正确", "V_ok__R_err": "B 判定正确/RAG冲突或错误",
                         "V_err__R_ok": "C 判定错误/RAG正确", "V_err__R_err": "D 判定错误/RAG冲突或错误"},
        "auto_proxy": {
            "dimensions": stats,
            "by_cell": cell_stats,
            "verdict_tag_consistency_rate": round(tag_consistency, 4),
            "cites_reference_number_rate": round(citation_rate, 4),
            "conflict_items": conflict_n,
        },
        "limitations": [
            "No human annotators were available in this run; scores are rule-based automated proxy ratings (auto_proxy_v1), not human labels.",
            "Cohen's kappa between two human annotators cannot be computed; use annotations_human_template.csv for independent human annotation.",
            "The rubric requires human validation of proxy-vs-human correlation before relying on proxy scores as faithfulness evidence.",
        ],
    }
    with open(out / "agreement.json", "w", encoding="utf-8") as f:
        json.dump(agreement, f, ensure_ascii=False, indent=2)

    # report + typical examples
    def ex_for(cell, n=1):
        return [it for it in sample if it["cell"] == cell][:n]

    lines = []
    lines.append("# Explanation Faithfulness Evaluation (faith-v1)\n")
    lines.append("> Date: 2027-01-02. Model outputs: Stage3 RFT+GRPO (unseen 4,817) RAG outputs from 5 test sets (2,400 items).\n")
    lines.append("> **IMPORTANT**: No human annotations were produced in this run. `annotations.csv` contains rule-based proxy ratings (`annotator=auto_proxy_v1`); `agreement.json` records `human_inter_annotator_kappa=null`. Use `annotations_human_template.csv` for the required two-human annotation and kappa calculation.\n")
    lines.append("## Sample stratification (160 items, 40 per cell when available)\n")
    lines.append("| Cell | Rubric meaning | n |\n|---|---|---:|\n")
    for c in ["V_ok__R_ok", "V_ok__R_err", "V_err__R_ok", "V_err__R_err"]:
        lines.append(f"| {c} | {agreement['target_cells'].get(c,'')} | {cell_counts.get(c,0)} |\n")
    lines.append("\n## Automated proxy scores (1-5, higher is better)\n")
    lines.append("| Dimension | Mean | Std | Distribution |\n|---|---:|---:|---|\n")
    for d in dims:
        s = stats[d]
        lines.append(f"| {d} | {s['mean']:.3f} | {s['std']:.3f} | {s['dist']} |\n")
    lines.append("\n- Verdict-tag consistency rate: %.4f\n- Ref-number citation rate: %.4f\n- Conflict items in sample: %d\n" % (tag_consistency, citation_rate, conflict_n))
    lines.append("\n## Proxy scores by stratum\n")
    lines.append("| Cell | n | visual | rag_citation | conflict | verdict_cons | hallucination |\n|---|---:|---:|---:|---:|---:|---:|\n")
    for c, cs in cell_stats.items():
        lines.append(f"| {c} | {cs['n']} | {cs['visual_grounding']} | {cs['rag_citation']} | {cs['conflict_handling']} | {cs['verdict_consistency']} | {cs['hallucination']} |\n")
    lines.append("\n## Typical examples\n")
    for cell, label in [("V_ok__R_ok", "correct/correct"), ("V_ok__R_err", "verdict correct / RAG conflict"), ("V_err__R_ok", "verdict error / RAG correct"), ("V_err__R_err", "both error")]:
        exs = ex_for(cell, 2)
        for it in exs:
            lines.append(f"### {label} — sample {it['sample_id']} ({it['dataset']})\n")
            lines.append(f"- label={it['label']}, verdict={it['verdict']}, rag_verdict={it['rag_verdict']}, conflict={it['conflict']}\n")
            lines.append(f"- query: `{it['query_image']}`\n")
            lines.append("- output preview:\n```\n" + clean_text(it["model_output"])[:700] + "\n```\n")
    lines.append("\n## Notes / how to complete human evaluation\n")
    lines.append("- The rubric (`docs/faithfulness_rubric.md`) requires two independent human annotators on the 160 items, Cohen's kappa on 40-item pilot, arbitration for >1-point disagreements, and proxy-human correlation validation.\n")
    lines.append("- This run provides the complete stratified sample (`sample_160.jsonl`), auto proxy baseline (`annotations.csv`, `auto_scores.jsonl`), blank human templates (`annotations_human_template.csv`), and machine-readable stats (`agreement.json`).\n")
    lines.append("- After human annotation, replace/merge `annotations.csv` with human rows and compute kappa + means using the same dimension names.\n")
    (out / "report.md").write_text("".join(lines), encoding="utf-8")
    print(json.dumps({"out": str(out), "n": len(sample), "cells": dict(cell_counts), "stats": stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
