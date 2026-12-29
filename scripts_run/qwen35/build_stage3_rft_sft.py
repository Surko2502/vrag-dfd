# -*- coding: utf-8 -*-
"""Filter Stage3 RFT candidates and build mixed SFT data (RFT CoT + F-CoT anchors + shortQA replay)."""
import json
import os
import random
import re
from collections import Counter

PROMPTS = "/dev/shm/stage3/stage3_rft_prompts_1500.jsonl"
CAND = "/dev/shm/stage3/rft_candidates.jsonl"
OUT = "/dev/shm/stage3/stage3_rft_sft.jsonl"
FILTERED = "/dev/shm/stage3/rft_filtered.jsonl"
STATS_OUT = "/dev/shm/stage3/build_stats.json"
SYS = "/root/autodl-tmp/r5_work/scripts_run/prompts.txt"
SYS1 = "/root/autodl-tmp/r5_work/scripts_run/prompts_stage1.txt"
EXT_FCOT = "/root/autodl-tmp/fcot_qwen35_plus/fcot_qwen35_plus_ext2000.jsonl"
FF_FCOT = "/root/autodl-tmp/fcot_qwen35_plus/fcot_qwen35_plus_ffpp_balanced.jsonl"
EXT_QA = "/root/autodl-tmp/external_train/stage1_external_1000pairs.jsonl"
FF_QA_BASE = "/root/autodl-tmp/rft/rft_base_prompts.jsonl"

TAGS = [
    ("<Preliminary Visual Analysis>", "</Preliminary Visual Analysis>"),
    ("<RAG Reference Information Analysis>", "</RAG Reference Information Analysis>"),
    ("<Fusion, Reasoning, and Decision>", "</Fusion, Reasoning, and Decision>"),
]
VRE = re.compile(r"<verdict>\s*(Real|Fake)\s*</verdict>", re.I)


def parse_verdict(t):
    ms = VRE.findall(t or "")
    if len(ms) != 1:
        return None
    return ms[0].upper()


def valid_completion(text, true_label):
    if not text or len(text) < 300 or len(text) > 8500:
        return False
    if "<think" in text.lower() or "Ground-Truth" in text:
        return False
    for op, cl in TAGS:
        if op not in text or cl not in text:
            return False
    v = parse_verdict(text)
    if v is None or v != true_label.upper():
        return False
    if text.count("Fake") + text.count("REAL") > 80:
        return False
    if re.search(r"(Fake\s*){5,}", text) or re.search(r"(Real\s*){5,}", text):
        return False
    words = text.split()
    if len(set(words)) / max(len(words), 1) < 0.08:
        return False
    return True


def main():
    sysp = open(SYS, encoding="utf-8").read()
    sys1 = open(SYS1, encoding="utf-8").read()
    rng = random.Random(42)
    prompts = {}
    for l in open(PROMPTS, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); prompts[r["id"]] = r
    stats = Counter()
    filtered = []
    for l in open(CAND, encoding="utf-8"):
        if not l.strip():
            continue
        c = json.loads(l)
        p = prompts.get(c["id"])
        if p is None:
            stats["no_prompt"] += 1
            continue
        lab = str(c["label"]).upper()
        comps = c.get("completions", [])
        good = [t for t in comps if valid_completion(t, lab)]
        stats["prompts_total"] += 1
        stats["candidates_total"] += len(comps)
        stats["prompts_with_valid"] += int(bool(good))
        stats["valid_candidates"] += len(good)
        stats["valid_count_" + str(len(good))] += 1
        if not good:
            continue
        chosen = min(good, key=len)
        conflict = bool(c.get("conflict", False))
        rec = {
            "id": c["id"], "dataset": c.get("dataset"), "domain": c.get("domain"),
            "label": lab, "rag_verdict": c.get("rag_verdict"), "n_fake": c.get("n_fake"),
            "conflict": conflict, "images": p["images"],
            "user": p["messages"][0]["content"], "assistant": chosen,
            "valid_count": len(good),
        }
        filtered.append(rec)
        stats["label_" + lab] += 1
        stats["conflict_with_valid"] += int(conflict)
    stats["filtered_rows"] = len(filtered)

    rft_rows = []
    for rec in filtered:
        w = 2 if rec["conflict"] else 1
        for k in range(w):
            rft_rows.append({
                "id": rec["id"] + ("" if k == 0 else "_conf2"),
                "source": "rft",
                "images": rec["images"],
                "messages": [
                    {"role": "system", "content": sysp},
                    {"role": "user", "content": rec["user"]},
                    {"role": "assistant", "content": rec["assistant"]},
                ],
            })
    stats["rft_sft_rows"] = len(rft_rows)

    ext_anchor = [json.loads(l) for l in open(EXT_FCOT, encoding="utf-8") if l.strip()]
    for r in ext_anchor:
        r["source"] = "anchor_ext"
    stats["anchor_ext_rows"] = len(ext_anchor)
    ff_all = [json.loads(l) for l in open(FF_FCOT, encoding="utf-8") if l.strip()]
    by_lab = {"REAL": [], "FAKE": []}
    seen = set()
    for r in ff_all:
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        v = parse_verdict(r["messages"][2]["content"])
        if v in by_lab:
            by_lab[v].append(r)
    ff_anchor = []
    for lab in ["REAL", "FAKE"]:
        pool = by_lab[lab]
        rng.shuffle(pool)
        take = pool[:500]
        for r in take:
            r = dict(r); r["source"] = "anchor_ff"; ff_anchor.append(r)
    stats["anchor_ff_rows"] = len(ff_anchor)

    ext_qa = []
    for l in open(EXT_QA, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        ext_qa.append({
            "id": "qa_ext_" + str(r.get("id", len(ext_qa))), "source": "replay_ext",
            "images": r["images"],
            "messages": [{"role": "system", "content": sys1}] + r["messages"],
        })
    stats["replay_ext_rows"] = len(ext_qa)
    ffbase = [json.loads(l) for l in open(FF_QA_BASE, encoding="utf-8") if l.strip()]
    by_lab_ff = {"REAL": [], "FAKE": []}
    for r in ffbase:
        lab = str(r["label"]).upper()
        if lab in by_lab_ff:
            by_lab_ff[lab].append(r)
    qa_template = '<image> Is the pictured face real or manipulated? Answer with either "Verdict: FAKE" or "Verdict: REAL".'
    ff_qa = []
    for lab in ["REAL", "FAKE"]:
        pool = list(by_lab_ff[lab]); rng.shuffle(pool)
        for r in pool[:640]:
            ans = "Verdict: Fake" if lab == "FAKE" else "Verdict: Real"
            ff_qa.append({
                "id": "qa_ff_" + str(r.get("id", len(ff_qa))), "source": "replay_ff",
                "images": r["images"],
                "messages": [{"role": "system", "content": sys1},
                             {"role": "user", "content": qa_template},
                             {"role": "assistant", "content": ans}],
            })
    stats["replay_ff_rows"] = len(ff_qa)

    allrows = rft_rows + ext_anchor + ff_anchor + ext_qa + ff_qa
    rng.shuffle(allrows)
    with open(FILTERED, "w", encoding="utf-8") as f:
        for r in filtered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT, "w", encoding="utf-8") as f:
        for r in allrows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["total_rows"] = len(allrows)
    src_counts = Counter(r["source"] for r in allrows)
    stats.update({"src_" + k: v for k, v in src_counts.items()})
    lab_counts = Counter()
    for r in allrows:
        a = r["messages"][-1]["content"]
        v = parse_verdict(a)
        if v is None:
            if "Verdict: Fake" in a:
                v = "FAKE"
            elif "Verdict: Real" in a:
                v = "REAL"
        lab_counts[v] += 1
    for k, v in lab_counts.items():
        stats["sft_verdict_" + str(k)] = v
    with open(STATS_OUT, "w", encoding="utf-8") as f:
        json.dump(dict(stats), f, ensure_ascii=False, indent=2)
    print("STATS", dict(stats), flush=True)
    print("SOURCES", dict(src_counts), flush=True)
    print("SFT_LABELS", dict(lab_counts), flush=True)


if __name__ == "__main__":
    main()
