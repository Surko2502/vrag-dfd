# -*- coding: utf-8 -*-
"""Postprocess qwen3-vl-plus generated F-CoT into clean Stage2 training JSONLs."""
import json
import os
import random
import re
import shutil
from collections import Counter
from pathlib import Path

BASE = Path("D:/vrag_tmp/fcot_stage")
OUT = Path("D:/vrag_tmp/fcot_qwen")
SYS = Path("D:/VRAG-LLM-DFD/scripts_run/prompts.txt").read_text(encoding="utf-8")
PIL = BASE / "pilot_cache.jsonl"
CACHE = BASE / "fcot_qwen_all_cache.jsonl"
PROMPTS = BASE / "prompts_all_8719.jsonl"
TAGS = [
    ("<Preliminary Visual Analysis>", "</Preliminary Visual Analysis>"),
    ("<RAG Reference Information Analysis>", "</RAG Reference Information Analysis>"),
    ("<Fusion, Reasoning, and Decision>", "</Fusion, Reasoning, and Decision>"),
]
VERDICT_RE = re.compile(r"<verdict>\s*(Real|Fake)\s*</verdict>", re.I)


def normalize(text, label):
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t).strip()
    target = "Fake" if label == "FAKE" else "Real"
    # Repair missing closing Fusion tag (observed in ~20% pilot) before verdict.
    if "<Fusion, Reasoning, and Decision>" in t and "</Fusion, Reasoning, and Decision>" not in t:
        t = re.sub(r"\s*(<verdict>\s*(?:Real|Fake)\s*</verdict>)", r"\n\n</Fusion, Reasoning, and Decision>\n\1", t, count=1, flags=re.I)
    # Ensure other closing tags exist before the next opening tag if missing
    for idx, (op, cl) in enumerate(TAGS):
        if op in t and cl not in t:
            nxt = TAGS[idx + 1][0] if idx + 1 < len(TAGS) else "<verdict>"
            pos = t.find(nxt, t.find(op) + len(op))
            if pos > 0:
                t = t[:pos].rstrip() + f"\n{cl}\n\n" + t[pos:]
    return t.strip()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prompts = {}
    for l in open(PROMPTS, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); prompts[r["id"]] = r
    cache = {}
    for l in open(CACHE, encoding="utf-8"):
        if l.strip():
            try:
                r = json.loads(l); cache[r["id"]] = r
            except Exception:
                pass
    print("prompts", len(prompts), "cache", len(cache), flush=True)

    stats = Counter()
    tok_in = tok_out = 0
    records = []
    failed = []
    for pid, p in prompts.items():
        c = cache.get(pid)
        if not c or not c.get("content"):
            failed.append(pid)
            continue
        label = p["label"].upper()
        target = "Fake" if label == "FAKE" else "Real"
        content = normalize(c["content"], label)
        ms = list(VERDICT_RE.finditer(content))
        ok = True
        issues = []
        if len(ms) != 1 or ms[0].group(1).lower() != target.lower():
            ok = False; issues.append("verdict")
        for op, cl in TAGS:
            if op not in content or cl not in content:
                ok = False; issues.append("tag:" + op[:12])
        if not ok:
            stats["invalid"] += 1
            failed.append(pid + ":" + ",".join(issues))
            continue
        # ensure closing Fusion present
        tok_in += int(c.get("prompt_tokens", 0) or 0)
        tok_out += int(c.get("completion_tokens", 0) or 0)
        rec = {
            "id": pid,
            "dataset": p["dataset"],
            "label": label,
            "source_rel": p.get("source_rel", ""),
            "user_content": p["user_content"],
            "assistant": content,
        }
        records.append(rec)
        stats["valid"] += 1
        stats["ds_" + p["dataset"]] += 1
        if p.get("refs"):
            labs = [x.get("label", "") for x in p["refs"]]
            nf = sum(1 for l in labs if "real" not in str(l).lower())
            if ("FAKE" if nf >= 3 else "REAL") != label:
                stats["ext_conflict"] += 1

    ff = [r for r in records if r["dataset"] == "ffpp"]
    ext = [r for r in records if r["dataset"] != "ffpp"]
    print("valid", len(records), "ff", len(ff), "ext", len(ext), "failed", len(failed), flush=True)

    def row_ff(r):
        return {
            "id": r["id"],
            "images": [r["source_rel"]],
            "messages": [
                {"role": "system", "content": SYS},
                {"role": "user", "content": r["user_content"]},
                {"role": "assistant", "content": r["assistant"]},
            ],
        }

    ff_rows = [row_ff(r) for r in ff]
    with open(OUT / "fcot_qwen35_plus_ffpp_unique.jsonl", "w", encoding="utf-8") as f:
        for x in ff_rows: f.write(json.dumps(x, ensure_ascii=False) + "\n")

    # 1:1 balanced: oversample the smaller class up to the larger class size
    real = [r for r in ff if r["label"] == "REAL"]
    fake = [r for r in ff if r["label"] == "FAKE"]
    target = max(len(real), len(fake))
    if target > 0:
        rng = random.Random(42)
        def oversample(pool, n):
            out = []
            while len(out) < n:
                rr = list(pool); rng.shuffle(rr); out += rr
            return out[:n]
        real_s = oversample(real, target)
        fake_s = oversample(fake, target)
        bal = real_s + fake_s
        out_rows = [row_ff(r) for r in bal]
        rng.shuffle(out_rows)
        with open(OUT / "fcot_qwen35_plus_ffpp_balanced.jsonl", "w", encoding="utf-8") as f:
            for x in out_rows: f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print("balanced", len(out_rows), "real_target", target, "unique_real", len(real), "unique_fake", len(fake), flush=True)

    ext_rows = []
    for r in ext:
        rel = r["source_rel"]  # e.g. cdf_v1/real/...png
        ext_rows.append({
            "id": r["id"],
            "images": [f"/root/autodl-tmp/external_train/{rel}"],
            "messages": [
                {"role": "system", "content": SYS},
                {"role": "user", "content": r["user_content"]},
                {"role": "assistant", "content": r["assistant"]},
            ],
        })
    with open(OUT / "fcot_qwen35_plus_ext2000.jsonl", "w", encoding="utf-8") as f:
        for x in ext_rows: f.write(json.dumps(x, ensure_ascii=False) + "\n")

    summary = {
        "stats": dict(stats), "failed": failed, "tok_in": tok_in, "tok_out": tok_out,
        "est_cost_rmb": round(tok_in / 1e6 * 1.0 + tok_out / 1e6 * 10.0, 2),
        "ff_unique": len(ff_rows), "ext_rows": len(ext_rows),
        "avg_ff_assistant_chars": round(sum(len(r["assistant"]) for r in ff) / max(len(ff), 1), 1),
        "avg_ext_assistant_chars": round(sum(len(r["assistant"]) for r in ext) / max(len(ext), 1), 1),
    }
    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False)[:2000], flush=True)


if __name__ == "__main__":
    main()
