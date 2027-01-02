"""Validate and merge Codex-as-judge per-batch JSONL outputs into llm_judge_A/B.jsonl for aggregation."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIMS = ["visual_grounding", "rag_citation", "conflict_handling", "verdict_consistency", "hallucination"]


def load_batch_files(paths):
    out = []
    for p in sorted(sum(([Path(x) for x in (sorted(Path(d).glob("batch_*.jsonl")) if Path(d).is_dir() else [d])] for d in paths), [])):
        for ln, line in enumerate(open(p, encoding="utf-8"), 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception as e:
                print(f"BAD_JSON {p}:{ln} {e}", flush=True)
                continue
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/llm_judge"))
    ap.add_argument("--a-dir", default="")
    ap.add_argument("--b-dir", default="")
    ap.add_argument("--model", default="codex-llm-judge")
    args = ap.parse_args()
    root = Path(args.root)
    a_dir = Path(args.a_dir) if args.a_dir else root / "codex_out" / "A"
    b_dir = Path(args.b_dir) if args.b_dir else root / "codex_out" / "B"
    for variant, d in [("A", a_dir), ("B", b_dir)]:
        rows = load_batch_files([d])
        good = []
        seen = set()
        errors = []
        for r in rows:
            sid = r.get("sample_id")
            if sid in seen:
                errors.append((sid, "duplicate sample_id"))
                continue
            seen.add(sid)
            if r.get("error"):
                errors.append((sid, r.get("error")))
                continue
            sc = r.get("scores") or {}
            if not all(dm in sc and isinstance(sc[dm], (int, float)) and 1 <= int(sc[dm]) <= 5 for dm in DIMS):
                errors.append((sid, "invalid/incomplete scores"))
                continue
            rec = dict(r)
            rec.setdefault("variant", variant)
            rec.setdefault("annotator", f"codex_llm_judge_{variant}")
            rec.setdefault("model", args.model)
            rec["sample_id"] = sid
            good.append(rec)
        out = root / f"llm_judge_{variant}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for r in good:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(json.dumps({"variant": variant, "found": len(rows), "valid": len(good),
                          "unique_ids": len(seen), "errors": len(errors), "out": str(out)}, ensure_ascii=False))
        if errors:
            print("ERRORS_SAMPLE", errors[:10], flush=True)


if __name__ == "__main__":
    main()
