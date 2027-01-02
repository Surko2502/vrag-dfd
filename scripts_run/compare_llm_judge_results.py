"""Compare baseline vs mitigation LLM-as-a-judge faithfulness results (after Codex judge rerun)."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIMS = ["visual_grounding", "rag_citation", "conflict_handling", "verdict_consistency", "hallucination"]


def load_jsonl(path):
    out = {}
    p = Path(path)
    if not p.exists():
        return out
    for l in open(p, encoding="utf-8"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("error") or not isinstance(r.get("scores"), dict):
            continue
        if all(d in r["scores"] for d in DIMS):
            out[int(r["sample_id"])] = r
    return out


def stats(rows):
    out = {}
    for d in DIMS:
        vals = [rows[i]["scores"][d] for i in sorted(rows)]
        if vals:
            out[d] = {"n": len(vals), "mean": round(statistics.mean(vals), 3),
                      "std": round(statistics.pstdev(vals), 3) if len(vals) > 1 else 0.0}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-dir", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/llm_judge"))
    ap.add_argument("--mitigation-dir", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/llm_judge_mitigation"))
    ap.add_argument("--out-dir", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/mitigation"))
    args = ap.parse_args()
    base, mit = Path(args.baseline_dir), Path(args.mitigation_dir)
    res = {"baseline_dir": str(base), "mitigation_dir": str(mit), "variants": {}}
    for tag in ["A", "B"]:
        b = load_jsonl(base / f"llm_judge_{tag}.jsonl")
        m = load_jsonl(mit / f"llm_judge_{tag}.jsonl")
        common = sorted(set(b) & set(m))
        if not common:
            res["variants"][tag] = {"n_common": 0}
            continue
        dim_res = {}
        for d in DIMS:
            bv = [b[i]["scores"][d] for i in common]
            mv = [m[i]["scores"][d] for i in common]
            diffs = [m[i]["scores"][d] - b[i]["scores"][d] for i in common]
            dim_res[d] = {
                "baseline_mean": round(statistics.mean(bv), 3),
                "mitigation_mean": round(statistics.mean(mv), 3),
                "delta_mean": round(statistics.mean(diffs), 3),
                "baseline_std": round(statistics.pstdev(bv), 3),
                "mitigation_std": round(statistics.pstdev(mv), 3),
                "improved": sum(1 for x in diffs if x > 0),
                "worse": sum(1 for x in diffs if x < 0),
                "same": sum(1 for x in diffs if x == 0),
                "dist_baseline": dict(sorted(Counter(bv).items())),
                "dist_mitigation": dict(sorted(Counter(mv).items())),
            }
        res["variants"][tag] = {"n_common": len(common), "dimensions": dim_res}
        # also compare judge agreement if both agreement files exist
    for label, d in [("baseline", base), ("mitigation", mit)]:
        p = d / "llm_judge_agreement.json"
        if p.exists():
            a = json.load(open(p, encoding="utf-8"))
            res[f"{label}_agreement"] = a.get("inter_judge_agreement")
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    with open(out / "llm_judge_comparison.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    lines = ["# LLM-judge Baseline vs Mitigation Comparison\n\n"]
    for tag in ["A", "B"]:
        v = res["variants"].get(tag, {})
        if not v.get("n_common"):
            lines.append(f"## Judge {tag}: no paired results\n\n")
            continue
        lines.append(f"## Judge {tag} (n={v['n_common']})\n\n")
        lines.append("| Dimension | Baseline | Mitigation | Δ | Improved / Worse / Same |\n|---|---:|---:|---:|---|\n")
        for d in DIMS:
            x = v["dimensions"][d]
            lines.append(f"| {d} | {x['baseline_mean']} | {x['mitigation_mean']} | {x['delta_mean']:+.3f} | {x['improved']} / {x['worse']} / {x['same']} |\n")
        lines.append("\n")
    (out / "llm_judge_comparison.md").write_text("".join(lines), encoding="utf-8")
    print(json.dumps({"out_dir": str(out), "variants": {k: v.get("n_common") for k, v in res["variants"].items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
