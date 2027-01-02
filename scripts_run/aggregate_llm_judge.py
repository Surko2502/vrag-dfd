"""Aggregate LLM-as-a-judge faithfulness scores (variants A/B) into agreement/report artifacts.

Computes per-dimension means/std/distributions, by-cell statistics, A-vs-B quadratic weighted Cohen's kappa
and exact/±1 agreement, optional Spearman correlation with the rule-based auto_proxy baseline, and writes
llm_judge_agreement.json + llm_judge_report.md.
"""
import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIMS = ["visual_grounding", "rag_citation", "conflict_handling", "verdict_consistency", "hallucination"]


def load_ann(path):
    rows = []
    if not path or not Path(path).exists():
        return rows
    for l in open(path, encoding="utf-8"):
        if not l.strip():
            continue
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("error"):
            continue
        sc = r.get("scores")
        if not isinstance(sc, dict):
            continue
        if all(d in sc for d in DIMS):
            rows.append(r)
    return rows


def quadratic_weighted_kappa(pairs):
    """pairs: list of (a,b) integers 1..5."""
    n = len(pairs)
    if n == 0:
        return None
    K = 5
    O = [[0] * K for _ in range(K)]
    for a, b in pairs:
        O[a - 1][b - 1] += 1
    row = [sum(O[i]) for i in range(K)]
    col = [sum(O[i][j] for i in range(K)) for j in range(K)]
    num = 0.0
    den = 0.0
    for i in range(K):
        for j in range(K):
            # quadratic disagreement weight: 0 on diagonal, 1 for maximally distant ratings
            w = ((i - j) ** 2) / ((K - 1) ** 2)
            num += w * O[i][j]
            den += w * (row[i] * col[j] / n)
    if den == 0:
        return 1.0 if num == 0 else 0.0
    return 1.0 - num / den


def spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)) * sum((ry[i] - my) ** 2 for i in range(n)))
    return num / den if den else None


def describe(rows, dim, cell=None):
    vals = [r["scores"][dim] for r in rows if cell is None or r.get("cell") == cell]
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "mean": round(statistics.mean(vals), 3),
            "std": round(statistics.pstdev(vals), 3), "min": min(vals), "max": max(vals),
            "dist": dict(sorted(Counter(vals).items()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/llm_judge/llm_judge_A.jsonl"))
    ap.add_argument("--b", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/llm_judge/llm_judge_B.jsonl"))
    ap.add_argument("--packet", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/llm_judge/llm_judge_prompts.jsonl"))
    ap.add_argument("--auto-proxy", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/auto_scores.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/llm_judge"))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    packet = {}
    if Path(args.packet).exists():
        for l in open(args.packet, encoding="utf-8"):
            if l.strip():
                p = json.loads(l)
                packet[p["sample_id"]] = p

    A = load_ann(args.a)
    B = load_ann(args.b)
    for rows, tag in [(A, "A"), (B, "B")]:
        for r in rows:
            p = packet.get(r["sample_id"], {})
            r["cell"] = p.get("cell")
            r["dataset"] = p.get("dataset")

    res = {"annotation_status": "llm_as_judge" if (A or B) else "no_judge_results",
           "human_annotators": 0,
           "human_inter_annotator_kappa": None,
           "variants": {}}
    for tag, rows in [("A", A), ("B", B)]:
        if not rows:
            continue
        res["variants"][tag] = {
            "n": len(rows),
            "models": sorted(set(r.get("model", "?") for r in rows)),
            "dimensions": {d: describe(rows, d) for d in DIMS},
            "by_cell": {cell: {d: describe(rows, d, cell) for d in DIMS}
                        for cell in sorted(set(r.get("cell") for r in rows if r.get("cell")))},
            "by_dataset": {ds: {d: describe([r for r in rows if r.get("dataset") == ds], d) for d in DIMS}
                           for ds in sorted(set(r.get("dataset") for r in rows if r.get("dataset")))},
        }

    # Pairwise agreement A vs B
    amap = {r["sample_id"]: r for r in A}
    bmap = {r["sample_id"]: r for r in B}
    common = sorted(set(amap) & set(bmap))
    agreement = None
    if common:
        agreement = {"n_common": len(common), "per_dimension": {}}
        for d in DIMS:
            pairs = [(int(amap[i]["scores"][d]), int(bmap[i]["scores"][d])) for i in common]
            exact = sum(1 for a, b in pairs if a == b) / len(pairs)
            within1 = sum(1 for a, b in pairs if abs(a - b) <= 1) / len(pairs)
            mad = sum(abs(a - b) for a, b in pairs) / len(pairs)
            agreement["per_dimension"][d] = {
                "quadratic_weighted_cohen_kappa": None if (k := quadratic_weighted_kappa(pairs)) is None else round(k, 4),
                "exact_agreement": round(exact, 4),
                "within1_agreement": round(within1, 4),
                "mean_abs_diff": round(mad, 4),
                "mean_A": round(statistics.mean(a for a, _ in pairs), 3),
                "mean_B": round(statistics.mean(b for _, b in pairs), 3),
            }
        all_k = [v["quadratic_weighted_cohen_kappa"] for v in agreement["per_dimension"].values() if v["quadratic_weighted_cohen_kappa"] is not None]
        agreement["mean_dimension_kappa"] = round(statistics.mean(all_k), 4) if all_k else None
        res["inter_judge_agreement"] = agreement

    # Rule-based auto proxy correlation
    auto = {}
    if Path(args.auto_proxy).exists():
        for l in open(args.auto_proxy, encoding="utf-8"):
            try:
                o = json.loads(l)
                sc = o.get("scores", o)
                auto[sc.get("sample_id", sc.get("id"))] = sc
            except Exception:
                pass
    if auto and A:
        corr = {}
        for d in DIMS:
            xs, ys = [], []
            for r in A:
                a = auto.get(r["sample_id"])
                if a and d in a and d in r["scores"]:
                    xs.append(float(a[d])); ys.append(float(r["scores"][d]))
            rho = sp = None
            if len(xs) >= 3:
                rho = spearman(xs, ys)
            corr[d] = None if rho is None else round(rho, 4)
        res["auto_proxy_spearman_with_judge_A"] = corr

    with open(out / "llm_judge_agreement.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    # Markdown report
    lines = ["# FAQ / Explanation Faithfulness — LLM-as-a-Judge Report\n\n"]
    lines.append("> **Annotation status: LLM-as-a-judge, NOT human annotation.** `human_annotators=0`; no human Cohen's κ. "
                 "Inter-judge agreement below is judge–judge agreement.\n\n")
    for tag in ["A", "B"]:
        if tag not in res["variants"]:
            continue
        v = res["variants"][tag]
        lines.append(f"## Judge {tag} (n={v['n']}, models={v['models']})\n\n")
        lines.append("| Dimension | Mean | Std | Distribution |\n|---|---:|---:|---|\n")
        for d in DIMS:
            s = v["dimensions"][d]
            lines.append(f"| {d} | {s.get('mean','-')} | {s.get('std','-')} | {s.get('dist','-')} |\n")
        lines.append("\n### By cell\n\n| Cell | n | " + " | ".join(DIMS) + " |\n|---|---:|---|" + "---|" * len(DIMS) + "\n")
        for cell, cs in v["by_cell"].items():
            lines.append(f"| {cell} | {cs[DIMS[0]].get('n',0)} | " + " | ".join(str(cs[d].get('mean','-')) for d in DIMS) + " |\n")
        lines.append("\n")
    if agreement:
        lines.append(f"## Inter-judge agreement (A vs B, n={agreement['n_common']})\n\n")
        lines.append("| Dimension | Quadratic weighted κ | Exact agreement | Within-1 agreement | Mean abs diff |\n|---|---:|---:|---:|---:|\n")
        for d in DIMS:
            x = agreement["per_dimension"][d]
            lines.append(f"| {d} | {x['quadratic_weighted_cohen_kappa']} | {x['exact_agreement']} | {x['within1_agreement']} | {x['mean_abs_diff']} |\n")
        lines.append(f"\nMean dimension κ: **{agreement.get('mean_dimension_kappa')}**\n\n")
    if res.get("auto_proxy_spearman_with_judge_A"):
        lines.append("## Correlation with rule-based auto_proxy_v1 (Spearman)\n\n| Dimension | Spearman ρ |\n|---|---:|\n")
        for d, c in res["auto_proxy_spearman_with_judge_A"].items():
            lines.append(f"| {d} | {c} |\n")
        lines.append("\n")
    lines.append("## Limitations\n\n"
                 "- LLM judge is an automated proxy, not human annotation; human κ is not available.\n"
                 "- Same-family judges may have self-preference bias; prefer a strong independent multi-modal judge.\n"
                 "- Always inspect judge evidence fields and a small human-validated subset before claiming human-level faithfulness.\n")
    (out / "llm_judge_report.md").write_text("".join(lines), encoding="utf-8")
    print(json.dumps({"out_dir": str(out), "variants": {k: v["n"] for k, v in res["variants"].items()},
                      "common": len(common) if 'common' in locals() else 0}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
