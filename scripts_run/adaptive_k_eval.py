"""P3：自适应 top-k 校准与评估（按源留出，OOF reranker 分数）。

用法：
  python scripts_run/adaptive_k_eval.py \
    --input deepfake_RAG/results/eval-ffpp-sowaiba-clip_lora/top50.jsonl \
    --config configs/reranker_rr-v1.json \
    --out deepfake_RAG/adaptive_k_v1.json
"""
import argparse, json, sys, math
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deepfake_RAG"))
from labels import label_to_real_fake
from reranker import build_features, make_model, source_key

def is_fake(l): return label_to_real_fake(l) == "Fake"
def metrics(pairs, ks):
    ex, bn, acc = [], [], []
    for (q, cands), k in zip(pairs, ks):
        top = cands[:k]; labs = [c.get("label", "") for c in top]
        tl = q.get("true_label", ""); qf = is_fake(tl)
        ex.append(sum(1 for l in labs if l == tl) / max(1, len(labs)))
        bn.append(sum(1 for l in labs if is_fake(l) == qf) / max(1, len(labs)))
        vf = sum(1 for l in labs if is_fake(l))
        acc.append(1.0 if ((vf > len(labs) / 2) == qf) else 0.0)
    return {"precision_exact": float(np.mean(ex)), "precision_binary": float(np.mean(bn)), "label_acc": float(np.mean(acc))}

def pick_k_sim(cands, tau, min_k, max_k):
    keep = sum(1 for c in cands if c.get("similarity", 0) >= tau)
    return max(min_k, min(keep, max_k, len(cands)))

def pick_k_rerank(cands_rr, tau_r, min_k, max_k):
    keep = sum(1 for c in cands_rr if c.get("rerank_score", 0) >= tau_r)
    return max(min_k, min(keep, max_k, len(cands_rr)))

def pick_k_elbow(cands, min_k, max_k):
    sims = [c.get("similarity", 0.0) for c in cands]
    if len(sims) < 2: return min_k
    order = np.argsort(-np.asarray(sims)); gaps = np.asarray(sims)[order[:-1]] - np.asarray(sims)[order[1:]]
    return max(min_k, min(int(np.argmax(gaps)) + 1, max_k, len(sims)))

def pick_k_entropy(cands, min_k, max_k):
    cnt = Counter(c.get("label", "") for c in cands[:max_k]); total = sum(cnt.values())
    if total == 0: return min_k
    p = np.array([v / total for v in cnt.values()]); ent = float(-(p * np.log(p + 1e-9)).sum())
    k = int(min_k + (ent / (np.log(max(len(cnt), 2)) + 1e-9)) * (max_k - min_k))
    return max(min_k, min(k, max_k, len(cands)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--config", default="configs/reranker_rr-v1.json")
    ap.add_argument("--out", default="deepfake_RAG/adaptive_k_v1.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    feats = cfg["features"]; kind = cfg.get("model", "logistic"); top_n = int(cfg.get("candidate_top_n", 50))
    qs = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    groups = np.array([source_key(q) for q in qs])

    # OOF reranker scores
    oof_scores = [None] * len(qs)
    for tr, te in GroupKFold(n_splits=5).split(qs, groups=groups):
        Xtr, ytr = [], []; deg = {}
        for i in tr:
            q = qs[i]; cands = q["candidates"][:top_n]
            X, y = build_features(q, cands, feats, deg); Xtr.extend(X); ytr.extend(y)
        m = make_model(kind); m.fit(np.asarray(Xtr), np.asarray(ytr))
        for i in te:
            q = qs[i]; cands = q["candidates"][:top_n]
            X, _ = build_features(q, cands, feats, deg)
            oof_scores[i] = m.predict_proba(X)[:, 1].tolist()

    # split sources 50/50 calibration/test
    srcs = sorted(set(groups.tolist())); rng = np.random.default_rng(args.seed); rng.shuffle(srcs)
    calib = set(srcs[:len(srcs)//2]); test = set(srcs[len(srcs)//2:])
    pairs_all = []
    for i, q in enumerate(qs):
        cands = q["candidates"][:top_n]
        for c, s in zip(cands, oof_scores[i]): c["_rr"] = float(s)
        crr = sorted(cands, key=lambda c: -c["_rr"])
        pairs_all.append((q, cands, crr))
    def eval_subset(subset, policy, param, min_k=3, max_k=10):
        pairs = [(q, cands if policy != "rerank_threshold" else crr) for (q, cands, crr) in pairs_all if source_key(q) in subset]
        ks = []
        for (q, cands) in pairs:
            if policy == "similarity_threshold": ks.append(pick_k_sim(cands, param, min_k, max_k))
            elif policy == "rerank_threshold": ks.append(pick_k_rerank(cands, param, min_k, max_k))
            elif policy == "elbow": ks.append(pick_k_elbow(cands, min_k, max_k))
            elif policy == "entropy": ks.append(pick_k_entropy(cands, min_k, max_k))
        m = metrics(pairs, ks); m["avg_k"] = float(np.mean(ks)); m["k_dist"] = {str(k): int(ks.count(k)) for k in sorted(set(ks))}
        m["n_queries"] = len(pairs)
        return m
    # fixed baselines on calib/test
    fixed = {}
    for split_name, subset in [("calib", calib), ("test", test)]:
        pairs = [(q, cands, crr) for (q, cands, crr) in pairs_all if source_key(q) in subset]
        fixed[split_name] = {}
        for k in [3, 5, 10]:
            pairs_k = [(q, c) for (q, c, crr) in pairs]
            fixed[split_name][f"k={k}"] = metrics(pairs_k, [k] * len(pairs_k))
    # policies calibration
    choices = []
    # similarity threshold grid
    sims_all = [c.get("similarity", 0) for (q, cands, crr) in pairs_all for c in cands]
    for tau in np.round(np.arange(0.30, 0.95, 0.02), 2):
        m = eval_subset(calib, "similarity_threshold", float(tau))
        choices.append(("similarity_threshold", {"tau": float(tau)}, m))
    for name, fn in [("elbow", lambda: eval_subset(calib, "elbow", None)), ("entropy", lambda: eval_subset(calib, "entropy", None))]:
        choices.append((name, {}, fn()))
    for tau_r in np.round(np.arange(0.05, 0.96, 0.05), 2):
        m = eval_subset(calib, "rerank_threshold", float(tau_r))
        choices.append(("rerank_threshold", {"tau_r": float(tau_r)}, m))
    # selection: avg_k in [3.5, 4.0] (20-30% reduction vs k=5), maximize precision_exact then precision_binary
    feas = [c for c in choices if 3.5 <= c[2]["avg_k"] <= 4.0]
    if not feas:
        # fallback: closest to 3.75
        feas = sorted(choices, key=lambda c: abs(c[2]["avg_k"] - 3.75))[:20]
    feas.sort(key=lambda c: (-c[2]["precision_exact"], -c[2]["precision_binary"]))
    best = feas[0]
    policy, params, cm = best
    tm = eval_subset(test, policy, params.get("tau", params.get("tau_r", None)))
    # also test best other policies for report
    by_policy = {}
    for p in ["similarity_threshold", "elbow", "entropy", "rerank_threshold"]:
        cs = [c for c in choices if c[0] == p]
        if not cs: continue
        cs.sort(key=lambda c: (-c[2]["precision_exact"], -c[2]["precision_binary"]))
        c = cs[0]; by_policy[p] = {"calib": c[2], "params": c[1], "test": eval_subset(test, p, c[1].get("tau", c[1].get("tau_r", None)))}
    cfg_out = {"version": "adaptive-k-v1", "policy": policy, "min_k": 3, "max_k": 10,
               "tau": float(params.get("tau", 0.62)), "tau_r": float(params.get("tau_r", 0.55)),
               "feature_version": "rr-v1", "calibration_split": "10/20 sources (OOF reranker scores)",
               "selection_rule": "calib avg_k in [3.5,4.0], maximize precision@k_used_exact then binary",
               "calib_metrics": cm, "test_metrics": tm, "fixed_baselines": fixed,
               "all_policies_best_on_calib": by_policy,
               "notes": "test sources held out of threshold selection; reranker scores are OOF (GroupKFold by source)"}
    json.dump(cfg_out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(cfg_out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
