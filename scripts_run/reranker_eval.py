"""P3：reranker 的按源留出（GroupKFold / LeaveOneGroupOut）评估。

用法：
  python scripts_run/reranker_eval.py \
    --input deepfake_RAG/results/eval-ffpp-sowaiba-clip_lora/top50.jsonl \
    --config configs/reranker_rr-v1.json --out deepfake_RAG/rr-v1/oof_eval.json
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deepfake_RAG"))
from labels import label_to_real_fake
from reranker import build_features, make_model, source_key

def metrics(pairs):
    # pairs: list[(query, ordered_candidates)]
    ex, bn, maj = [], [], []
    for q, cands in pairs:
        top = cands[:5]
        labs = [c.get("label", "") for c in top]
        tl = q.get("true_label", "")
        ex.append(sum(1 for l in labs if l == tl) / max(1, len(labs)))
        qf = label_to_real_fake(tl) == "Fake"
        bn.append(sum(1 for l in labs if (label_to_real_fake(l) == "Fake") == qf) / max(1, len(labs)))
        vf = sum(1 for l in labs if label_to_real_fake(l) == "Fake")
        maj.append(1.0 if ((vf > len(labs) / 2) == qf) else 0.0)
    return {"precision@5_exact": float(np.mean(ex)), "precision@5_binary": float(np.mean(bn)), "label_acc@5": float(np.mean(maj))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--config", default="configs/reranker_rr-v1.json")
    ap.add_argument("--out", default="deepfake_RAG/rr-v1/oof_eval.json")
    ap.add_argument("--folds", default="group5,loso")
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    feats = cfg["features"]; kind = cfg.get("model", "hist_gradient_boosting"); top_n = int(cfg.get("candidate_top_n", 50))
    queries = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    groups = np.array([source_key(q) for q in queries])
    baseline = metrics([(q, q["candidates"][:top_n]) for q in queries])
    res = {"n_queries": len(queries), "n_sources": len(set(groups.tolist())), "baseline": baseline, "modes": {}}
    for mode in args.folds.split(","):
        if mode == "group5":
            splitter = GroupKFold(n_splits=5).split(queries, groups=groups)
        elif mode == "loso":
            splitter = LeaveOneGroupOut().split(queries, groups=groups)
        else:
            continue
        oof = [None] * len(queries)
        for tr_idx, te_idx in splitter:
            # build training pairs
            Xtr, ytr = [], []
            degraded = {}
            for i in tr_idx:
                q = queries[i]; cands = q["candidates"][:top_n]
                X, y = build_features(q, cands, feats, degraded)
                Xtr.extend(X); ytr.extend(y)
            m = make_model(kind); m.fit(np.asarray(Xtr), np.asarray(ytr))
            for i in te_idx:
                q = queries[i]; cands = q["candidates"][:top_n]
                X, _ = build_features(q, cands, feats, degraded)
                sc = m.predict_proba(X)[:, 1]
                order = np.argsort(-sc)
                rer = [cands[j] for j in order]
                oof[i] = (q, rer)
        # evaluate OOF
        allpairs = [(queries[i], oof[i][1]) for i in range(len(queries))]
        res["modes"][mode] = metrics(allpairs)
        # per-fold std for group5
        if mode == "group5":
            fold_vals = []
            splitter2 = GroupKFold(n_splits=5).split(queries, groups=groups)
            for _, te_idx in splitter2:
                fold_vals.append(metrics([(queries[i], oof[i][1]) for i in te_idx]))
            res["modes"][mode + "_fold_std"] = {k: float(np.std([f[k] for f in fold_vals])) for k in fold_vals[0]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
