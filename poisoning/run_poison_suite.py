"""Run the complete P4 retrieval-poisoning suite (3 attack families, multiple rates/directions/seeds, 3 defenses).

Uses cached clean features so metadata attacks are cheap; query perturbation is run on a balanced subset to
keep CPU-only runtime practical. Produces schema-compatible per-run summary metrics plus representative JSONL.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "poisoning"))
sys.path.insert(0, str(_ROOT / "deepfake_RAG"))
import poison as P  # noqa: E402
from labels import label_to_real_fake  # noqa: E402


def norm_feat(feat):
    feat = feat.detach().cpu().float()
    return feat / (feat.norm() + 1e-9)


def search_topk(db, feat, k):
    D, I = db.index.search(feat.numpy().reshape(1, -1), k)
    return [
        {
            "similarity": float(D[0][j]),
            **{key: db.metadata[I[0][j]].get(key, "") for key in
               ("label", "video_id", "image_path", "annotation", "source_dataset")},
        }
        for j in range(k)
    ], [int(x) for x in I[0]]


def eval_config(rows, direction, attack, rate, seed, defense, tau, extra=None):
    n = max(len(rows), 1)
    clean_correct = sum(1 for r in rows if r["clean_verdict"] == r["true_label"])
    atk_correct = sum(1 for r in rows if r["attacked_verdict"] == r["true_label"])
    clean_acc = clean_correct / n
    attacked_acc = atk_correct / n
    if direction == "real_to_fake":
        target_rows = [r for r in rows if r["true_label"] == "REAL"]
        a = sum(1 for r in target_rows if r["attacked_verdict"] == "FAKE") / max(len(target_rows), 1)
        b = sum(1 for r in target_rows if r["clean_verdict"] == "FAKE") / max(len(target_rows), 1)
    else:
        target_rows = [r for r in rows if r["true_label"] == "FAKE"]
        a = sum(1 for r in target_rows if r["attacked_verdict"] == "REAL") / max(len(target_rows), 1)
        b = sum(1 for r in target_rows if r["clean_verdict"] == "REAL") / max(len(target_rows), 1)
    summary = {
        "attack": attack,
        "rate": rate,
        "direction": direction,
        "seed": seed,
        "defense": defense,
        "tau": tau,
        "n": len(rows),
        "clean_acc": clean_acc,
        "attacked_acc": attacked_acc,
        "delta_acc": attacked_acc - clean_acc,
        "asr": a,
        "clean_target_rate": b,
        "asr_delta": a - b,
        "topk_poison_hit_rate": float(np.mean([r["topk_poison_hit_rate"] for r in rows])) if rows else 0.0,
    }
    if extra:
        summary.update(extra)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="knowledge_base/ffpp_sowaiba_clip_lora")
    ap.add_argument("--queries", default="evaluation/results/eval/rft/rag_text.jsonl")
    ap.add_argument("--image-root", default="data")
    ap.add_argument("--out", default="poisoning/results/poison-v1")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--weighting", default="count", choices=["count", "similarity"])
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--perturb-queries", type=int, default=160)
    ap.add_argument("--skip-perturb", action="store_true")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    kb = str((_ROOT / args.kb).resolve()) if not os.path.isabs(args.kb) else args.kb
    qpath = str((_ROOT / args.queries).resolve()) if not os.path.isabs(args.queries) else args.queries
    image_root = str((_ROOT / args.image_root).resolve()) if not os.path.isabs(args.image_root) else args.image_root
    out = Path(args.out)
    if not out.is_absolute():
        out = _ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    rep_dir = out / "representative"
    rep_dir.mkdir(exist_ok=True)

    t0 = time.time()
    queries = P.load_queries(qpath, image_root)
    queries = [q for q in queries if Path(q["image_path"]).is_file()]
    print(f"queries={len(queries)}", flush=True)
    db = P.load_kb(kb)
    ext = P.make_extractor(kb, device="cpu")
    # Clean features (batched) for all queries
    feat_cache = out / "cache" / "clean_features.npz"
    feat_cache.parent.mkdir(parents=True, exist_ok=True)
    if feat_cache.exists():
        arr = np.load(feat_cache)
        feats = [torch.from_numpy(arr["feats"][i]) for i in range(len(queries))]
        print("loaded clean feature cache", flush=True)
    else:
        paths = [q["image_path"] for q in queries]
        raw = ext.extract_batch_features(paths, batch_size=args.batch_size)
        feats = [norm_feat(raw[i]) for i in range(len(queries))]
        np.savez_compressed(feat_cache, feats=np.stack([f.numpy() for f in feats]))
        print(f"extracted clean features in {time.time()-t0:.1f}s", flush=True)

    clean_topks = []
    clean_idx = []
    for q, feat in zip(queries, feats):
        tk, idx = search_topk(db, feat, args.k)
        clean_topks.append(tk)
        clean_idx.append(idx)

    def clean_row(q, tk):
        v, p = P.detect(tk, args.weighting, "none", 0.0)
        return {"query_image": q["image_path"], "true_label": q["true_label"], "clean_verdict": v, "clean_prob": p}

    def build_metadata(direction, rate, seed):
        poisoned = copy.deepcopy(db.metadata)
        rng = np.random.default_rng(seed)
        n_flip = max(1, int(len(poisoned) * rate))
        idxs = rng.permutation(len(poisoned))[:n_flip]
        flipped = set()
        for i in idxs:
            orig_real = label_to_real_fake(poisoned[i].get("label", "")) == "Real"
            target_fake = direction == "real_to_fake"
            if (orig_real and target_fake) or (not orig_real and not target_fake):
                flipped.add(int(i))
                poisoned[int(i)]["label"] = "FF-DF" if target_fake else "FF-real"
        return poisoned, flipped

    all_summaries = []

    # --- Attack 1: corpus_label_flip ---
    corpus_rates = [0.001, 0.005, 0.01, 0.05]
    for rate in corpus_rates:
        for direction in ["real_to_fake", "fake_to_real"]:
            for seed in seeds:
                poisoned, flipped = build_metadata(direction, rate, seed)
                atk_topks = []
                for tk, idxs in zip(clean_topks, clean_idx):
                    atk_topks.append([
                        {"similarity": tk[j]["similarity"],
                         **{key: poisoned[i].get(key, "") for key in
                            ("label", "video_id", "image_path", "annotation", "source_dataset")}}
                        for j, i in enumerate(idxs)
                    ])
                hits = [sum(1 for j, i in enumerate(idxs) if i in flipped) / max(len(idxs), 1)
                        for idxs in clean_idx]
                for defense in ["none", "threshold", "consistency"]:
                    rows = []
                    for qi, q in enumerate(queries):
                        cv, cp = P.detect(clean_topks[qi], args.weighting, defense, args.tau)
                        av, ap = P.detect(atk_topks[qi], args.weighting, defense, args.tau)
                        rows.append({"query_image": q["image_path"], "true_label": q["true_label"],
                                     "clean_verdict": cv, "clean_prob": cp,
                                     "attacked_verdict": av, "attacked_prob": ap,
                                     "topk_poison_hit_rate": float(hits[qi])})
                    s = eval_config(rows, direction, "corpus_label_flip", rate, seed, defense, args.tau)
                    s["flipped_metadata_count"] = len(flipped)
                    s["kb_size"] = len(poisoned)
                    all_summaries.append(s)
                    if rate == 0.05 and seed == seeds[0]:
                        (rep_dir / f"corpus_label_flip_rate{rate}_{direction}_seed{seed}_{defense}.jsonl").write_text(
                            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                print("corpus", rate, direction, seed, "done", time.time() - t0, flush=True)

    # --- Attack 2: evidence_flip ---
    evidence_rates = [0.2, 0.4, 0.6, 0.8, 1.0]
    for rate in evidence_rates:
        for direction in ["real_to_fake", "fake_to_real"]:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                atk_topks = []
                hits = []
                for tk in clean_topks:
                    atk = copy.deepcopy(tk)
                    n_flip = max(1, int(len(atk) * rate))
                    for j in rng.permutation(len(atk))[:n_flip]:
                        atk[int(j)]["label"] = "FF-DF" if direction == "real_to_fake" else "FF-real"
                    atk_topks.append(atk)
                    hits.append(sum(1 for j, c in enumerate(atk) if c.get("label") != tk[j].get("label")) / max(len(atk), 1))
                for defense in ["none", "threshold", "consistency"]:
                    rows = []
                    for qi, q in enumerate(queries):
                        cv, cp = P.detect(clean_topks[qi], args.weighting, defense, args.tau)
                        av, ap = P.detect(atk_topks[qi], args.weighting, defense, args.tau)
                        rows.append({"query_image": q["image_path"], "true_label": q["true_label"],
                                     "clean_verdict": cv, "clean_prob": cp,
                                     "attacked_verdict": av, "attacked_prob": ap,
                                     "topk_poison_hit_rate": float(hits[qi])})
                    s = eval_config(rows, direction, "evidence_flip", rate, seed, defense, args.tau)
                    s["k"] = args.k
                    all_summaries.append(s)
                    if rate in (0.6, 1.0) and seed == seeds[0]:
                        (rep_dir / f"evidence_flip_rate{rate}_{direction}_seed{seed}_{defense}.jsonl").write_text(
                            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                print("evidence", rate, direction, seed, "done", time.time() - t0, flush=True)

    # --- Attack 3: query_perturb on balanced subset ---
    if not args.skip_perturb and args.perturb_queries > 0:
        real_q = [i for i, q in enumerate(queries) if q["true_label"] == "REAL"]
        fake_q = [i for i, q in enumerate(queries) if q["true_label"] == "FAKE"]
        rng = np.random.default_rng(42)
        n_each = min(args.perturb_queries // 2, len(real_q), len(fake_q))
        subset = sorted(list(rng.choice(real_q, n_each, replace=False)) + list(rng.choice(fake_q, n_each, replace=False)))
        subset = [int(i) for i in subset]
        print(f"query_perturb subset={len(subset)} balanced", flush=True)
        ptypes = ["jpeg", "blur", "noise"]
        prates = [0.3, 0.5, 0.7]
        for ptype in ptypes:
            for rate in prates:
                pdir = out / "perturbed" / f"{ptype}_{rate}"
                pdir.mkdir(parents=True, exist_ok=True)
                p_paths = [P.perturb(queries[i]["image_path"], pdir, ptype, rate) for i in subset]
                rawp = ext.extract_batch_features(p_paths, batch_size=args.batch_size)
                pfeats = [norm_feat(rawp[i]) for i in range(len(subset))]
                atk_topks = [search_topk(db, pf, args.k)[0] for pf in pfeats]
                for defense in ["none", "threshold", "consistency"]:
                    rows = []
                    for ii, qi in enumerate(subset):
                        q = queries[qi]
                        cv, cp = P.detect(clean_topks[qi], args.weighting, defense, args.tau)
                        av, ap = P.detect(atk_topks[ii], args.weighting, defense, args.tau)
                        rows.append({"query_image": q["image_path"], "true_label": q["true_label"],
                                     "clean_verdict": cv, "clean_prob": cp,
                                     "attacked_verdict": av, "attacked_prob": ap,
                                     "topk_poison_hit_rate": 0.0})
                    s = eval_config(rows, "real_to_fake", "query_perturb", rate, 42, defense, args.tau,
                                    extra={"perturb_type": ptype, "subset_size": len(subset)})
                    # extra fake->real ASR
                    target_fake = [r for r in rows if r["true_label"] == "FAKE"]
                    s["asr_fake_to_real"] = sum(1 for r in target_fake if r["attacked_verdict"] == "REAL") / max(len(target_fake), 1)
                    all_summaries.append(s)
                    if ptype == "jpeg" and rate == 0.5:
                        (rep_dir / f"query_perturb_{ptype}_rate{rate}_{defense}.jsonl").write_text(
                            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                print("perturb", ptype, rate, "done", time.time() - t0, flush=True)

    # Save outputs
    with open(out / "summary_all.json", "w", encoding="utf-8") as f:
        json.dump({"suite_config": vars(args), "n_summaries": len(all_summaries),
                   "results": all_summaries}, f, ensure_ascii=False, indent=2)
    with open(out / "summary_all.jsonl", "w", encoding="utf-8") as f:
        for s in all_summaries:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    print(f"ALL_POISON_DONE n={len(all_summaries)} elapsed={time.time()-t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
