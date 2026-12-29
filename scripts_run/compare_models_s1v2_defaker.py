# -*- coding: utf-8 -*-
"""Compare DefakerOne2 (release) vs Stage1 v2 (Qwen2.5-VL-3B merged, short-QA)
on five 480-frame test sets: FF++ test480, CDF-v1, CDF-v2, DFDC, WDF.

Inputs (local copies):
  evaluation/results/eval/compare_stage1v2_defaker/{stage1v2,defaker}_{ds}.jsonl
  data/external/manifests/{ds}_test_manifest.csv  (video_id, source_id)
FF++ has no manifest; video/source ids are derived from the frame path.

Outputs:
  evaluation/results/metrics/model_compare_s1v2_defaker.json
  evaluation/results/reports/MODEL_COMPARE_S1V2_DEFAKER.md
"""
import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_DIR = os.path.join(ROOT, "evaluation", "results", "eval", "compare_stage1v2_defaker")
MAN_DIR = os.path.join(ROOT, "data", "external", "manifests")
OUT_JSON = os.path.join(ROOT, "evaluation", "results", "metrics", "model_compare_s1v2_defaker.json")
OUT_MD = os.path.join(ROOT, "evaluation", "results", "reports", "MODEL_COMPARE_S1V2_DEFAKER.md")

DATASETS = ["ffpp", "cdf_v1", "cdf_v2", "dfdc", "wdf"]
MODELS = ["defaker", "stage1v2"]
MODEL_LABEL = {"defaker": "DefakerOne2", "stage1v2": "Stage1 v2"}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def normalize(rec, model):
    """Return dict(label, p_fake, verdict, video_id, source_id, image)."""
    if model == "stage1v2":
        y_label = int(rec.get("y_label", 0))
        y_pred = float(rec.get("y_pred", 0.5))
        verdict = str(rec.get("verdict", "")).upper()
        img = rec["query_image"][0] if isinstance(rec["query_image"], list) else rec["query_image"]
        return {"label": y_label, "p_fake": y_pred, "verdict": verdict, "image": img}
    # defaker
    lab = 1 if str(rec.get("label", "")).upper() == "FAKE" else 0
    verdict = str(rec.get("verdict", "")).upper()
    img = rec["query_image"][0] if isinstance(rec["query_image"], list) else rec["query_image"]
    return {"label": lab, "p_fake": float(rec.get("p_fake", 0.5)), "verdict": verdict, "image": img}


def ffpp_ids(img):
    """Return (video_id, alt_video_id, source_id, category).
    video_id     : per manipulated video = method/comp/pair (80 fake) + real video (20) -> 100
    alt_video_id : FF++ video_id convention = pair id X_Y across methods (20 fake) + real (20) -> 40
                   (matches earlier Defaker README / test_eval_stage1.jsonl 40 video ids)
    """
    parts = img.split("/")
    if "manipulated_sequences" in parts:
        i = parts.index("manipulated_sequences")
        method, comp = parts[i + 1], parts[i + 2]
        vid = parts[-2]
        source = vid.split("_")[0]
        return f"{method}/{comp}/{vid}", vid, source, method
    if "original_sequences" in parts:
        i = parts.index("original_sequences")
        comp = parts[i + 2]
        vid = parts[-2]
        return f"original/{comp}/{vid}", vid, vid, "Real"
    # fallback to last-5-components convention
    vid = parts[-2]
    return "/".join(parts[-5:-1]), vid, vid.split("_")[0], "Other"


def attach_ids(ds, rows_by_model):
    """Attach video_id/alt_video_id/source_id/category to each model's rows aligned by image path."""
    if ds == "ffpp":
        for m in MODELS:
            for r in rows_by_model[m]:
                v, av, s, c = ffpp_ids(r["image"])
                r["video_id"], r["alt_video_id"], r["source_id"], r["category"] = v, av, s, c
        return
    man = {}
    with open(os.path.join(MAN_DIR, f"{ds}_test_manifest.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            man[row["image_path"]] = (row["video_id"], row["source_id"], row["label"])
    for m in MODELS:
        for r in rows_by_model[m]:
            hit = None
            for k, v in man.items():
                if r["image"].endswith(k):
                    hit = v
                    break
            if hit is None:
                # try filename match on basename + parent dir
                tail = "/".join(r["image"].split("/")[-3:])
                for k, v in man.items():
                    if k.endswith(tail):
                        hit = v
                        break
            if hit is None:
                raise KeyError(f"no manifest match for {ds} {m} {r['image']}")
            r["video_id"], r["source_id"] = hit[0], hit[1]
            r["alt_video_id"] = hit[0]
            r["category"] = "Fake" if "fake" in str(hit[2]).lower() else "Real"


def basic_metrics(rows):
    y = np.array([r["label"] for r in rows], dtype=int)
    p = np.array([r["p_fake"] for r in rows], dtype=float)
    v = np.array([1 if r["verdict"] == "FAKE" else 0 for r in rows], dtype=int)
    n = len(rows)
    acc = float((v == y).mean())
    fake = y == 1
    real = y == 0
    fake_rec = float((v[fake] == 1).mean()) if fake.any() else float("nan")
    real_rec = float((v[real] == 0).mean()) if real.any() else float("nan")
    bal = 0.5 * (fake_rec + real_rec)
    frame_auc = float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else float("nan")
    # video-level
    g = defaultdict(list)
    for r in rows:
        g[r["video_id"]].append(r)
    vy, vp, vv, vsrc = [], [], [], []
    for vid, rs in g.items():
        vy.append(np.mean([r["label"] for r in rs]))
        vp.append(np.mean([r["p_fake"] for r in rs]))
        votes = [1 if r["verdict"] == "FAKE" else 0 for r in rs]
        vv.append(1 if np.mean(votes) > 0.5 else (0 if np.mean(votes) < 0.5 else -1))
        vsrc.append(rs[0]["source_id"])
    vy, vp, vv = np.array(vy), np.array(vp), np.array(vv)
    video_auc = float(roc_auc_score((vy > 0.5).astype(int), vp))
    valid = vv >= 0
    video_acc = float((vv[valid] == (vy[valid] > 0.5).astype(int)).mean()) if valid.any() else float("nan")
    # alternate grouping (ffpp: 40 FF++ video ids = pair id across methods; others same as video_id)
    ga = defaultdict(list)
    for r in rows:
        ga[r.get("alt_video_id", r["video_id"])].append(r)
    ay, ap = [], []
    for vid, rs in ga.items():
        ay.append(np.mean([r["label"] for r in rs]))
        ap.append(np.mean([r["p_fake"] for r in rs]))
    alt_video_auc = float(roc_auc_score((np.array(ay) > 0.5).astype(int), ap))
    per_cat = {}
    for cat in sorted(set(r.get("category", "") for r in rows)):
        rs = [r for r in rows if r.get("category", "") == cat]
        if not rs:
            continue
        cy = np.array([r["label"] for r in rs], dtype=int)
        cv = np.array([1 if r["verdict"] == "FAKE" else 0 for r in rs], dtype=int)
        per_cat[cat] = {"n": len(rs), "acc": float((cv == cy).mean())}
    return {
        "n": n,
        "n_fake": int(fake.sum()),
        "n_real": int(real.sum()),
        "n_videos": len(g),
        "n_sources": len(set(r["source_id"] for r in rows)),
        "acc": acc,
        "fake_recall": fake_rec,
        "real_recall": real_rec,
        "balanced_acc": bal,
        "frame_auc": frame_auc,
        "video_auc": video_auc,
        "video_auc_alt_grouping": alt_video_auc,
        "n_videos_alt": len(ga),
        "video_acc": video_acc,
        "fn_fake_to_real": int(((y == 1) & (v == 0)).sum()),
        "fp_real_to_fake": int(((y == 0) & (v == 1)).sum()),
        "per_category_acc": per_cat,
        "verdict_dist": dict(Counter(r["verdict"] for r in rows)),
        "pred_dist": {"FAKE": int((v == 1).sum()), "REAL": int((v == 0).sum())},
        "p_fake_mean_real": float(p[real].mean()) if real.any() else float("nan"),
        "p_fake_mean_fake": float(p[fake].mean()) if fake.any() else float("nan"),
    }


def cluster_bootstrap(rows, n_boot=2000, seed=42):
    """Source-level cluster bootstrap for Acc, FAKE/REAL recall, frame AUC.
    Returns dict metric -> (lo, hi) 95% percentile CI."""
    rng = np.random.default_rng(seed)
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source_id"]].append(r)
    src_keys = list(by_src.keys())
    out = defaultdict(list)
    for _ in range(n_boot):
        pick = rng.choice(len(src_keys), size=len(src_keys), replace=True)
        sample = []
        for i in pick:
            sample.extend(by_src[src_keys[i]])
        y = np.array([r["label"] for r in sample], dtype=int)
        p = np.array([r["p_fake"] for r in sample], dtype=float)
        v = np.array([1 if r["verdict"] == "FAKE" else 0 for r in sample], dtype=int)
        if len(set(y.tolist())) < 2:
            continue
        out["acc"].append((v == y).mean())
        out["fake_recall"].append(v[y == 1].mean())
        out["real_recall"].append((v[y == 0] == 0).mean())
        out["frame_auc"].append(roc_auc_score(y, p))
    return {k: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] for k, a in out.items()}


def paired_source_bootstrap(ra, rb, metric, n_boot=2000, seed=42):
    """Paired source-cluster bootstrap of (modelA - modelB) for acc/frame_auc."""
    rng = np.random.default_rng(seed)
    ga, gb = defaultdict(list), defaultdict(list)
    for r in ra:
        ga[r["source_id"]].append(r)
    for r in rb:
        gb[r["source_id"]].append(r)
    keys = sorted(set(ga) & set(gb))
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        sa, sb = [], []
        for i in pick:
            sa.extend(ga[keys[i]])
            sb.extend(gb[keys[i]])
        def val(s):
            y = np.array([r["label"] for r in s], dtype=int)
            if metric == "acc":
                v = np.array([1 if r["verdict"] == "FAKE" else 0 for r in s], dtype=int)
                return (v == y).mean()
            p = np.array([r["p_fake"] for r in s], dtype=float)
            if len(set(y.tolist())) < 2:
                return np.nan
            return roc_auc_score(y, p)
        da, db = val(sa), val(sb)
        if not (np.isnan(da) or np.isnan(db)):
            diffs.append(da - db)
    diffs = np.array(diffs)
    return {
        "diff": float(np.mean(diffs)),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_two_sided": float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean())),
    }


def video_bootstrap(rows, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    g = defaultdict(list)
    for r in rows:
        g[r["video_id"]].append(r)
    vids = list(g.keys())
    out = []
    for _ in range(n_boot):
        pick = rng.choice(len(vids), size=len(vids), replace=True)
        vy, vp = [], []
        for i in pick:
            rs = g[vids[i]]
            vy.append(np.mean([r["label"] for r in rs]))
            vp.append(np.mean([r["p_fake"] for r in rs]))
        out.append(roc_auc_score((np.array(vy) > 0.5).astype(int), vp))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    all_metrics = {}
    all_rows = {}
    for ds in DATASETS:
        rows_by_model = {}
        for m in MODELS:
            raw = load_jsonl(os.path.join(PRED_DIR, f"{m}_{ds}.jsonl"))
            rows = [normalize(r, m) for r in raw]
            rows_by_model[m] = rows
        attach_ids(ds, rows_by_model)
        # sanity: same row set / labels across models
        la = [r["label"] for r in rows_by_model["defaker"]]
        lb = [r["label"] for r in rows_by_model["stage1v2"]]
        assert len(la) == len(lb) == 480, (ds, len(la), len(lb))
        assert Counter(la) == Counter(lb)
        all_rows[ds] = rows_by_model
        ds_res = {}
        for m in MODELS:
            res = basic_metrics(rows_by_model[m])
            res["ci95_source_bootstrap"] = cluster_bootstrap(rows_by_model[m])
            res["video_auc_ci95_video_bootstrap"] = video_bootstrap(rows_by_model[m])
            ds_res[m] = res
        pa = paired_source_bootstrap(rows_by_model["defaker"], rows_by_model["stage1v2"], "acc")
        pf = paired_source_bootstrap(rows_by_model["defaker"], rows_by_model["stage1v2"], "frame_auc")
        ds_res["paired_defaker_minus_stage1v2"] = {"acc": pa, "frame_auc": pf}
        all_metrics[ds] = ds_res
        print(f"== {ds}")
        for m in MODELS:
            r = ds_res[m]
            print(f"  {m:9s} acc={r['acc']:.4f} fake={r['fake_recall']:.4f} real={r['real_recall']:.4f} "
                  f"frameAUC={r['frame_auc']:.4f} vidAUC={r['video_auc']:.4f} vidAcc={r['video_acc']:.4f} "
                  f"videos={r['n_videos']} sources={r['n_sources']}")
        print("  paired acc diff", pa, "frame_auc diff", pf)

    # macro across 5 datasets
    macro = {}
    for m in MODELS:
        macro[m] = {
            k: float(np.mean([all_metrics[ds][m][k] for ds in DATASETS]))
            for k in ["acc", "fake_recall", "real_recall", "balanced_acc", "frame_auc", "video_auc", "video_acc", "video_auc_alt_grouping"]
        }
    all_metrics["macro_5datasets"] = macro
    print("== macro")
    for m in MODELS:
        print(m, macro[m])

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)

    # markdown report
    lines = []
    lines.append("# DefakerOne2 vs Stage1 v2 五测试集对比\n")
    lines.append("- DefakerOne2：官方 release（Qwen3.5-2B + DINOMAC），官方 prompt `Is this image real or fake? Answer only Real or Fake`，单 token 概率。")
    lines.append("- Stage1 v2：自训练 Qwen2.5-VL-3B merged（`/root/merged_stage1_restored`），short-QA prompt（`prompts_stage1.txt`），verdict token 的 P(Fake)。")
    lines.append("- 每个测试集 480 帧（240 real / 240 fake），按来源视频级切分；FFIW 未能获取（官方 Google Form 门槛），未纳入。")
    lines.append("- 指标：Acc（按 verdict）；FAKE recall；REAL recall；Frame AUC（连续 P(Fake)）；Video AUC（同视频帧 P(Fake) 平均后计算）；Video Acc（视频内 verdict 多数投票）。")
    lines.append("- 视频分组：FF++ 主口径按 `(方法, 视频对 id)` 视为一个视频（80 fake + 20 real = 100 个视频）；另给 FF++ 传统 `video_id` 口径（同一对 id 跨 4 种伪造合并，20 fake + 20 real = 40 个视频，对应早期 `test_eval_stage1.jsonl` / Defaker README 的 40 video ids）。外部集按 manifest `video_id` 分组。\n")
    lines.append("## 主表（五测试集）\n")
    lines.append("| 模型 | 测试集 | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC | Video Acc | Video AUC (FF++ 40-id 口径) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    order = DATASETS + ["macro_5datasets"]
    for ds in order:
        name = "Macro(5)" if ds == "macro_5datasets" else ds
        for m in MODELS:
            r = all_metrics[ds][m]
            alt = f"{r['video_auc_alt_grouping']:.4f}" if ds in ("ffpp", "macro_5datasets") else "-"
            lines.append(f"| {MODEL_LABEL[m]} | {name} | {r['acc']:.4f} | {r['fake_recall']:.4f} | {r['real_recall']:.4f} | "
                         f"{r['frame_auc']:.4f} | {r['video_auc']:.4f} | {r['video_acc']:.4f} | {alt} |")
    lines.append("\n## FF++ 分伪造方法 Acc（480 帧 = 4 方法 × 60 fake + 240 real）\n")
    lines.append("| 模型 | Deepfakes | Face2Face | FaceSwap | NeuralTextures | Real |")
    lines.append("|---|---|---|---|---|---|")
    cats = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "Real"]
    for m in MODELS:
        pc = all_metrics["ffpp"][m]["per_category_acc"]
        lines.append(f"| {MODEL_LABEL[m]} | " + " | ".join(f"{pc[c]['acc']:.4f}" for c in cats) + " |")
    lines.append("\n## 错误方向（FN = FAKE→REAL，FP = REAL→FAKE）\n")
    lines.append("| 测试集 | 模型 | FN | FP |")
    lines.append("|---|---|---|---|")
    for ds in DATASETS:
        for m in MODELS:
            r = all_metrics[ds][m]
            lines.append(f"| {ds} | {MODEL_LABEL[m]} | {r['fn_fake_to_real']} | {r['fp_real_to_fake']} |")
    lines.append("\n## 配对 source-cluster bootstrap（DefakerOne2 − Stage1 v2）\n")
    lines.append("| 测试集 | ΔAcc (95% CI) | p | ΔFrame AUC (95% CI) | p |")
    lines.append("|---|---|---|---|---|")
    for ds in DATASETS:
        pa = all_metrics[ds]["paired_defaker_minus_stage1v2"]["acc"]
        pf = all_metrics[ds]["paired_defaker_minus_stage1v2"]["frame_auc"]
        lines.append(f"| {ds} | {pa['diff']:+.4f} [{pa['ci95'][0]:+.4f}, {pa['ci95'][1]:+.4f}] | {pa['p_two_sided']:.3f} | "
                     f"{pf['diff']:+.4f} [{pf['ci95'][0]:+.4f}, {pf['ci95'][1]:+.4f}] | {pf['p_two_sided']:.3f} |")
    lines.append("\n## 单模型 95% CI（source-cluster bootstrap，Acc / Frame AUC；Video AUC 为视频级 bootstrap）\n")
    lines.append("| 模型 | 测试集 | Acc 95% CI | Frame AUC 95% CI | Video AUC 95% CI | n_videos | n_sources |")
    lines.append("|---|---|---|---|---|---|---|")
    for ds in DATASETS:
        for m in MODELS:
            r = all_metrics[ds][m]
            c = r["ci95_source_bootstrap"]
            v = r["video_auc_ci95_video_bootstrap"]
            lines.append(f"| {MODEL_LABEL[m]} | {ds} | [{c['acc'][0]:.4f}, {c['acc'][1]:.4f}] | "
                         f"[{c['frame_auc'][0]:.4f}, {c['frame_auc'][1]:.4f}] | [{v[0]:.4f}, {v[1]:.4f}] | "
                         f"{r['n_videos']} | {r['n_sources']} |")
    lines.append("\n## 注意事项\n")
    lines.append("- 两个模型的推理设置并非逐项对齐：prompt 不同（Defaker 官方固定 prompt `Is this image real or fake? Answer only Real or Fake` vs Stage1 v2 训练时 short-QA prompt）；图像预处理分辨率可能不同（Defaker 侧 min/max pixels 262144–2408448，vLLM 侧用 processor 默认）；DefakerOne2 为 Qwen3.5-2B + DINOMAC，Stage1 v2 为 Qwen2.5-VL-3B；Defaker 的 p_fake 由首个 token top-20 内 Real/Fake 归一化，Stage1 v2 为 Verdict 后 Real/Fake token 的归一化 logprob 概率。因此对比代表“各自标准推理配置”下的表现，而非严格同协议消融。")
    lines.append("- Stage1 v2 本次 FF++ 结果为连续 P(Fake) 计分：Acc 0.9292（446/480），与早期 `evaluation/results/eval/stage1/v2_shortqa.jsonl` 的 Acc 0.9333（448/480）相差 2 帧；早期文件 y_pred 只用 0/1 verdict，导致 AUC 偏低（旧 Frame AUC 0.933 / Video AUC 0.980），本次连续概率重算为 Frame AUC 0.9769 / Video AUC(40-id) 1.0000。主表统一采用本次同一推理脚本的结果。")
    lines.append("- DefakerOne2 在 CDF-v1/CDF-v2/WDF 上接近满分、DFDC 明显下降（Acc 0.723）；Stage1 v2 仅在同分布 FF++ 上接近 DefakerOne2（Acc 0.929 vs 0.942，AUC 0.977 vs 0.962，差异不显著），在四个外部集上大幅下降（Acc 0.56–0.64，主要问题是把大量 real 判成 fake，CDF-v1 155/240、WDF 131/240）。这与 Stage1 v2 仅在 FF++ c23 + Sowaiba 上训练、外部域泛化不足一致，也提示 DefakerOne2 的预训练语料可能覆盖了 Celeb-DF/WildDeepfake 类数据（未独立核实，不作定论）。")
    lines.append("- 外部测试集（CDF-v1/CDF-v2/DFDC/WDF）来自公开镜像/抽样的 480 帧（256×256 或 224×224 人脸裁块），与论文原始全量协议不同；CDF-v2 为 418 个视频、多数视频仅 1 帧，其 Video AUC 与 Frame AUC 接近是分组粒度所致；FF++ 为项目内 test480。")
    lines.append("- 统计显著性基于 source 级 cluster bootstrap（2000 次，seed=42），配对差为同一次重采样下两模型之差；source 为 manifest `source_id`（CDF 每个原始视频，DFDC 每个视频，FF++ 源视频 20 个），因此 FF++ 的 CI 较宽属正常。")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("saved", OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
