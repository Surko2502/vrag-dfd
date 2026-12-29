# -*- coding: utf-8 -*-
import csv
import json
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

R5 = "/root/autodl-tmp/r5_work"
EV = R5 + "/eval_out"
MAN = R5 + "/data/external/manifests"
TAGS = ["ffpp", "cdf_v1", "cdf_v2", "dfdc", "wdf"]
PREFIX = "s2mixed"


def load_manifest(ds):
    return [(r["image_path"], r["video_id"]) for r in csv.DictReader(open(f"{MAN}/{ds}_test_manifest.csv", encoding="utf-8"))]


def vid_of(r, ds, man):
    p = r["query_image"][0]
    if ds == "ffpp":
        q = p.split("/")
        if "manipulated_sequences" in q:
            i = q.index("manipulated_sequences")
            return f"{q[i+1]}/{q[-2]}"
        i = q.index("original_sequences")
        return f"orig/{q[i+2]}/{q[-2]}"
    for k, vid in man:
        k2 = k.split("data/external/", 1)[-1]
        if p.endswith(k) or p.endswith(k2):
            return vid
    return "/".join(p.split("/")[-3:-1])


def calc(path, ds):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    y = np.array([r["y_label"] for r in rows])
    p = np.array([r["y_pred"] for r in rows], dtype=float)
    v = np.array([1 if r["verdict"] == "FAKE" else 0 for r in rows])
    man = [] if ds == "ffpp" else load_manifest(ds)
    g = defaultdict(list)
    for r in rows:
        g[vid_of(r, ds, man)].append(r)
    vy = [np.mean([x["y_label"] for x in rs]) for rs in g.values()]
    vp = [np.mean([x["y_pred"] for x in rs]) for rs in g.values()]
    try:
        va = roc_auc_score(np.array(vy) > 0.5, vp)
    except Exception:
        va = float("nan")
    return {
        "n": len(rows),
        "acc": round(float((v == y).mean()), 4),
        "fake_recall": round(float(v[y == 1].mean()), 4) if (y == 1).any() else None,
        "real_recall": round(float((v[y == 0] == 0).mean()), 4) if (y == 0).any() else None,
        "frame_auc": round(float(roc_auc_score(y, p)), 4),
        "video_auc": round(float(va), 4),
        "n_videos": len(g),
        "parse_errors": int(sum(1 for r in rows if r["verdict"] == "PARSE_ERROR")),
        "verdict": dict(Counter(r["verdict"] for r in rows)),
    }


def main():
    res = {}
    lines = []
    for tag in TAGS:
        path = f"{EV}/{PREFIX}_{tag}_rescored.jsonl"
        try:
            m = calc(path, tag)
        except FileNotFoundError:
            lines.append(f"{tag}: MISSING")
            continue
        res[tag] = m
        lines.append(
            f"{tag}: n={m['n']} acc={m['acc']} fake={m['fake_recall']} real={m['real_recall']} "
            f"frameAUC={m['frame_auc']} videoAUC={m['video_auc']} parse_err={m['parse_errors']}"
        )
    if res:
        macro = {
            "acc": round(float(np.mean([m["acc"] for m in res.values()])), 4),
            "frame_auc": round(float(np.mean([m["frame_auc"] for m in res.values()])), 4),
            "video_auc": round(float(np.mean([m["video_auc"] for m in res.values()])), 4),
        }
        # also macro excluding ffpp
        ext = [m for k, m in res.items() if k != "ffpp"]
        if ext:
            macro["ext_acc"] = round(float(np.mean([m["acc"] for m in ext])), 4)
            macro["ext_frame_auc"] = round(float(np.mean([m["frame_auc"] for m in ext])), 4)
            macro["ext_video_auc"] = round(float(np.mean([m["video_auc"] for m in ext])), 4)
        res["macro"] = macro
        lines.append(f"macro: {json.dumps(macro, ensure_ascii=False)}")
    txt = "\n".join(lines)
    open(f"{R5}/logs/stage2_mixed_eval_summary.txt", "w", encoding="utf-8").write(txt + "\n")
    json.dump(res, open(f"{EV}/stage2_mixed_metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(txt, flush=True)


if __name__ == "__main__":
    main()
