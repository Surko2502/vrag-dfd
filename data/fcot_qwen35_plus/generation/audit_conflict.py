# -*- coding: utf-8 -*-
"""F-CoT 冲突样本全量审计（数据侧，2026-12-29 补）。

背景：原来的 `postprocess_fcot.py` 只在**外部 2,000 条**上统计了 `ext_conflict=541`
（`generation_manifest.jsonl` 的 `retrieval_conflict` 字段对 FF++ 全是 null）。
本脚本对 **全部 8,679 条有效 F-CoT（FF++ 6,679 个唯一 id + 外部 2,000）**做同一件事：
从 user 文本里每条 [Reference k] 的注记类型重新数 top-5 参考的 Real/Fake 多数票，
多数票 ≠ 真标签 即记为 `conflict`。

方法可靠性：在外部 2,000 条上，本方法推出的 conflict 与 manifest 的 `retrieval_conflict`
**2000/2000 一致**（见 --out-summary 的 `ext_agreement_with_manifest`）。

用法（JSONL 体积大，不入 Git；从 HF 数据集 Surko2609/VRAG-DFD-Stage2-FCoT-Qwen3-VL-Plus-20261228 取）：
    python data/fcot_qwen35_plus/generation/audit_conflict.py \\
        --ffpp-balanced data/fcot_qwen35_plus/fcot_qwen35_plus_ffpp_balanced.jsonl \\
        --ext2000       data/fcot_qwen35_plus/fcot_qwen35_plus_ext2000.jsonl \\
        --manifest      data/fcot_qwen35_plus/generation_manifest.jsonl \\
        --out-registry  data/fcot_qwen35_plus/conflict_registry.jsonl \\
        --out-summary   data/fcot_qwen35_plus/conflict_audit.json
"""
import argparse
import collections
import io
import json
import re

RE_REF = re.compile(r"\[Reference \d+\]")
FAKE_MARK = ("Manipulated Regions", "Forgery Artifacts")
REAL_MARK = ("Indicators of Authenticity",)
RX_VERDICT = re.compile(r"<verdict>\s*(Real|Fake)\s*</verdict>", re.I)


def kinds_of(user_text):
    """按 [Reference k] 切块，逐块判 fake 型 / real 型注记。返回 'F'/'R'/'?' 串。"""
    parts = RE_REF.split(user_text)
    out = []
    for block in parts[1:]:
        f = any(m in block for m in FAKE_MARK)
        r = any(m in block for m in REAL_MARK)
        out.append("F" if (f and not r) else ("R" if (r and not f) else "?"))
    return "".join(out)


def judge(pattern, gold):
    """pattern 形如 'FFFRR'。>半数(>=3) 判多数票；否则 UNKNOWN。"""
    nf, nr = pattern.count("F"), pattern.count("R")
    maj = "FAKE" if nf >= 3 else ("REAL" if nr >= 3 else "UNKNOWN")
    return maj, (None if maj == "UNKNOWN" else (maj != gold))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ffpp-balanced", required=True)
    ap.add_argument("--ext2000", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-registry", required=True)
    ap.add_argument("--out-summary", required=True)
    a = ap.parse_args()

    man = [json.loads(l) for l in io.open(a.manifest, encoding="utf-8") if l.strip()]
    ok = {r["id"]: r for r in man if r.get("status") == "ok"}

    recs = {}
    # ---- FF++ balanced：按 id 去重（balanced 对 REAL 做过过采样，同一 id 会出现多次）----
    ff_rows = [json.loads(l) for l in io.open(a.ffpp_balanced, encoding="utf-8") if l.strip()]
    ff_count = collections.Counter(r["id"] for r in ff_rows)
    for r in ff_rows:
        i = r["id"]
        if i in recs or i not in ok:
            continue
        pat = kinds_of(r["messages"][1]["content"])
        maj, conf = judge(pat, ok[i]["label"])
        m = RX_VERDICT.findall(r["messages"][-1]["content"])
        recs[i] = {"id": i, "dataset": ok[i]["dataset"], "gold": ok[i]["label"],
                   "refs_top5": pat, "n_fake_ref": pat.count("F"), "n_real_ref": pat.count("R"),
                   "n_unknown_ref": pat.count("?"), "majority": maj, "conflict": conf,
                   "manifest_conflict": None, "n_rows_in_dataset_file": ff_count[i],
                   "verdict_ok": (m[-1].upper() == ok[i]["label"]) if m else None}

    # ---- 外部 2,000 ----
    ext_rows = [json.loads(l) for l in io.open(a.ext2000, encoding="utf-8") if l.strip()]
    agree = 0
    for r in ext_rows:
        i = r["id"]
        pat = kinds_of(r["messages"][1]["content"])
        maj, conf = judge(pat, ok[i]["label"])
        m = RX_VERDICT.findall(r["messages"][-1]["content"])
        mf = bool(ok[i].get("retrieval_conflict"))
        if conf == mf:
            agree += 1
        recs[i] = {"id": i, "dataset": ok[i]["dataset"], "gold": ok[i]["label"],
                   "refs_top5": pat, "n_fake_ref": pat.count("F"), "n_real_ref": pat.count("R"),
                   "n_unknown_ref": pat.count("?"), "majority": maj, "conflict": conf,
                   "manifest_conflict": mf, "n_rows_in_dataset_file": 1,
                   "verdict_ok": (m[-1].upper() == ok[i]["label"]) if m else None}

    # 按 id 排序写出 registry
    with io.open(a.out_registry, "w", encoding="utf-8", newline="\n") as f:
        for i in sorted(recs):
            f.write(json.dumps(recs[i], ensure_ascii=False) + "\n")

    def agg(items, name):
        known = [x for x in items if x["conflict"] is not None]
        conf = [x for x in items if x["conflict"] is True]
        return {"file": name, "rows": len(items), "known": len(known), "conflict": len(conf),
                "conflict_rate": round(len(conf) / max(1, len(known)), 4),
                "by_dataset": dict(collections.Counter(x["dataset"] for x in conf)),
                "by_gold": dict(collections.Counter(x["gold"] for x in conf)),
                "patterns_of_conflict": dict(collections.Counter(x["refs_top5"] for x in conf).most_common(12))}

    ff = [x for x in recs.values() if x["dataset"] == "ffpp"]
    ex = [x for x in recs.values() if x["dataset"] != "ffpp"]
    summary = {
        "method": "top-5 参考注记文本多数票（Manipulated Regions/Forgery Artifacts→Fake 型；Indicators of Authenticity→Real 型）；>=3 为多数票",
        "manifest_total": len(man), "manifest_ok": len(ok), "registry_ids": len(recs),
        "ext_agreement_with_manifest": "%d/%d" % (agree, len(ext_rows)),
        "ffpp_unique_ids": agg(ff, "FF++ unique ids（来自 balanced 去重）"),
        "ext2000": agg(ex, "外部四集 ext2000"),
        "all": agg(list(recs.values()), "全部唯一 id"),
        "mixed_stage2_fcot_rows_conflict": {
            "ffpp_balanced_rows_conflict": sum(ff_count[i] for i, x in recs.items() if x["dataset"] == "ffpp" and x["conflict"] is True),
            "ext_rows_conflict": len(ex) and sum(1 for x in ex if x["conflict"] is True),
            "note": "Stage2 mixed 的 F-CoT 部分 = FF++ balanced 10,816 行 + ext2000 2,000 行；balanced 中 REAL 被过采样，故按行计数多于唯一 id 数"},
        "unknown_majority_ids": [x["id"] for x in recs.values() if x["conflict"] is None],
    }
    io.open(a.out_summary, "w", encoding="utf-8", newline="\n").write(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
