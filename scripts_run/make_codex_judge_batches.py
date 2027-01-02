"""Split llm_judge_prompts.jsonl into small batches for Codex-as-judge evaluation."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/llm_judge/llm_judge_prompts.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "evaluation/results/faithfulness/faith-v1/llm_judge/codex_batches"))
    ap.add_argument("--batch-size", type=int, default=5)
    args = ap.parse_args()
    packets = [json.loads(l) for l in open(args.packet, encoding="utf-8") if l.strip()]
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    # clean old batch files
    for old in out.glob("batch_*.jsonl"):
        old.unlink()
    manifest = {"n_total": len(packets), "batch_size": args.batch_size, "batches": []}
    keep = ["sample_id", "dataset", "source_id", "query_image_local", "image_available",
            "user_prompt", "rubric", "json_schema", "system_prompt_a", "system_prompt_b"]
    for bi in range(0, len(packets), args.batch_size):
        chunk = packets[bi:bi + args.batch_size]
        bname = f"batch_{bi // args.batch_size:02d}.jsonl"
        bp = out / bname
        with open(bp, "w", encoding="utf-8") as f:
            for p in chunk:
                f.write(json.dumps({k: p.get(k) for k in keep}, ensure_ascii=False) + "\n")
        manifest["batches"].append({"file": bname, "n": len(chunk),
                                    "sample_ids": [p["sample_id"] for p in chunk]})
    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps({"n_batches": len(manifest["batches"]), "out_dir": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
