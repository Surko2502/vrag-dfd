"""R1 替代数据源：Sowaiba01/Deepfake（明确 real/fake 双图配对的换脸数据集）。

来源：https://huggingface.co/datasets/Sowaiba01/Deepfake （MIT）
结构：metadata.csv 每行一对（fake_file, real_file, method=inswapper_128, source_identity, target_face）。
做法：选 `--per-pairs` 对（默认 2000），target_face 去重；下载 4,000 张 JPEG 到
`data/external/frames/sowaiba/{real,fake}/`，写 `data/external/manifests/sowaiba_manifest.csv`
（每对两行：real + fake；fake 的 original_path 指向配对 real）。
"""
import argparse, concurrent.futures, csv, hashlib, os, json, time, threading
from pathlib import Path
import requests

BASE = "https://huggingface.co/datasets/Sowaiba01/Deepfake/resolve/main/"
FIELDS = ["image_path","original_path","person_pair","video_id","label","video_id_raw","source_id",
          "source_dataset","manipulation_type","guideline","is_real","split","license","source","source_url",
          "sha256","bytes"]

def log(*a): print(*a, flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="data/external/manifests/sowaiba_metadata.csv")
    ap.add_argument("--out", default="data/external")
    ap.add_argument("--per-pairs", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    root = Path(".").resolve(); out = (root / args.out).resolve()
    frames = out / "frames" / "sowaiba"; man_dir = out / "manifests"; man_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(root / args.metadata, encoding="utf-8")))
    log("metadata rows", len(rows))
    sel = []; seen_target = set(); seen_id = set()
    for r in rows:
        tf = r.get("target_face", "")
        pid = r.get("id", "")
        if not tf or tf in seen_target or pid in seen_id: continue
        # 只选文件确实存在的编号（全部存在，但保留过滤）
        if not r.get("real_file") or not r.get("fake_file"): continue
        sel.append(r); seen_target.add(tf); seen_id.add(pid)
        if len(sel) >= args.per_pairs: break
    log("selected pairs", len(sel), "unique target", len(seen_target))
    tasks = []
    tls = threading.local()
    def sess():
        if not hasattr(tls, "s"):
            tls.s = requests.Session(); tls.s.trust_env = False; tls.s.headers.update({"User-Agent": "curl/8.0"})
        return tls.s
    def fetch(url, dest, expect=None):
        dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0:
            return dest, True
        for attempt in range(6):
            try:
                r = sess().get(url, stream=True, timeout=60, allow_redirects=True)
                if r.status_code != 200: raise RuntimeError(f"http {r.status_code}")
                tmp = dest.with_suffix(dest.suffix + ".part")
                n = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(65536):
                        if chunk: f.write(chunk); n += len(chunk)
                if n < 1000: raise RuntimeError("too small")
                os.replace(tmp, dest); return dest, False
            except Exception as e:
                if attempt == 5: raise
                time.sleep(1 + attempt * 2)
    for r in sel:
        pid = str(r["id"]); pair = f"pair_{pid}"
        real_rel = f"data/external/frames/sowaiba/{r['real_file']}"
        fake_rel = f"data/external/frames/sowaiba/{r['fake_file']}"
        tasks.append((BASE + r["real_file"], root / real_rel, "real"))
        tasks.append((BASE + r["fake_file"], root / fake_rel, "fake"))
    # 并行下载
    def do(t): return fetch(t[0], t[1])
    done = 0; fail = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(do, t): t for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            t = futs[fut]
            try:
                fut.result(); done += 1
                if done % 200 == 0: log("downloaded", done, "/", len(tasks))
            except Exception as e:
                fail.append((t, str(e))); log("FAIL", t[1], str(e)[:100])
    log("downloaded done", done, "fail", len(fail))
    if fail: raise SystemExit(1)
    # manifest
    mrows = []
    for r in sel:
        pid = str(r["id"]); pair = f"pair_{pid}"
        real_rel = f"data/external/frames/sowaiba/{r['real_file']}"
        fake_rel = f"data/external/frames/sowaiba/{r['fake_file']}"
        src_id = f"sowaiba:{r['target_face']}"
        for rel, is_real, orig in [(real_rel, True, ""), (fake_rel, False, real_rel)]:
            p = root / rel; b = p.read_bytes()
            mrows.append({
                "image_path": rel, "original_path": orig, "person_pair": pair,
                "video_id": pair, "video_id_raw": r["real_file"],
                "label": "Sowaiba-real" if is_real else "Sowaiba-fake",
                "source_id": src_id, "source_dataset": "sowaiba",
                "manipulation_type": "real" if is_real else r.get("method", "inswapper_128"),
                "guideline": "" if is_real else "FS",
                "is_real": "true" if is_real else "false", "split": "train",
                "license": "MIT", "source": "HuggingFace Sowaiba01/Deepfake",
                "source_url": BASE, "sha256": hashlib.sha256(b).hexdigest()[:16], "bytes": str(len(b)),
            })
    man_path = man_dir / "sowaiba_manifest.csv"
    with open(man_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(mrows)
    log("manifest ->", man_path, "rows", len(mrows))

if __name__ == "__main__":
    main()
