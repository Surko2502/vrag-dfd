"""R1 工具：从 DF40 的 HuggingFace 镜像按需拉取子集帧（HTTP Range，不下载整包）。

数据源：HuggingFace `ManhQuangAI/DF40_train` 的按方法 zip（DF40 第三方镜像，DF40 原许可 CC BY-NC 4.0）。
每个 zip 内路径：`<method>/frames/<video_id>/<frame>.png`。

行为：
- 排除与 `data/test.json` 的 20 个 FF++ 测试源重叠的源；
- 每个方法按视频均匀选 `--per-method` 个不同视频，每视频取 1 帧（优先选本地 FF++ real 帧也存在的帧号）；
- 写出 `data/external/frames/df40/<method>/<video_id>/<frame>.png`；
- 写 `data/external/manifests/df40_manifest.csv`（含 license/来源/原始帧/sha256/字节数）。

用法：
  python deepfake_RAG/fkd/fetch_df40_subset.py --methods simswap --per-method 10 --out data/external
  python deepfake_RAG/fkd/fetch_df40_subset.py --per-method 250 --out data/external
"""
import argparse, concurrent.futures, csv, hashlib, io, json, os, re, struct, sys, zlib, zipfile
from pathlib import Path
import requests

BASE = "https://huggingface.co/datasets/ManhQuangAI/DF40_train/resolve/main/{method}.zip"
DEFAULT_METHODS = ["simswap", "inswap", "blendface", "e4s", "fomm", "facevid2vid", "lia", "sadtalker"]
GUIDELINE = {  # 对齐 utils/prompt.py 的四种指南；FS=FaceSwap, F2F=Face2Face(表情重演)
    "simswap": "FS", "inswap": "FS", "blendface": "FS", "e4s": "FS", "fsgan": "FS",
    "facedancer": "FS", "mobileswap": "FS", "uniface": "FS", "deepfacelab": "FS",
    "fomm": "F2F", "facevid2vid": "F2F", "lia": "F2F", "sadtalker": "F2F", "wav2lip": "F2F",
    "pirender": "F2F", "tpsm": "F2F", "mcnet": "F2F", "hyperreenact": "F2F", "danet": "F2F",
    "mraa": "F2F", "one_shot_free": "F2F",
}
FF_REAL_DIR = "data/images/deepfakes_detection_datasets/FaceForensics++/original_sequences/youtube/c23/frames_all"


class RangeReader:
    def __init__(self, url):
        self.session = requests.Session(); self.session.trust_env = False
        r = self.session.get(url, stream=True, allow_redirects=True, timeout=60)
        r.raise_for_status(); self.url = r.url
        self.size = int(r.headers.get("Content-Length") or 0); r.close()
        if not self.size:
            rr = self.session.get(self.url, headers={"Range": "bytes=0-0"}, timeout=60)
            self.size = int(rr.headers["Content-Range"].split("/")[-1])

    def get(self, start, end):
        import time
        for attempt in range(5):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
                if r.status_code in (200, 206):
                    return r.content
                if r.status_code == 416:
                    return b""
                time.sleep(1 + attempt * 2)
            except requests.RequestException:
                time.sleep(1 + attempt * 2)
        raise RuntimeError(f"range fetch failed {start}-{end}")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self._pos
        if n <= 0 or self._pos >= self.size:
            return b""
        end = min(self.size, self._pos + n) - 1
        d = self.get(self._pos, end); self._pos += len(d); return d


class SeekableRange(RangeReader):
    def __init__(self, url):
        super().__init__(url); self._pos = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self._pos
    def seek(self, off, whence=0):
        if whence == 0: self._pos = off
        elif whence == 1: self._pos += off
        else: self._pos = self.size + off
        self._pos = max(0, min(self._pos, self.size)); return self._pos
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def extract_one(url, info, out_path):
    """按 ZipInfo 的 header_offset 直接做 Range 读取并解压。"""
    hdr = url.get(info.header_offset, info.header_offset + 29)
    if len(hdr) < 30 or hdr[:4] != b"PK\x03\x04":
        raise RuntimeError(f"bad local header for {info.filename}")
    nlen, elen = struct.unpack_from("<HH", hdr, 26)
    data_start = info.header_offset + 30 + nlen + elen
    data_end = data_start + info.compress_size - 1
    raw = url.get(data_start, data_end) if info.compress_size else b""
    if info.compress_type == 0:
        data = raw
    elif info.compress_type == 8:
        data = zlib.decompress(raw, -15)
    else:
        raise RuntimeError(f"unsupported zip compression {info.compress_type}")
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise RuntimeError(f"crc mismatch {info.filename}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    return data


def log(msg):
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--per-method", type=int, default=250)
    ap.add_argument("--out", default="data/external")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-json", default="data/test.json")
    ap.add_argument("--manifest-name", default="df40_manifest.csv")
    args = ap.parse_args()

    root = Path(".").resolve()
    out = (root / args.out).resolve()
    frames_root = out / "frames" / "df40"
    man_dir = out / "manifests"; man_dir.mkdir(parents=True, exist_ok=True)

    test_src = set()
    if (root / args.test_json).is_file():
        data = json.load(open(root / args.test_json, encoding="utf-8"))["test"]
        for cat, cv in data.items():
            for vid in cv.get("test", {}):
                test_src.add(str(vid).split("_")[0])
    log(f"test sources to exclude: {sorted(test_src)}")

    rows = []; tasks = []
    for method in args.methods:
        url = BASE.format(method=method)
        zr = SeekableRange(url)
        zf = zipfile.ZipFile(zr)
        infos = [i for i in zf.infolist() if not i.is_dir() and i.filename.lower().endswith((".png", ".jpg", ".jpeg"))]
        by_vid = {}
        for info in infos:
            parts = info.filename.split("/")
            if len(parts) < 4:
                continue
            vid = parts[2]; fname = parts[-1]
            by_vid.setdefault(vid, []).append((fname, info))
        eligible = sorted(v for v in by_vid if (v.split("_")[0] if "_" in v else v) not in test_src)
        n = min(args.per_method, len(eligible))
        # 均匀选视频
        idx = [int(i * len(eligible) / n) for i in range(n)] if n else []
        chosen = [eligible[i] for i in idx]
        log(f"[{method}] entries={len(infos)} videos={len(by_vid)} eligible={len(eligible)} selected={n}")
        for vid in chosen:
            frames = sorted(by_vid[vid], key=lambda x: x[0])
            fmap = {f: info for f, info in frames}
            source = vid.split("_")[0] if "_" in vid else vid
            real_dir = root / FF_REAL_DIR / source
            real_frames = sorted(p.name for p in real_dir.glob("*.png")) if real_dir.is_dir() else []
            pick = None
            for rf in real_frames:
                if rf in fmap:
                    pick = rf; break
            if pick is None:
                pick = frames[len(frames) // 2][0]
            info = fmap[pick]
            rel = f"df40/{method}/{vid}/{pick}"
            out_path = frames_root / method / vid / pick
            orig_rel = f"{FF_REAL_DIR}/{source}/{pick}"
            orig_path = orig_rel if (root / orig_rel).is_file() else ""
            is_std = bool(re.fullmatch(r"\d+_\d+", vid))
            source_id = source if is_std else f"df40:{method}:{vid}"
            rows.append({
                "image_path": f"data/external/frames/{rel}",
                "original_path": orig_path,
                "label": f"DF40-{method}",
                "video_id": vid,
                "source_id": source_id,
                "source_dataset": "df40",
                "manipulation_type": method,
                "guideline": GUIDELINE.get(method, ""),
                "is_real": "false",
                "split": "train",
                "license": "CC-BY-NC-4.0",
                "source": "HuggingFace ManhQuangAI/DF40_train (DF40 mirror)",
                "source_url": url,
                "frame": pick,
                "sha256": "",
                "bytes": "",
            })
            tasks.append((method, url, info, out_path))
        zf.close()

    log(f"total tasks={len(tasks)}")
    readers = {m: RangeReader(BASE.format(method=m)) for m in args.methods}
    # 注意 RangeReader.get 是线程共享的只读 requests.Session；requests.Session 线程安全性一般，用每线程 Session 更稳
    import threading
    tls = threading.local()
    def get_session():
        if not hasattr(tls, "s"):
            tls.s = requests.Session(); tls.s.trust_env = False
        return tls.s
    def fetch(task):
        method, orig_url, info, out_path = task
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path, True
        # 重新取一个有效的 CDN URL（每线程按 method 缓存）
        cache = getattr(tls, "urls", None)
        if cache is None:
            cache = {}; tls.urls = cache
        if method not in cache:
            cache[method] = RangeReader(orig_url)
        rr = cache[method]
        hdr = rr.get(info.header_offset, info.header_offset + 29)
        if len(hdr) < 30 or hdr[:4] != b"PK\x03\x04":
            raise RuntimeError("bad header " + info.filename)
        nlen, elen = struct.unpack_from("<HH", hdr, 26)
        ds = info.header_offset + 30 + nlen + elen
        raw = rr.get(ds, ds + info.compress_size - 1) if info.compress_size else b""
        data = raw if info.compress_type == 0 else zlib.decompress(raw, -15)
        if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
            raise RuntimeError("crc mismatch " + info.filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(data)
        return out_path, False

    done = 0; skipped = 0; errs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(fetch, t) for t in tasks]):
            try:
                p, was_skip = fut.result()
                if was_skip: skipped += 1
                done += 1
                if done % 100 == 0:
                    log(f"progress {done}/{len(tasks)} (skipped {skipped})")
            except Exception as e:
                errs.append(str(e)); log("ERR " + str(e)[:200])
    log(f"done={done} skipped={skipped} errors={len(errs)}")
    if errs:
        raise SystemExit(1)

    # manifest：保留已有 manifest 中其他方法的行，替换本次 methods
    man_path = man_dir / args.manifest_name
    old = []
    if man_path.is_file():
        kept_methods = set(args.methods)
        with open(man_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("manipulation_type") not in kept_methods:
                    old.append(r)
    fields = ["image_path","original_path","label","video_id","source_id","source_dataset",
              "manipulation_type","guideline","is_real","split","license","source","source_url",
              "frame","sha256","bytes"]
    all_rows = old + rows
    with open(man_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            if not r.get("sha256"):
                p = root / r["image_path"]
                b = p.read_bytes() if p.is_file() else b""
                r["sha256"] = hashlib.sha256(b).hexdigest()[:16]
                r["bytes"] = str(len(b))
            w.writerow(r)
    log(f"manifest -> {man_path} rows={len(all_rows)} (new {len(rows)})")


if __name__ == "__main__":
    main()
