"""本地检索：加载 winner FKD + 对应特征提取器（CPU）。"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deepfake_RAG"))
sys.path.insert(0, str(ROOT))
from multimodal_rag import DeepfakeRAGDatabase, FeatureExtractor, resolve_image_path

class RetrievalEngine:
    def __init__(self, root=None):
        self.root = Path(root or ROOT)
        self.name = ""; self.backbone = ""
        self.db = None; self.ext = None
        self._init_engine()

    def _init_engine(self):
        env_kb = os.environ.get("DEMO_KB", "")
        merged = self.root / "models/clip/clip_lora_ffpp_sowaiba_merged"
        choices = []
        if env_kb:
            choices.append((env_kb, "clip" if "clip_lora" in env_kb else "effort", None, "models/clip/clip_lora_ffpp_sowaiba_merged"))
        choices += [
            ("knowledge_base/ffpp_sowaiba_clip_lora", "clip", None, "models/clip/clip_lora_ffpp_sowaiba_merged"),
            ("knowledge_base/ffpp_sowaiba_effort", "effort", "models/clip/ckpt_ffpp_sowaiba.pth", None),
            ("knowledge_base/ffpp_effort", "effort", "models/clip/ckpt_best.pth", None),
        ]
        chosen = None
        for kb, bb, ckpt, clip in choices:
            kb_abs = self.root / kb
            if not (kb_abs / "faiss_index.bin").is_file(): continue
            if bb == "clip":
                clip_abs = self.root / clip
                saf = clip_abs / "model.safetensors"
                if not (saf.is_file() and saf.stat().st_size > 1_500_000_000): continue
            else:
                if not (self.root / ckpt).is_file(): continue
            chosen = (kb, bb, ckpt, clip); break
        if not chosen:
            raise RuntimeError("没有可用的检索库/权重；请确认 knowledge_base 与 models/clip")
        kb, bb, ckpt, clip = chosen
        self.kb_path = kb; self.backbone = bb
        self.db = DeepfakeRAGDatabase(); self.db.load_database(str(self.root / kb))
        if bb == "clip":
            self.ext = FeatureExtractor(backbone="clip", clip_model=str(self.root / clip), device="cpu")
        else:
            self.ext = FeatureExtractor(backbone="effort", model_path=str(self.root / ckpt), device="cpu")
        self.name = kb

    def _resolve_display_path(self, rel):
        rel = str(rel).replace("\\", "/")
        cands = [self.root / rel, self.root / "data" / "images" / rel]
        for base in [self.root, self.root / "data/images"]:
            cands.append(Path(resolve_image_path(str(base), rel)))
        root = self.root.resolve()
        for q in cands:
            try:
                if q.is_file():
                    return q.resolve().relative_to(root).as_posix()
            except Exception:
                continue
        return ""

    def search(self, image_path, k=5):
        feat = self.ext.extract_features(str(image_path)).unsqueeze(0)
        sims, metas = self.db.search(feat, k)
        out = []
        for rank, (s, m) in enumerate(zip(sims, metas), 1):
            out.append({
                "rank": rank, "similarity": float(s), "label": m.get("label", ""),
                "video_id": m.get("video_id", ""), "source_dataset": m.get("source_dataset", ""),
                "source_id": m.get("source_id", ""),
                "annotation": m.get("annotation", "") or "",
                "image_path": m.get("image_path", ""),
                "display_path": self._resolve_display_path(m.get("image_path", "")),
            })
        return out
