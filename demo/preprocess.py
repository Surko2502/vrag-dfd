"""Query preprocessing: detect face and crop with margin when the uploaded image is not already a face close-up."""
import os
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

MODEL = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"


def detect_largest_face(bgr):
    if not MODEL.is_file():
        return None
    h, w = bgr.shape[:2]
    detector = cv2.FaceDetectorYN_create(str(MODEL), "", (w, h), score_threshold=0.55, nms_threshold=0.3, top_k=5000)
    _, faces = detector.detect(bgr)
    if faces is None or len(faces) == 0:
        return None
    # columns: x, y, w, h, 5 landmarks..., score
    f = max(faces, key=lambda r: float(r[2]) * float(r[3]))
    return [float(x) for x in f[:4]] + [float(f[-1])]


def prepare_query_image(image_path: str, out_dir: str):
    """Return (path_for_model, meta). If face is small/uncropped, produce a 224x224 face crop."""
    p = Path(image_path)
    im = Image.open(p).convert("RGB")
    arr = np.array(im)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    h, w = arr.shape[:2]
    face = detect_largest_face(bgr)
    meta = {"original_size": [w, h], "face_detected": bool(face), "face_crop_used": False}
    if face:
        x, y, fw, fh = face[:4]
        area_ratio = (fw * fh) / max(w * h, 1)
        meta.update({"face_bbox": [round(x, 1), round(y, 1), round(fw, 1), round(fh, 1)],
                     "face_area_ratio": round(area_ratio, 4)})
        # Full-frame / half-body uploads have small faces or extreme aspect ratio.
        need_crop = area_ratio < 0.30 or (w / max(h, 1) > 1.8) or (h / max(w, 1) > 1.8) or min(w, h) < 180
        if need_crop:
            side = int(max(fw, fh) * 1.35)
            side = max(side, 64)
            cx, cy = x + fw / 2.0, y + fh / 2.0
            x1 = int(round(cx - side / 2.0)); y1 = int(round(cy - side / 2.0))
            x1 = max(0, min(x1, max(w - side, 0))); y1 = max(0, min(y1, max(h - side, 0)))
            x2 = min(w, x1 + side); y2 = min(h, y1 + side)
            crop = im.crop((x1, y1, x2, y2)).resize((224, 224), Image.BILINEAR)
            out = Path(out_dir) / f"{p.stem}_face.jpg"
            crop.save(out, quality=95)
            meta.update({"face_crop_used": True, "crop_box": [x1, y1, x2, y2]})
            return str(out), meta
    return str(p), meta
