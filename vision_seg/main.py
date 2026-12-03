"""
Dedicated EfficientNetV2 + ResNet34-U-Net Microservice for AI-QTriage (Render Service: vision_seg).
Runs EfficientNetV2 (+ Grad-CAM), frees it via gc.collect(), then runs ResNet34-U-Net
so peak RAM stays safely inside a 512 MB Render Free container.
"""

import base64
import gc
import json
import os
import sys
import tempfile

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    torch.set_num_threads(1)
except Exception:
    pass

app = FastAPI(title="AI-QTriage Classifier & Segmentation Service", version="1.0.0")


@app.api_route("/", methods=["GET", "HEAD"])
@app.get("/health")
async def health():
    return {"service": "AI-QTriage EfficientNet + U-Net", "status": "running"}


def _compose_full_image_mask(mask, orig_h: int, orig_w: int, bbox=None) -> np.ndarray:
    full = np.zeros((int(orig_h), int(orig_w)), dtype=np.uint8)
    if mask is None:
        return full
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[:, :, 0]
    m = (m > 0).astype(np.uint8)
    if bbox is not None:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(int(orig_w), x2)
        y2 = min(int(orig_h), y2)
        if x2 > x1 and y2 > y1:
            rh, rw = y2 - y1, x2 - x1
            if m.shape[0] != rh or m.shape[1] != rw:
                m = cv2.resize(m, (rw, rh), interpolation=cv2.INTER_NEAREST)
            full[y1:y2, x1:x2] = m
            return full
    if m.shape[0] == int(orig_h) and m.shape[1] == int(orig_w):
        return m
    return full


def _encode_image_b64(arr: np.ndarray, ext: str = ".png") -> str:
    ok, buf = cv2.imencode(ext, arr)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _model_status(rel_path: str, fallback: str) -> str:
    from ml.models.canonical_paths import exists, resolve_existing
    loc = resolve_existing(rel_path)
    if not exists(loc):
        return fallback
    try:
        with open(loc, encoding="utf-8") as fh:
            return str((json.load(fh) or {}).get("status") or fallback)
    except Exception:
        return fallback


@app.post("/predict/seg")
async def predict_seg(
    file: UploadFile = File(...),
    case_id: str = Form("seg"),
    bbox_json: str = Form(""),
):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    bbox = None
    if bbox_json and bbox_json.strip():
        try:
            parsed_box = json.loads(bbox_json)
            if isinstance(parsed_box, list) and len(parsed_box) >= 4:
                bbox = [float(v) for v in parsed_box[:4]]
        except Exception:
            bbox = None

    suffix = os.path.splitext(file.filename or "")[1].lower() or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        img_bgr = cv2.imread(tmp_path)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="Could not decode uploaded image.")
        img_rgb_orig = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img_rgb_orig.shape[:2]

        from ml.vision.preprocess import preprocess_image_for_inference
        _, padded_rgb, preproc_meta = preprocess_image_for_inference(tmp_path)

        # ── Step 1: EfficientNetV2-S Classification + Safety-Gated Grad-CAM ──
        from ml.vision.efficientnet_wrapper import EfficientNetV2Classifier, interpret_prediction
        from ml.explainability.grad_cam import maybe_generate_gradcam
        from ml.models.canonical_paths import EFFNET_METADATA, UNET_METADATA

        effnet_clf = EfficientNetV2Classifier()
        if bbox is not None:
            x1o, y1o, x2o, y2o = [int(v) for v in bbox]
            x1o = max(0, x1o)
            y1o = max(0, y1o)
            x2o = min(orig_w, x2o)
            y2o = min(orig_h, y2o)
            roi = img_rgb_orig[y1o:y2o, x1o:x2o] if (y2o > y1o and x2o > x1o) else img_rgb_orig
            probs = effnet_clf.predict(roi)
        else:
            probs = effnet_clf.predict(padded_rgb)

        parsed_clf = interpret_prediction(probs)
        overlay_rgb, gradcam_meta = maybe_generate_gradcam(effnet_clf, img_rgb_orig, parsed_clf)
        overlay_jpg_b64 = (
            _encode_image_b64(cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR), ".jpg")
            if gradcam_meta.get("overlay_generated") and overlay_rgb is not None
            else None
        )

        del effnet_clf
        gc.collect()

        # ── Step 2: ResNet34-U-Net Segmentation ──
        from ml.vision.unet_wrapper import UNetSegmenter, interpret_segmentation

        unet_seg = UNetSegmenter()
        try:
            mask, pixel_count, affected_ratio, seg_debug = unet_seg.segment(img_rgb_orig, bbox)
            parsed_seg = interpret_segmentation(mask, pixel_count, affected_ratio, seg_debug)
        except Exception as unet_err:
            mask, pixel_count, affected_ratio = None, 0, None
            seg_debug = {"error": str(unet_err)}
            parsed_seg = {
                "status": "UNAVAILABLE",
                "display_message": f"Segmentation unavailable ({unet_err})",
                "is_reliable": False,
            }

        full_mask = _compose_full_image_mask(mask, orig_h, orig_w, bbox)
        mask_png_b64 = _encode_image_b64(full_mask * 255, ".png")

        del unet_seg
        gc.collect()

        return {
            "case_id": case_id,
            "original_width": orig_w,
            "original_height": orig_h,
            "preprocessing_meta": preproc_meta,
            "parsed_classifier": parsed_clf,
            "classifier_model_status": _model_status(EFFNET_METADATA, "UNKNOWN"),
            "gradcam_meta": gradcam_meta,
            "overlay_jpg_b64": overlay_jpg_b64,
            "parsed_segmentation": parsed_seg,
            "affected_ratio": affected_ratio,
            "segmentation_debug": seg_debug,
            "segmentation_model_status": _model_status(UNET_METADATA, "UNKNOWN"),
            "mask_png_b64": mask_png_b64,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
