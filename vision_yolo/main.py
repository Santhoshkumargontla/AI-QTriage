"""
Dedicated YOLO11 Detection Microservice for AI-QTriage (Render Service: vision_yolo).
Loads ONLY YOLO11 so peak RAM stays safely inside a 512 MB Render Free container.
"""

import gc
import os
import sys
import tempfile

import cv2
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    torch.set_num_threads(1)
except Exception:
    pass

app = FastAPI(title="AI-QTriage YOLO11 Detection Service", version="1.0.0")


@app.api_route("/", methods=["GET", "HEAD"])
@app.get("/health")
async def health():
    return {"service": "AI-QTriage YOLO11", "status": "running"}


@app.post("/predict/yolo")
async def predict_yolo(file: UploadFile = File(...), case_id: str = Form("yolo")):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    suffix = os.path.splitext(file.filename or "")[1].lower() or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        img_bgr = cv2.imread(tmp_path)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="Could not decode uploaded image.")
        orig_h, orig_w = img_bgr.shape[:2]

        from ml.vision.yolo_wrapper import YOLO11Detector

        yolo_det = YOLO11Detector()
        if yolo_det.model is None or yolo_det.status == "MODEL_ARTIFACT_MISSING":
            raise HTTPException(status_code=503, detail=f"MODEL_ARTIFACT_MISSING: {yolo_det.model_path}")

        yolo_class_names = list(yolo_det.class_list) if yolo_det.class_list else []
        yolo_info_live = yolo_det.get_info() or {}
        detections = yolo_det.detect_sahi(tmp_path) if (orig_h > 640 or orig_w > 640) else yolo_det.detect(tmp_path)

        best_det = max(detections, key=lambda d: float(d["confidence"])) if detections else None
        finding_class = best_det["finding"] if best_det else None
        yolo_class_support_status = yolo_det.class_status(finding_class) if finding_class else None

        del yolo_det
        gc.collect()

        return {
            "case_id": case_id,
            "original_width": orig_w,
            "original_height": orig_h,
            "detections": detections,
            "best_detection": best_det,
            "yolo_supported_classes": sorted(list(set(yolo_class_names))),
            "yolo_validated_classes": yolo_info_live.get("validated_classes") or [],
            "yolo_unsupported_classes": yolo_info_live.get("unsupported_classes") or [],
            "yolo_class_support": yolo_info_live.get("class_support") or {},
            "yolo_class_support_status": yolo_class_support_status,
            "yolo_promotion_status": yolo_info_live.get("promotion_status"),
            "yolo_dataset_provenance": yolo_info_live.get("dataset_provenance"),
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
