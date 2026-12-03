"""
Dedicated CPU-only Vision Microservice for AI-QTriage (Render Service 2).

Runs YOLO11 -> ResNet34-U-Net -> EfficientNetV2-S + Grad-CAM sequentially,
releasing each model with gc.collect() before loading the next so peak RAM
stays within a 512 MB container budget.
"""

import base64
import gc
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

app = FastAPI(title="AI-QTriage Vision Microservice", version="1.0.0")


@app.api_route("/", methods=["GET", "HEAD"])
@app.get("/health")
def health():
    return {"service": "AI-QTriage Vision Microservice", "status": "running"}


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
    import json
    from ml.models.canonical_paths import exists, resolve_existing
    loc = resolve_existing(rel_path)
    if not exists(loc):
        return fallback
    try:
        with open(loc, encoding="utf-8") as fh:
            return str((json.load(fh) or {}).get("status") or fallback)
    except Exception:
        return fallback


@app.post("/predict/vision")
async def predict_vision(file: UploadFile = File(...), case_id: str = Form("vision")):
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
        img_rgb_orig = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img_rgb_orig.shape[:2]

        from ml.vision.preprocess import preprocess_image_for_inference
        _, padded_rgb, preproc_meta = preprocess_image_for_inference(tmp_path)

        # ── Step 1: YOLO11 Detection ──
        from ml.vision.yolo_wrapper import YOLO11Detector
        yolo_det = YOLO11Detector()
        if yolo_det.model is None or yolo_det.status == "MODEL_ARTIFACT_MISSING":
            raise HTTPException(status_code=503, detail=f"MODEL_ARTIFACT_MISSING: {yolo_det.model_path}")

        yolo_class_names = list(yolo_det.class_list) if yolo_det.class_list else []
        yolo_info_live = yolo_det.get_info() or {}
        detections = yolo_det.detect_sahi(tmp_path) if (orig_h > 640 or orig_w > 640) else yolo_det.detect(tmp_path)

        best_det = max(detections, key=lambda d: float(d["confidence"])) if detections else None
        finding_class = best_det["finding"] if best_det else None
        yolo_conf = best_det["confidence"] if best_det else None
        bbox_orig = best_det["bounding_box"] if best_det else None
        yolo_class_support_status = yolo_det.class_status(finding_class) if finding_class else None

        del yolo_det
        gc.collect()

        # ── Step 2: ResNet34-U-Net Segmentation ──
        from ml.vision.unet_wrapper import UNetSegmenter, interpret_segmentation
        unet_seg = UNetSegmenter()
        try:
            mask, pixel_count, affected_ratio, seg_debug = unet_seg.segment(
                img_rgb_orig, bbox_orig if bbox_orig is not None else None
            )
            parsed_seg = interpret_segmentation(mask, pixel_count, affected_ratio, seg_debug)
        except Exception as unet_err:
            mask, pixel_count, affected_ratio = None, 0, None
            seg_debug = {"error": str(unet_err)}
            parsed_seg = {
                "status": "UNAVAILABLE",
                "display_message": f"Segmentation unavailable ({unet_err})",
                "is_reliable": False,
            }

        full_mask = _compose_full_image_mask(mask, orig_h, orig_w, bbox_orig)
        mask_png_b64 = _encode_image_b64(full_mask * 255, ".png")

        del unet_seg
        gc.collect()

        # ── Step 3: EfficientNetV2-S Classification + Safety-Gated Grad-CAM ──
        from ml.vision.efficientnet_wrapper import EfficientNetV2Classifier, interpret_prediction
        from ml.explainability.grad_cam import maybe_generate_gradcam
        from ml.models.canonical_paths import EFFNET_METADATA, UNET_METADATA

        effnet_clf = EfficientNetV2Classifier()
        if bbox_orig is not None:
            x1o, y1o, x2o, y2o = [int(v) for v in bbox_orig]
            x1o = max(0, x1o)
            y1o = max(0, y1o)
            x2o = min(orig_w, x2o)
            y2o = min(orig_h, y2o)
            roi = img_rgb_orig[y1o:y2o, x1o:x2o] if (y2o > y1o and x2o > x1o) else img_rgb_orig
            probs = effnet_clf.predict(roi)
            overlay_rgb, gradcam_meta = maybe_generate_gradcam(effnet_clf, img_rgb_orig, interpret_prediction(probs))
        else:
            probs = effnet_clf.predict(padded_rgb)
            overlay_rgb, gradcam_meta = maybe_generate_gradcam(effnet_clf, img_rgb_orig, interpret_prediction(probs))

        parsed_clf = interpret_prediction(probs)
        overlay_jpg_b64 = (
            _encode_image_b64(cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR), ".jpg")
            if gradcam_meta.get("overlay_generated") and overlay_rgb is not None
            else None
        )

        del effnet_clf
        gc.collect()

        yolo_supported = sorted(list(set(yolo_class_names)))
        winner = parsed_clf.get("winner")
        eff_confident = bool(parsed_clf.get("is_confident"))
        if not eff_confident or not winner:
            yolo_cov = "NOT APPLICABLE — classifier output withheld"
        elif winner.lower() in set(yolo_supported):
            yolo_cov = "AVAILABLE"
        else:
            yolo_cov = "NOT AVAILABLE"

        seg_reliable = bool(parsed_seg.get("is_reliable"))
        eff_status_str = _model_status(EFFNET_METADATA, "UNKNOWN")
        unet_status_str = _model_status(UNET_METADATA, "UNKNOWN")

        gradcam_fields = {
            "overlay_width": orig_w,
            "overlay_height": orig_h,
            "gradcam_source_model": gradcam_meta.get("source_model"),
            "gradcam_predicted_class": gradcam_meta.get("predicted_class"),
            "gradcam_confidence": gradcam_meta.get("confidence"),
            "gradcam_model_status": gradcam_meta.get("model_status"),
            "gradcam_explanation_status": gradcam_meta.get("explanation_status"),
            "gradcam_label": gradcam_meta.get("gradcam_label"),
            "gradcam_explanation": gradcam_meta.get("gradcam_explanation"),
            "gradcam_reliability": gradcam_meta.get("gradcam_reliability"),
            "gradcam_overlay_generated": gradcam_meta.get("overlay_generated"),
            "gradcam_withheld_reason": gradcam_meta.get("withheld_reason"),
        }

        if best_det is not None:
            vision_results = {
                "yolo_finding": str(finding_class).capitalize(),
                "yolo_finding_detected": True,
                "yolo_supported_classes": yolo_supported,
                "yolo_validated_classes": yolo_info_live.get("validated_classes") or [],
                "yolo_unsupported_classes": yolo_info_live.get("unsupported_classes") or [],
                "yolo_class_support": yolo_info_live.get("class_support") or {},
                "yolo_class_support_status": yolo_class_support_status,
                "yolo_promotion_status": yolo_info_live.get("promotion_status"),
                "yolo_dataset_provenance": yolo_info_live.get("dataset_provenance"),
                "yolo_confidence": yolo_conf,
                "yolo_bounding_box": bbox_orig,
                "all_detections": detections,
                "classifier_finding": winner or parsed_clf.get("abstention_class"),
                "classifier_probability": parsed_clf.get("max_prob"),
                "classifier_status": parsed_clf.get("status"),
                "classifier_model_status": eff_status_str,
                "classifier_reason": parsed_clf.get("reason"),
                "classifier_is_confident": eff_confident,
                "classifier_is_injury_finding": parsed_clf.get("is_injury_finding", eff_confident),
                "classifier_abstention_class": parsed_clf.get("abstention_class"),
                "classifier_category_type": "research_classifier",
                "classifier_yolo_coverage": yolo_cov,
                "segmentation_model_status": unet_status_str,
                "finding": str(finding_class).capitalize(),
                "finding_detected": True,
                "confidence": yolo_conf,
                "bounding_box": bbox_orig,
                "bounding_box_model": bbox_orig,
                "affected_ratio": affected_ratio if seg_reliable else None,
                "affected_area_ratio": affected_ratio if seg_reliable else None,
                "segmentation_available": seg_reliable,
                "segmentation_reliable": seg_reliable,
                "segmentation_reason": parsed_seg.get("display_message") or "No reliable segmentation mask available.",
                "classification": parsed_clf.get("class_probs"),
                **gradcam_fields,
                "original_width": orig_w,
                "original_height": orig_h,
                "preprocessing_meta": preproc_meta,
                "segmentation_debug": seg_debug,
                "segmentation_status": parsed_seg.get("status"),
                "segmentation_message": parsed_seg.get("display_message"),
                "segmentation_trust": parsed_seg.get("status"),
                "model_version": best_det.get("model_version", "v1.0.0"),
                "model_status": best_det.get("model_status", "UNKNOWN"),
                "model_path": best_det.get("model_path", ""),
            }
        else:
            vision_results = {
                "yolo_finding": None,
                "yolo_finding_detected": False,
                "yolo_supported_classes": yolo_supported,
                "yolo_validated_classes": yolo_info_live.get("validated_classes") or [],
                "yolo_unsupported_classes": yolo_info_live.get("unsupported_classes") or [],
                "yolo_class_support": yolo_info_live.get("class_support") or {},
                "yolo_class_support_status": None,
                "yolo_promotion_status": yolo_info_live.get("promotion_status"),
                "yolo_dataset_provenance": yolo_info_live.get("dataset_provenance"),
                "yolo_confidence": None,
                "yolo_bounding_box": None,
                "all_detections": [],
                "classifier_finding": winner or parsed_clf.get("abstention_class"),
                "classifier_probability": parsed_clf.get("max_prob"),
                "classifier_status": parsed_clf.get("status"),
                "classifier_model_status": eff_status_str,
                "classifier_reason": parsed_clf.get("reason"),
                "classifier_category_type": "research_classifier",
                "classifier_yolo_coverage": yolo_cov,
                "segmentation_model_status": unet_status_str,
                "classifier_low_confidence": parsed_clf.get("low_confidence"),
                "classifier_confidence_status": "Confident" if eff_confident else "Withheld",
                "classifier_is_confident": eff_confident,
                "classifier_is_injury_finding": parsed_clf.get("is_injury_finding", eff_confident),
                "classifier_abstention_class": parsed_clf.get("abstention_class"),
                "classifier_max_prob": parsed_clf.get("max_prob"),
                "finding": None,
                "raw_finding": winner,
                "finding_detected": False,
                "detection_message": (
                    f"Visible finding not confidently detected by YOLO11 "
                    f"(supported: {', '.join(yolo_supported)}). "
                    + (
                        f"Research classifier category: {winner}."
                        if eff_confident and winner
                        else f"Research classifier output withheld ({parsed_clf.get('status')}: {parsed_clf.get('reason')})."
                    )
                ),
                "confidence": None,
                "bounding_box": None,
                "affected_ratio": affected_ratio if seg_reliable else None,
                "affected_area_ratio": affected_ratio if seg_reliable else None,
                "segmentation_available": seg_reliable,
                "segmentation_reliable": seg_reliable,
                "segmentation_reason": parsed_seg.get("display_message") or "No reliable segmentation mask available.",
                "classification": parsed_clf.get("class_probs"),
                **gradcam_fields,
                "original_width": orig_w,
                "original_height": orig_h,
                "preprocessing_meta": preproc_meta,
                "segmentation_debug": seg_debug,
                "segmentation_status": parsed_seg.get("status"),
                "segmentation_message": parsed_seg.get("display_message"),
                "denominator_label": "full image",
                "segmentation_trust": parsed_seg.get("status"),
            }

        return {
            "vision_results": vision_results,
            "mask_png_b64": mask_png_b64,
            "overlay_jpg_b64": overlay_jpg_b64,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
