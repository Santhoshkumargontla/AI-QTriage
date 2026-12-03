"""
Async HTTP vision delegation client for Render multi-service Core API.

Supports:
1. Split 2-service vision architecture (preferred for 512 MB Render containers):
   - YOLO_SERVICE_URL -> POST /predict/yolo
   - SEG_SERVICE_URL  -> POST /predict/seg
   Executed concurrently via httpx.AsyncClient + asyncio.gather so FastAPI
   stays completely non-blocking and responsive to /api/health checks.
2. Legacy single-service fallback (VISION_SERVICE_URL -> POST /predict/vision).
"""

import asyncio
import base64
import os
import httpx


def _save_vision_artifacts(
    vision_results: dict,
    mask_b64: str | None,
    overlay_b64: str | None,
    img_ref: str,
    case_id: str,
    upload_dir: str,
) -> dict:
    image_filename = os.path.basename(img_ref)
    vision_results["image_url"] = f"/uploads/{image_filename}"

    mask_filename = f"{case_id}_mask.png"
    mask_path = os.path.join(upload_dir, mask_filename)
    if mask_b64:
        with open(mask_path, "wb") as mf:
            mf.write(base64.b64decode(mask_b64))
        vision_results["mask_path"] = mask_path
        vision_results["mask_url"] = f"/uploads/{mask_filename}"
    else:
        vision_results["mask_path"] = None
        vision_results["mask_url"] = None

    overlay_filename = f"{case_id}_overlay.jpg"
    overlay_disk = os.path.join(upload_dir, overlay_filename)
    if overlay_b64 and vision_results.get("gradcam_overlay_generated"):
        with open(overlay_disk, "wb") as of:
            of.write(base64.b64decode(overlay_b64))
        vision_results["overlay_path"] = overlay_disk
        vision_results["overlay_url"] = f"/uploads/{overlay_filename}"
    else:
        vision_results["overlay_path"] = None
        vision_results["overlay_url"] = None
        if os.path.exists(overlay_disk):
            try:
                os.remove(overlay_disk)
            except OSError:
                pass

    return vision_results


async def run_remote_split_vision(
    img_ref: str,
    case_id: str,
    upload_dir: str,
    yolo_url: str,
    seg_url: str,
) -> dict:
    """Call YOLO11 service and EfficientNet+U-Net service concurrently via httpx.AsyncClient."""
    with open(img_ref, "rb") as fh:
        img_bytes = fh.read()
    filename = os.path.basename(img_ref)

    async with httpx.AsyncClient(timeout=90.0) as client:
        yolo_req = client.post(
            f"{yolo_url.rstrip('/')}/predict/yolo",
            files={"file": (filename, img_bytes, "application/octet-stream")},
            data={"case_id": case_id},
        )
        seg_req = client.post(
            f"{seg_url.rstrip('/')}/predict/seg",
            files={"file": (filename, img_bytes, "application/octet-stream")},
            data={"case_id": case_id, "bbox_json": ""},
        )
        yolo_resp, seg_resp = await asyncio.gather(yolo_req, seg_req)

    yolo_resp.raise_for_status()
    seg_resp.raise_for_status()
    y = yolo_resp.json()
    s = seg_resp.json()

    orig_w = int(y.get("original_width") or s.get("original_width") or 0)
    orig_h = int(y.get("original_height") or s.get("original_height") or 0)

    detections = y.get("detections") or []
    best_det = y.get("best_detection")
    yolo_supported = y.get("yolo_supported_classes") or []

    parsed_clf = s.get("parsed_classifier") or {}
    gradcam_meta = s.get("gradcam_meta") or {}
    parsed_seg = s.get("parsed_segmentation") or {}
    seg_debug = s.get("segmentation_debug") or {}
    affected_ratio = s.get("affected_ratio")
    seg_reliable = bool(parsed_seg.get("is_reliable"))

    winner = parsed_clf.get("winner")
    eff_confident = bool(parsed_clf.get("is_confident"))
    if not eff_confident or not winner:
        yolo_cov = "NOT APPLICABLE — classifier output withheld"
    elif winner.lower() in {str(c).lower() for c in yolo_supported}:
        yolo_cov = "AVAILABLE"
    else:
        yolo_cov = "NOT AVAILABLE"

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
        finding_class = str(best_det.get("finding") or "")
        yolo_conf = best_det.get("confidence")
        bbox_orig = best_det.get("bounding_box")
        vision_results = {
            "yolo_finding": finding_class.capitalize(),
            "yolo_finding_detected": True,
            "yolo_supported_classes": yolo_supported,
            "yolo_validated_classes": y.get("yolo_validated_classes") or [],
            "yolo_unsupported_classes": y.get("yolo_unsupported_classes") or [],
            "yolo_class_support": y.get("yolo_class_support") or {},
            "yolo_class_support_status": y.get("yolo_class_support_status"),
            "yolo_promotion_status": y.get("yolo_promotion_status"),
            "yolo_dataset_provenance": y.get("yolo_dataset_provenance"),
            "yolo_confidence": yolo_conf,
            "yolo_bounding_box": bbox_orig,
            "all_detections": detections,
            "classifier_finding": winner or parsed_clf.get("abstention_class"),
            "classifier_probability": parsed_clf.get("max_prob"),
            "classifier_status": parsed_clf.get("status"),
            "classifier_model_status": s.get("classifier_model_status", "UNKNOWN"),
            "classifier_reason": parsed_clf.get("reason"),
            "classifier_is_confident": eff_confident,
            "classifier_is_injury_finding": parsed_clf.get("is_injury_finding", eff_confident),
            "classifier_abstention_class": parsed_clf.get("abstention_class"),
            "classifier_category_type": "research_classifier",
            "classifier_yolo_coverage": yolo_cov,
            "segmentation_model_status": s.get("segmentation_model_status", "UNKNOWN"),
            "finding": finding_class.capitalize(),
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
            "preprocessing_meta": s.get("preprocessing_meta"),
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
            "yolo_validated_classes": y.get("yolo_validated_classes") or [],
            "yolo_unsupported_classes": y.get("yolo_unsupported_classes") or [],
            "yolo_class_support": y.get("yolo_class_support") or {},
            "yolo_class_support_status": None,
            "yolo_promotion_status": y.get("yolo_promotion_status"),
            "yolo_dataset_provenance": y.get("yolo_dataset_provenance"),
            "yolo_confidence": None,
            "yolo_bounding_box": None,
            "all_detections": [],
            "classifier_finding": winner or parsed_clf.get("abstention_class"),
            "classifier_probability": parsed_clf.get("max_prob"),
            "classifier_status": parsed_clf.get("status"),
            "classifier_model_status": s.get("classifier_model_status", "UNKNOWN"),
            "classifier_reason": parsed_clf.get("reason"),
            "classifier_category_type": "research_classifier",
            "classifier_yolo_coverage": yolo_cov,
            "segmentation_model_status": s.get("segmentation_model_status", "UNKNOWN"),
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
            "preprocessing_meta": s.get("preprocessing_meta"),
            "segmentation_debug": seg_debug,
            "segmentation_status": parsed_seg.get("status"),
            "segmentation_message": parsed_seg.get("display_message"),
            "denominator_label": "full image",
            "segmentation_trust": parsed_seg.get("status"),
        }

    return _save_vision_artifacts(
        vision_results,
        s.get("mask_png_b64"),
        s.get("overlay_jpg_b64"),
        img_ref,
        case_id,
        upload_dir,
    )


async def run_remote_single_vision(
    img_ref: str,
    case_id: str,
    upload_dir: str,
    vision_url: str,
) -> dict:
    """Async legacy single-service remote vision call via httpx.AsyncClient."""
    with open(img_ref, "rb") as fh:
        img_bytes = fh.read()
    filename = os.path.basename(img_ref)
    async with httpx.AsyncClient(timeout=90.0) as client:
        resp = await client.post(
            f"{vision_url.rstrip('/')}/predict/vision",
            files={"file": (filename, img_bytes, "application/octet-stream")},
            data={"case_id": case_id},
        )
    resp.raise_for_status()
    payload = resp.json()
    return _save_vision_artifacts(
        dict(payload.get("vision_results") or {}),
        payload.get("mask_png_b64"),
        payload.get("overlay_jpg_b64"),
        img_ref,
        case_id,
        upload_dir,
    )
