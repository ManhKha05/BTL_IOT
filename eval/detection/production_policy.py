"""Mirror of the production post-processing in server/app/services/object_detection_service.py.

Kept here (instead of importing the service) so evaluation can run without torch/ultralytics or a
loaded model.  eval/tests/test_parity.py checks these constants against the server module whenever
the server dependencies are importable, so a drift is caught.

apply_operating_point() turns raw low-threshold predictions (needed for mAP) into what the server
would actually emit, so P/R/F1 are reported at the deployed operating point.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .common import class_aware_nms

# 25 prompts given to YOLO-World in production (VIETNAM_STREET_CLASSES)
YOLO_WORLD_PROMPTS: List[str] = [
    "person", "motorcycle", "car", "bicycle", "bus", "truck",
    "trash bin", "traffic cone", "potted plant", "flower pot", "road barrier", "fence", "bollard", "utility pole",
    "stairs", "staircase", "steps", "door", "crosswalk", "traffic light", "stop sign",
    "chair", "bench", "dog", "cat",
]

DEFAULT_CONFIDENCE_THRESHOLD = 0.35  # settings.CONFIDENCE_THRESHOLD default
CLASS_MIN_CONFIDENCE: Dict[str, float] = {"stairs": 0.07, "staircase": 0.07, "steps": 0.08}
STOP_SIGN_MIN_CONFIDENCE = 0.50
MODEL_CONF_FLOOR = 0.06  # model is run with conf=min(threshold, 0.06)
LOW_CONF_HAZARD_CUTOFF = 0.15
TINY_REL_SIZE = 0.04
TINY_MAX_Y2 = 0.50


def passes_production_filter(raw_label: str, conf: float, bbox, width: int, height: int,
                             conf_thresh: float = DEFAULT_CONFIDENCE_THRESHOLD) -> bool:
    raw = raw_label.lower()
    min_required = CLASS_MIN_CONFIDENCE.get(raw, conf_thresh)
    if raw == "stop sign":
        min_required = max(min_required, STOP_SIGN_MIN_CONFIDENCE)
    if conf < min_required:
        return False
    if min_required < LOW_CONF_HAZARD_CUTOFF and conf < LOW_CONF_HAZARD_CUTOFF:
        rel = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / float(width * height)
        if rel < TINY_REL_SIZE and bbox[3] / float(height) < TINY_MAX_Y2:
            return False
    return True


def apply_operating_point(pred: dict, mode: str = "production", conf: Optional[float] = None) -> dict:
    """mode='production': server thresholds (per-class + tiny-hazard filter) on raw prompt labels.
    mode='global': single threshold `conf` for every class (used for baselines without per-class rules).
    Synonym boxes are then merged with class-aware NMS at IoU 0.5 on the canonical class."""
    out = {k: v for k, v in pred.items() if k != "images"}
    out["operating_point"] = mode if mode == "production" else f"global@{conf}"
    images = []
    for im in pred["images"]:
        keep = []
        for b in im["boxes"]:
            if mode == "production":
                ok = passes_production_filter(b.get("raw", b["cls"]), b["conf"], b["bbox"], im["width"], im["height"])
            else:
                ok = b["conf"] >= conf
            if ok:
                keep.append(b)
        images.append({**im, "boxes": class_aware_nms(keep, 0.5)})
    out["images"] = images
    return out
