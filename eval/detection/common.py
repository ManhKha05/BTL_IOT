"""Shared helpers for detector evaluation. Standard library only (no numpy / torch).

Unified ground-truth format (gt.json):
    {"images": [{"file": "rod/0001.jpg", "width": 640, "height": 480, "source": "rod",
                 "boxes": [{"cls": "car" | null, "orig": "Car", "bbox": [x1, y1, x2, y2]}]}]}
Unified prediction format (pred_<model>.json):
    {"model": "...", "conf_floor": 0.01, "imgsz": 640, "device": "cpu",
     "images": [{"file": "rod/0001.jpg", "width": 640, "height": 480, "infer_ms": 41.2,
                 "boxes": [{"cls": "car", "raw": "car", "conf": 0.87, "bbox": [x1, y1, x2, y2]}]}]}
Boxes are absolute pixel xyxy. "cls" is always a canonical class from class_mapping.json.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
DEFAULT_MAPPING = HERE / "class_mapping.json"


def load_mapping(path: Optional[Path] = None) -> dict:
    with open(path or DEFAULT_MAPPING, encoding="utf-8") as f:
        return json.load(f)


def load_json(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# Same thresholds as determine_position() in server/app/services/object_detection_service.py
POS_LEFT_MAX = 0.33
POS_RIGHT_MIN = 0.67


def position(bbox: Sequence[float], width: float) -> str:
    cx = (bbox[0] + bbox[2]) / 2.0
    if cx < width * POS_LEFT_MAX:
        return "left"
    if cx > width * POS_RIGHT_MIN:
        return "right"
    return "center"


def class_aware_nms(boxes: List[dict], iou_thr: float = 0.5) -> List[dict]:
    """Keep highest-confidence box among same-class boxes overlapping >= iou_thr.
    Used after mapping synonym prompts (stairs/staircase/steps ...) to one canonical class."""
    kept: List[dict] = []
    for b in sorted(boxes, key=lambda x: -x["conf"]):
        if all(k["cls"] != b["cls"] or iou(k["bbox"], b["bbox"]) < iou_thr for k in kept):
            kept.append(b)
    return kept


def image_size(path) -> tuple:
    """(width, height) of a JPEG/PNG/BMP/GIF/WEBP file using only the header."""
    with open(path, "rb") as f:
        head = f.read(32)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            return struct.unpack(">II", head[16:24])
        if head[:6] in (b"GIF87a", b"GIF89a"):
            return struct.unpack("<HH", head[6:10])
        if head[:2] == b"BM":
            w, h = struct.unpack("<ii", head[18:26])
            return w, abs(h)
        if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            f.seek(12)
            chunk = f.read(4)
            data = f.read(26)
            if chunk == b"VP8X":
                w = 1 + int.from_bytes(data[8:11], "little")
                h = 1 + int.from_bytes(data[11:14], "little")
                return w, h
            if chunk == b"VP8 ":
                w, h = struct.unpack("<HH", data[10:14])
                return w & 0x3FFF, h & 0x3FFF
            if chunk == b"VP8L":
                bits = int.from_bytes(data[5:9], "little")
                return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        if head[:2] == b"\xff\xd8":
            f.seek(2)
            while True:
                marker = f.read(2)
                if len(marker) < 2 or marker[0] != 0xFF:
                    break
                code = marker[1]
                if code in (0xD8, 0x01) or 0xD0 <= code <= 0xD7:
                    continue
                seg_len = struct.unpack(">H", f.read(2))[0]
                if code in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    f.read(1)
                    h, w = struct.unpack(">HH", f.read(4))
                    return w, h
                f.seek(seg_len - 2, 1)
    raise ValueError(f"Unsupported or corrupt image header: {path}")


def group_of(mapping: dict) -> Dict[str, str]:
    return {c: g for g, classes in mapping["groups"].items() for c in classes}
