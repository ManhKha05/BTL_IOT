"""Run a detector over the images of a gt.json and save raw predictions (low confidence floor, for mAP).

Model spec:  <kind>:<weights>
  world:yolov8s-worldv2.pt   YOLO-World v2 with the 25 production prompts (same as the server)
  world:yolov8m-worldv2.pt   larger YOLO-World baselines
  coco:yolov8n.pt            closed-set YOLOv8n trained on COCO; only COCO classes with a canonical
                             counterpart are kept (see class_mapping.json: prediction_aliases)
  custom:runs/ft/best.pt     fine-tuned model whose class names already are canonical names

Weights are looked up as given, then in server/models/.  Ultralytics downloads official weights
automatically when a bare name such as yolov8n.pt is not found locally.

Example:
  python -m eval.detection.predict --gt eval/data/bench144/gt.json --model world:yolov8s-worldv2.pt --out eval/runs/pred_yw_s.json --device cpu
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from .common import load_json, load_mapping, save_json
from .production_policy import MODEL_CONF_FLOOR, YOLO_WORLD_PROMPTS

REPO = Path(__file__).resolve().parents[2]


def _resolve_weights(w: str) -> str:
    p = Path(w)
    if p.exists():
        return str(p)
    cand = REPO / "server" / "models" / p.name
    return str(cand) if cand.exists() else w


def load_model(spec: str):
    kind, weights = spec.split(":", 1)
    weights = _resolve_weights(weights)
    if kind == "world":
        from ultralytics import YOLOWorld
        m = YOLOWorld(weights)
        m.set_classes(list(YOLO_WORLD_PROMPTS))
    elif kind in ("coco", "custom"):
        from ultralytics import YOLO
        m = YOLO(weights)
    else:
        raise SystemExit(f"unknown model kind '{kind}' (use world|coco|custom)")
    return kind, weights, m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conf-floor", type=float, default=0.01,
                    help="keep raw boxes >= this (mAP needs the full PR curve; production floor is %.2f)" % MODEL_CONF_FLOOR)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--image-root", type=Path, default=None,
                    help="if set, image path = image-root/<file>; else gt 'src_path'")
    ap.add_argument("--mapping", type=Path, default=None)
    args = ap.parse_args(argv)

    import cv2  # installed with ultralytics

    mapping = load_mapping(args.mapping)
    aliases = mapping["prediction_aliases"]
    canon = set(mapping["canonical_classes"])
    kind, weights, model = load_model(args.model)
    names = model.names

    gt = load_json(args.gt)
    # warm-up so the first image's latency is not a cold start
    import numpy as np
    model(np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8), conf=args.conf_floor, device=args.device, verbose=False)

    out_images = []
    for k, im in enumerate(gt["images"]):
        path = (args.image_root / im["file"]) if args.image_root else Path(im["src_path"])
        img = cv2.imread(str(path))  # BGR, as in production
        if img is None:
            raise SystemExit(f"cannot read {path}")
        h, w = img.shape[:2]
        if (w, h) != (im["width"], im["height"]):
            print(f"[warn] {im['file']}: decoded {w}x{h} != gt {im['width']}x{im['height']} (EXIF rotation?)")
        t0 = time.perf_counter()
        res = model(img, conf=args.conf_floor, imgsz=args.imgsz, device=args.device, verbose=False, max_det=300)
        ms = (time.perf_counter() - t0) * 1000
        boxes = []
        for b in res[0].boxes:
            raw = names[int(b.cls[0].item())]
            cls = raw if (kind == "custom" and raw in canon) else aliases.get(raw)
            if cls is None:
                continue  # e.g. COCO 'airplane' from yolov8n: no canonical counterpart
            x1, y1, x2, y2 = (round(float(v), 1) for v in b.xyxy[0].tolist())
            boxes.append({"cls": cls, "raw": raw, "conf": round(float(b.conf[0].item()), 4), "bbox": [x1, y1, x2, y2]})
        out_images.append({"file": im["file"], "width": w, "height": h, "infer_ms": round(ms, 2), "boxes": boxes})
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(gt['images'])}")

    predictable = sorted({aliases[n] for n in names.values() if n in aliases} if kind != "custom"
                         else {n for n in names.values() if n in canon})
    save_json({"model": args.model, "weights": weights, "kind": kind, "conf_floor": args.conf_floor,
               "imgsz": args.imgsz, "device": args.device, "predictable_classes": predictable,
               "images": out_images}, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
