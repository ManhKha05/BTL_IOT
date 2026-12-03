#!/usr/bin/env python3
"""Blur faces and licence plates in HN-ChestCam images before any release.

Pipeline (each stage adds boxes to blur; boxes are unioned):

1. Faces   - OpenCV YuNet (``--yunet``, recommended) at full and 2x upscaled
             resolution for small/distant faces; falls back to the Haar cascade
             bundled with OpenCV if no YuNet model is given (lower recall).
2. Plates  - YOLO-World (same weights as the server, ``--yolo-world``) prompted with
             licence-plate synonyms at a deliberately low confidence threshold.
             Recall matters more than precision here: over-blurring is harmless.
3. Heads   - Safety net (``--person-heads``): the top part of every ``person``
             box (from YOLO-World or from existing YOLO labels) is blurred too, which
             catches back-turned, helmeted or tiny faces that face detectors miss.
4. Manual  - ``--manual-boxes manual.csv`` (image_id,x1,y1,x2,y2 in pixels) for
             anything the reviewer adds during QA.

Every image is re-encoded (which drops EXIF/GPS), a review overlay is written to
``<out>/_review/`` (outlines only, never published), and ``anonymize_log.csv`` lists
every blurred region and its source so a human can audit recall.

The release rule (README §4) is: run this script, then a human reviews 100% of
``_review/`` images and adds missed regions to manual.csv, then re-run.

Requirements: opencv-python>=4.8, numpy; ultralytics for --yolo-world.

Example
-------
    python anonymize.py --in data/raw/S01 --out data/anon/S01 \
        --yunet models/face_detection_yunet_2023mar.onnx \
        --yolo-world ../../../server/models/yolov8s-worldv2.pt --person-heads
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    sys.exit("anonymize.py needs opencv-python and numpy: pip install -r requirements.txt")

IMG_EXT = {".jpg", ".jpeg", ".png"}
PLATE_PROMPTS = ["license plate", "number plate", "motorcycle license plate", "car license plate"]
PERSON_PROMPTS = ["person"]
FACE_PROMPTS = ["human face"]


@dataclass
class Region:
    x1: int
    y1: int
    x2: int
    y2: int
    source: str
    score: float = 1.0


# --------------------------------------------------------------------------- utils
def expand(r: Region, w: int, h: int, frac: float) -> Region:
    dx, dy = (r.x2 - r.x1) * frac, (r.y2 - r.y1) * frac
    return Region(max(0, int(r.x1 - dx)), max(0, int(r.y1 - dy)),
                  min(w, int(r.x2 + dx)), min(h, int(r.y2 + dy)), r.source, r.score)


def blur_region(img: np.ndarray, r: Region) -> None:
    """Irreversible blur: pixelate to ~8 blocks across, then Gaussian-smooth."""
    roi = img[r.y1:r.y2, r.x1:r.x2]
    if roi.size == 0:
        return
    h, w = roi.shape[:2]
    blocks = max(2, min(8, w // 4))
    small = cv2.resize(roi, (blocks, max(2, int(blocks * h / max(w, 1)))), interpolation=cv2.INTER_AREA)
    pix = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    k = max(3, (min(w, h) // 3) | 1)
    img[r.y1:r.y2, r.x1:r.x2] = cv2.GaussianBlur(pix, (k, k), 0)


# ------------------------------------------------------------------------ detectors
class FaceDetector:
    def __init__(self, yunet_path: str | None, score: float):
        self.score = score
        self.yunet = None
        if yunet_path:
            if not hasattr(cv2, "FaceDetectorYN"):
                sys.exit("This OpenCV build has no FaceDetectorYN; install opencv-python>=4.8")
            self.yunet = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), score, 0.3, 5000)
        else:
            print("[warn] no --yunet model: using Haar cascade (lower recall). "
                  "Manual review becomes even more important.", file=sys.stderr)
            self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def _yunet(self, img: np.ndarray, scale: float) -> list[Region]:
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]
        self.yunet.setInputSize((w, h))
        _, faces = self.yunet.detect(img)
        out = []
        if faces is not None:
            for f in faces:
                x, y, fw, fh, s = f[0], f[1], f[2], f[3], f[-1]
                out.append(Region(int(x / scale), int(y / scale), int((x + fw) / scale),
                                  int((y + fh) / scale), "face_yunet", float(s)))
        return out

    def __call__(self, img: np.ndarray) -> list[Region]:
        if self.yunet is not None:
            regs = self._yunet(img, 1.0)
            if max(img.shape[:2]) <= 2000:  # 2x pass catches faces < ~20 px
                regs += self._yunet(img, 2.0)
            return regs
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.haar.detectMultiScale(gray, 1.1, 4, minSize=(12, 12))
        return [Region(int(x), int(y), int(x + w), int(y + h), "face_haar") for x, y, w, h in faces]


class YoloWorldDetector:
    def __init__(self, weights: str, plate_conf: float, person_conf: float, device: str | None):
        try:
            from ultralytics import YOLOWorld
        except ImportError:
            sys.exit("--yolo-world needs the ultralytics package (same as the server)")
        self.model = YOLOWorld(weights)
        self.prompts = PLATE_PROMPTS + PERSON_PROMPTS + FACE_PROMPTS
        self.model.set_classes(self.prompts)
        self.plate_conf, self.person_conf, self.device = plate_conf, person_conf, device

    def __call__(self, img: np.ndarray) -> tuple[list[Region], list[Region]]:
        res = self.model.predict(img, conf=min(self.plate_conf, self.person_conf), verbose=False,
                                 device=self.device, imgsz=1280)[0]
        plates, persons = [], []
        for xyxy, c, s in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
            name = self.prompts[int(c)]
            x1, y1, x2, y2 = map(int, xyxy)
            if name in PLATE_PROMPTS and s >= self.plate_conf:
                plates.append(Region(x1, y1, x2, y2, "plate_yoloworld", s))
            elif name in FACE_PROMPTS and s >= self.plate_conf:
                plates.append(Region(x1, y1, x2, y2, "face_yoloworld", s))
            elif name in PERSON_PROMPTS and s >= self.person_conf:
                persons.append(Region(x1, y1, x2, y2, "person_yoloworld", s))
        return plates, persons


def persons_from_yolo_labels(label_file: Path, w: int, h: int, person_id: int = 0) -> list[Region]:
    out = []
    if not label_file.exists():
        return out
    for line in label_file.read_text().splitlines():
        p = line.split()
        if len(p) >= 5 and int(p[0]) == person_id:
            xc, yc, bw, bh = (float(v) for v in p[1:5])
            out.append(Region(int((xc - bw / 2) * w), int((yc - bh / 2) * h),
                              int((xc + bw / 2) * w), int((yc + bh / 2) * h), "person_label"))
    return out


def head_region(p: Region, frac: float) -> Region:
    """Top `frac` of a person box, horizontally trimmed to the central 70%."""
    bw = p.x2 - p.x1
    return Region(int(p.x1 + 0.15 * bw), p.y1, int(p.x2 - 0.15 * bw),
                  int(p.y1 + frac * (p.y2 - p.y1)), "head_from_" + p.source)


def load_manual(path: str | None) -> dict[str, list[Region]]:
    boxes: dict[str, list[Region]] = {}
    if not path:
        return boxes
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            boxes.setdefault(row["image_id"], []).append(
                Region(int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"]), "manual"))
    return boxes


# ----------------------------------------------------------------------------- main
def process(args: argparse.Namespace) -> None:
    src, dst = Path(args.inp), Path(args.out)
    review = dst / "_review"
    dst.mkdir(parents=True, exist_ok=True)
    review.mkdir(exist_ok=True)
    faces = FaceDetector(args.yunet, args.face_score)
    yw = YoloWorldDetector(args.yolo_world, args.plate_conf, args.person_conf, args.device) \
        if args.yolo_world else None
    manual = load_manual(args.manual_boxes)
    if not yw:
        print("[warn] no --yolo-world: licence plates are NOT detected automatically; "
              "add them via --manual-boxes.", file=sys.stderr)

    images = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT and "_review" not in p.parts)
    log_rows = []
    for i, path in enumerate(images, 1):
        img = cv2.imread(str(path))
        if img is None:
            print(f"[skip] unreadable {path}", file=sys.stderr)
            continue
        h, w = img.shape[:2]
        image_id = path.stem
        regions = faces(img)
        persons: list[Region] = []
        if yw:
            plates, persons = yw(img)
            regions += plates
        if args.labels:
            persons += persons_from_yolo_labels(Path(args.labels) / f"{image_id}.txt", w, h)
        if args.person_heads:
            regions += [head_region(p, args.head_frac) for p in persons if (p.y2 - p.y1) > 8]
        regions += manual.get(image_id, [])
        regions = [expand(r, w, h, args.pad) for r in regions]

        for r in regions:
            blur_region(img, r)
            log_rows.append([image_id, r.source, f"{r.score:.3f}", r.x1, r.y1, r.x2, r.y2])
        if not regions:
            log_rows.append([image_id, "none", "", "", "", "", ""])

        rel = path.relative_to(src).with_suffix(".jpg")
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        # cv2.imwrite writes no EXIF -> GPS/device tags are dropped.
        cv2.imwrite(str(dst / rel), img, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        # Review image: blurred output with coloured outlines (green=face, red=plate,
        # yellow=head zone, magenta=manual), downscaled. Internal QA only.
        review_img = img.copy()
        for r in regions:
            color = ((0, 0, 255) if r.source.startswith("plate") else
                     (0, 255, 255) if r.source.startswith("head") else
                     (255, 0, 255) if r.source == "manual" else (0, 255, 0))
            cv2.rectangle(review_img, (r.x1, r.y1), (r.x2, r.y2), color, 2)
        cv2.imwrite(str(review / f"{image_id}.jpg"),
                    cv2.resize(review_img, None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(f"[{i}/{len(images)}] {image_id}: {len(regions)} regions", flush=True)

    with open(dst / "anonymize_log.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image_id", "source", "score", "x1", "y1", "x2", "y2"])
        wr.writerows(log_rows)
    print(f"Done: {len(images)} images -> {dst}. Now review 100% of {review} "
          f"and add misses to a manual boxes CSV, then re-run.")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", required=True, help="folder with raw images (searched recursively)")
    p.add_argument("--out", required=True, help="output folder for blurred images")
    p.add_argument("--yunet", help="path to face_detection_yunet_2023mar.onnx (opencv_zoo)")
    p.add_argument("--face-score", type=float, default=0.5, help="YuNet score threshold (low = more recall)")
    p.add_argument("--yolo-world", help="YOLO-World weights, e.g. server/models/yolov8s-worldv2.pt")
    p.add_argument("--plate-conf", type=float, default=0.05)
    p.add_argument("--person-conf", type=float, default=0.15)
    p.add_argument("--device", default=None, help="ultralytics device, e.g. 0 or cpu")
    p.add_argument("--labels", help="optional folder of YOLO label txt files (class 0 = person)")
    p.add_argument("--person-heads", action="store_true", help="also blur the head zone of every person box")
    p.add_argument("--head-frac", type=float, default=0.22, help="fraction of person box height treated as head")
    p.add_argument("--manual-boxes", help="CSV image_id,x1,y1,x2,y2 of extra regions to blur")
    p.add_argument("--pad", type=float, default=0.2, help="expand each region by this fraction per side")
    p.add_argument("--quality", type=int, default=95, help="output JPEG quality")
    return p.parse_args(argv)


if __name__ == "__main__":
    process(parse_args())
