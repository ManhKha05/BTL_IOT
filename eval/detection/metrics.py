"""COCO-style detection metrics in pure Python.

- Matching: per image and per class, predictions sorted by confidence (desc) are greedily matched
  to the still-unmatched ground-truth box of the same class with the highest IoU >= iou_thr.
- AP: area under the monotone precision envelope, sampled at 101 recall points (COCO).
- mAP@0.5 uses iou_thr = 0.50; mAP@0.5:0.95 averages AP over iou_thr = 0.50, 0.55, ..., 0.95.
- Classes with zero GT instances in the evaluated set are excluded from the mean (AP undefined).
- Optional ignore regions: GT boxes whose class is None (label not mapped). A prediction that is not
  matched to a real GT but overlaps an ignore box with IoU >= iou_thr counts as neither TP nor FP.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .common import iou

IOU_RANGE = [round(0.50 + 0.05 * i, 2) for i in range(10)]


def match_image(
    gts: List[dict], preds: List[dict], iou_thr: float, use_ignore: bool
) -> Tuple[List[Tuple[dict, Optional[int]]], int]:
    """Return ([(pred, matched_gt_index | None | -1)], n_gt).  -1 means 'ignored'.
    Matching is class-aware: a prediction can only match GT of the same class."""
    real = [(i, g) for i, g in enumerate(gts) if g["cls"] is not None]
    ignore = [g for g in gts if g["cls"] is None] if use_ignore else []
    used = set()
    out = []
    for p in sorted(preds, key=lambda x: -x["conf"]):
        best, best_iou = None, iou_thr
        for i, g in real:
            if i in used or g["cls"] != p["cls"]:
                continue
            v = iou(p["bbox"], g["bbox"])
            if v >= best_iou:
                best, best_iou = i, v
        if best is not None:
            used.add(best)
            out.append((p, best))
        elif any(iou(p["bbox"], g["bbox"]) >= iou_thr for g in ignore):
            out.append((p, -1))
        else:
            out.append((p, None))
    return out, len(real)


def average_precision(scored: List[Tuple[float, bool]], n_gt: int) -> float:
    """scored: (confidence, is_tp) for every non-ignored prediction of one class."""
    if n_gt == 0:
        return float("nan")
    scored = sorted(scored, key=lambda x: -x[0])
    tp = fp = 0
    rec, prec = [], []
    for _, is_tp in scored:
        if is_tp:
            tp += 1
        else:
            fp += 1
        rec.append(tp / n_gt)
        prec.append(tp / (tp + fp))
    # precision envelope
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    ap, j = 0.0, 0
    for r in (k / 100.0 for k in range(101)):
        while j < len(rec) and rec[j] < r - 1e-12:
            j += 1
        ap += prec[j] if j < len(prec) else 0.0
    return ap / 101.0


def _pairs(gt: dict, pred: dict) -> List[Tuple[dict, dict]]:
    pmap = {im["file"]: im for im in pred["images"]}
    missing = [im["file"] for im in gt["images"] if im["file"] not in pmap]
    if missing:
        raise ValueError(f"{len(missing)} GT images have no prediction entry, e.g. {missing[:3]}")
    return [(im, pmap[im["file"]]) for im in gt["images"]]


def per_class_ap(gt: dict, pred: dict, classes: Sequence[str], iou_thr: float, use_ignore: bool) -> Dict[str, float]:
    scored: Dict[str, List[Tuple[float, bool]]] = defaultdict(list)
    n_gt: Dict[str, int] = defaultdict(int)
    for g_im, p_im in _pairs(gt, pred):
        for c in classes:
            g = [b for b in g_im["boxes"] if b["cls"] == c or b["cls"] is None]
            p = [b for b in p_im["boxes"] if b["cls"] == c]
            matches, _ = match_image(g, p, iou_thr, use_ignore)
            n_gt[c] += sum(1 for b in g if b["cls"] == c)
            for pb, m in matches:
                if m == -1:
                    continue
                scored[c].append((pb["conf"], m is not None))
    return {c: average_precision(scored[c], n_gt[c]) for c in classes}


def ap_table(gt: dict, pred: dict, classes: Sequence[str], use_ignore: bool = False) -> Dict[str, Dict[str, float]]:
    """{class: {"AP50": .., "AP50_95": ..}}"""
    by_thr = {t: per_class_ap(gt, pred, classes, t, use_ignore) for t in IOU_RANGE}
    out = {}
    for c in classes:
        vals = [by_thr[t][c] for t in IOU_RANGE]
        out[c] = {"AP50": by_thr[0.5][c], "AP50_95": sum(vals) / len(vals)}
    return out


def nanmean(xs: Iterable[float]) -> float:
    v = [x for x in xs if x == x]
    return sum(v) / len(v) if v else float("nan")


def counts_at_operating_point(
    gt: dict, pred: dict, classes: Sequence[str], iou_thr: float = 0.5, use_ignore: bool = False
) -> Dict[str, Dict[str, int]]:
    """TP / FP / FN per class for already-thresholded predictions."""
    res = {c: {"tp": 0, "fp": 0, "fn": 0, "n_gt": 0} for c in classes}
    cls_set = set(classes)
    for g_im, p_im in _pairs(gt, pred):
        g = [b for b in g_im["boxes"] if b["cls"] in cls_set or b["cls"] is None]
        p = [b for b in p_im["boxes"] if b["cls"] in cls_set]
        # class-aware matching, all classes of the image at once
        by_cls = defaultdict(list)
        for b in p:
            by_cls[b["cls"]].append(b)
        for c in classes:
            gc = [b for b in g if b["cls"] == c or b["cls"] is None]
            matches, n = match_image(gc, by_cls.get(c, []), iou_thr, use_ignore)
            tp = sum(1 for _, m in matches if m is not None and m != -1)
            fp = sum(1 for _, m in matches if m is None)
            res[c]["tp"] += tp
            res[c]["fp"] += fp
            res[c]["fn"] += n - tp
            res[c]["n_gt"] += n
    return res


def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if (p == p and r == r and p + r > 0) else (0.0 if tp == 0 and (tp + fp + fn) else float("nan"))
    return p, r, f


def class_agnostic_recall(gt: dict, pred: dict, classes: Sequence[str], iou_thr: float = 0.5) -> Tuple[int, int]:
    """Obstacle 'found at all' rate: a GT box counts as found if ANY prediction (any class) overlaps it
    with IoU >= iou_thr (one-to-one greedy).  Relevant for safety: wrong label but right location."""
    cls_set = set(classes)
    found = total = 0
    for g_im, p_im in _pairs(gt, pred):
        g = [b for b in g_im["boxes"] if b["cls"] in cls_set]
        used = set()
        for p in sorted(p_im["boxes"], key=lambda x: -x["conf"]):
            best, bv = None, iou_thr
            for i, gb in enumerate(g):
                if i in used:
                    continue
                v = iou(p["bbox"], gb["bbox"])
                if v >= bv:
                    best, bv = i, v
            if best is not None:
                used.add(best)
        found += len(used)
        total += len(g)
    return found, total


def direction_confusion(gt: dict, pred: dict, classes: Sequence[str], iou_thr: float = 0.5) -> Dict[str, Dict[str, int]]:
    """For every true-positive match (IoU >= iou_thr, same class) compare position(pred) vs position(GT)."""
    from .common import position

    labels = ["left", "center", "right"]
    cm = {a: {b: 0 for b in labels} for a in labels}
    cls_set = set(classes)
    for g_im, p_im in _pairs(gt, pred):
        w = g_im["width"]
        g = [b for b in g_im["boxes"] if b["cls"] in cls_set]
        by_cls = defaultdict(list)
        for b in p_im["boxes"]:
            if b["cls"] in cls_set:
                by_cls[b["cls"]].append(b)
        for c, plist in by_cls.items():
            gc = [b for b in g if b["cls"] == c]
            matches, _ = match_image(gc, plist, iou_thr, False)
            for pb, m in matches:
                if m is not None and m != -1:
                    cm[position(gc[m]["bbox"], w)][position(pb["bbox"], w)] += 1
    return cm
