"""Evaluate one or more prediction files against gt.json and write Markdown + JSON tables.

Reported (all matching at IoU = 0.50 unless stated, class-aware, greedy by confidence):
  * mAP@0.5 and mAP@0.5:0.95 (COCO 101-point AP, from raw low-threshold predictions)
      - over all canonical classes that have GT in the set
      - over the COCO-shared subset (fair comparison with closed-set YOLOv8n)
  * P / R / F1 per class and per group at the deployed operating point (production thresholds)
  * class-agnostic recall ("an obstacle box was found, whatever its label")
  * direction accuracy: left/center/right of the predicted box vs. of the matched GT box (TP only)
  * median / p90 inference latency stored by predict.py

Example:
  python -m eval.detection.evaluate --gt eval/data/bench144/gt.json \
      --pred eval/runs/pred_yw_s.json eval/runs/pred_yw_m.json eval/runs/pred_v8n.json \
      --out eval/runs/report_bench144
"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
from typing import Dict, List

from .common import (POS_LEFT_MAX, POS_RIGHT_MIN, class_aware_nms, group_of, load_json, load_mapping,
                     position, save_json)
from .metrics import (ap_table, class_agnostic_recall, counts_at_operating_point, match_image, nanmean, prf)
from .production_policy import apply_operating_point


def _fmt(x, pct=True, nd=1):
    if x != x:
        return "—"
    return f"{100 * x:.{nd}f}" if pct else f"{x:.{nd}f}"


def _canonical_nms(pred: dict) -> dict:
    return {**pred, "images": [{**im, "boxes": class_aware_nms(im["boxes"], 0.5)} for im in pred["images"]]}


def direction_records(gt: dict, pred: dict, classes: List[str], iou_thr: float = 0.5):
    """(gt_pos, pred_pos, gt_cx/W) for every TP match."""
    pmap = {im["file"]: im for im in pred["images"]}
    rec = []
    for g_im in gt["images"]:
        p_im = pmap[g_im["file"]]
        w = g_im["width"]
        for c in classes:
            gc = [b for b in g_im["boxes"] if b["cls"] == c]
            pc = [b for b in p_im["boxes"] if b["cls"] == c]
            if not gc or not pc:
                continue
            matches, _ = match_image(gc, pc, iou_thr, False)
            for pb, m in matches:
                if m is not None and m != -1:
                    g = gc[m]["bbox"]
                    rec.append((position(g, w), position(pb["bbox"], w), (g[0] + g[2]) / 2 / w))
    return rec


def evaluate_one(gt: dict, pred_raw: dict, mapping: dict, op: str, use_ignore: bool) -> dict:
    classes = mapping["canonical_classes"]
    gt_counts = {c: sum(1 for im in gt["images"] for b in im["boxes"] if b["cls"] == c) for c in classes}
    present = [c for c in classes if gt_counts[c] > 0]
    predictable = set(pred_raw.get("predictable_classes", classes))

    raw = _canonical_nms(pred_raw)
    aps = ap_table(gt, raw, present, use_ignore)

    if op == "production":
        opp = apply_operating_point(pred_raw, "production")
    else:
        opp = apply_operating_point(pred_raw, "global", float(op.split(":")[1]))
    cnt = counts_at_operating_point(gt, opp, present, 0.5, use_ignore)

    g_of = group_of(mapping)
    groups = {}
    for g, cls in mapping["groups"].items():
        cls = [c for c in cls if c in present]
        tp = sum(cnt[c]["tp"] for c in cls); fp = sum(cnt[c]["fp"] for c in cls); fn = sum(cnt[c]["fn"] for c in cls)
        p, r, f = prf(tp, fp, fn)
        groups[g] = {"classes": cls, "n_gt": sum(gt_counts[c] for c in cls), "tp": tp, "fp": fp, "fn": fn,
                     "P": p, "R": r, "F1": f,
                     "mAP50": nanmean(aps[c]["AP50"] for c in cls),
                     "mAP50_95": nanmean(aps[c]["AP50_95"] for c in cls)}
    tp = sum(v["tp"] for v in cnt.values()); fp = sum(v["fp"] for v in cnt.values()); fn = sum(v["fn"] for v in cnt.values())
    P, R, F = prf(tp, fp, fn)
    shared = [c for c in mapping["coco_shared_subset"] if c in present]
    found, total = class_agnostic_recall(gt, opp, present)
    drec = direction_records(gt, opp, present)
    dir_acc = sum(1 for a, b, _ in drec if a == b) / len(drec) if drec else float("nan")
    margin = 0.05
    far = [(a, b) for a, b, cx in drec if abs(cx - POS_LEFT_MAX) >= margin and abs(cx - POS_RIGHT_MIN) >= margin]
    cm = {a: {b: 0 for b in ("left", "center", "right")} for a in ("left", "center", "right")}
    for a, b, _ in drec:
        cm[a][b] += 1
    lat = sorted(im.get("infer_ms", float("nan")) for im in pred_raw["images"])
    return {
        "model": pred_raw.get("model", "?"), "operating_point": opp["operating_point"],
        "n_images": len(gt["images"]), "n_gt": sum(gt_counts.values()),
        "mAP50_all": nanmean(aps[c]["AP50"] for c in present),
        "mAP50_95_all": nanmean(aps[c]["AP50_95"] for c in present),
        "mAP50_predictable": nanmean(aps[c]["AP50"] for c in present if c in predictable),
        "mAP50_shared": nanmean(aps[c]["AP50"] for c in shared),
        "mAP50_95_shared": nanmean(aps[c]["AP50_95"] for c in shared),
        "P": P, "R": R, "F1": F, "tp": tp, "fp": fp, "fn": fn,
        "agnostic_recall": found / total if total else float("nan"),
        "direction": {"n": len(drec), "acc": dir_acc, "confusion": cm,
                      "n_far_from_boundary": len(far),
                      "acc_far_from_boundary": (sum(1 for a, b in far if a == b) / len(far)) if far else float("nan"),
                      "boundary_margin": margin},
        "latency_ms": {"median": median(lat) if lat else float("nan"),
                       "p90": lat[int(0.9 * (len(lat) - 1))] if lat else float("nan"),
                       "device": pred_raw.get("device"), "imgsz": pred_raw.get("imgsz")},
        "groups": groups,
        "classes": {c: {"n_gt": gt_counts[c], **aps[c], **cnt[c],
                        **dict(zip(("P", "R", "F1"), prf(cnt[c]["tp"], cnt[c]["fp"], cnt[c]["fn"]))),
                        "predictable": c in predictable, "group": g_of[c]} for c in present},
        "classes_without_gt": [c for c in classes if gt_counts[c] == 0],
    }


def to_markdown(results: List[dict], mapping: dict) -> str:
    L = ["# Detector evaluation", "",
         f"Images: {results[0]['n_images']}, mapped GT instances: {results[0]['n_gt']}. "
         "Matching: class-aware greedy, IoU ≥ 0.50; AP = COCO 101-point; mAP@0.5:0.95 averages IoU 0.50:0.05:0.95. "
         "P/R/F1 at the deployed operating point (production thresholds). Values in %.", ""]
    if results[0]["classes_without_gt"]:
        L.append("Classes with no GT in this set (excluded from means): " + ", ".join(results[0]["classes_without_gt"]))
        L.append("")
    L += ["## Overall", "",
          "| Model | mAP@0.5 (all) | mAP@0.5:0.95 (all) | mAP@0.5 (COCO-shared) | mAP@0.5:0.95 (COCO-shared) | P | R | F1 | Class-agnostic R | Latency median / p90 (ms) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lat = r["latency_ms"]
        L.append(f"| {r['model']} | {_fmt(r['mAP50_all'])} | {_fmt(r['mAP50_95_all'])} | {_fmt(r['mAP50_shared'])} | "
                 f"{_fmt(r['mAP50_95_shared'])} | {_fmt(r['P'])} | {_fmt(r['R'])} | {_fmt(r['F1'])} | "
                 f"{_fmt(r['agnostic_recall'])} | {_fmt(lat['median'], False)} / {_fmt(lat['p90'], False)} ({lat['device']}, {lat['imgsz']}) |")
    L += ["", "## Per group (IoU 0.5)", "", "| Model | Group | #GT | mAP@0.5 | mAP@0.5:0.95 | P | R | F1 |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        for g, v in r["groups"].items():
            L.append(f"| {r['model']} | {g} | {v['n_gt']} | {_fmt(v['mAP50'])} | {_fmt(v['mAP50_95'])} | "
                     f"{_fmt(v['P'])} | {_fmt(v['R'])} | {_fmt(v['F1'])} |")
    L += ["", "## Per class", "", "| Model | Class | Group | #GT | AP@0.5 | AP@0.5:0.95 | P | R | F1 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for c, v in r["classes"].items():
            star = "" if v["predictable"] else " (n/a for model)"
            L.append(f"| {r['model']} | {c}{star} | {v['group']} | {v['n_gt']} | {_fmt(v['AP50'])} | {_fmt(v['AP50_95'])} | "
                     f"{_fmt(v['P'])} | {_fmt(v['R'])} | {_fmt(v['F1'])} |")
    L += ["", "## Direction accuracy (TP matches, IoU ≥ 0.5; zones left < 0.33W ≤ center ≤ 0.67W < right)", "",
          "| Model | n TP | Accuracy | n (GT centre ≥ 5% W from a zone boundary) | Accuracy (far from boundary) |", "|---|---|---|---|---|"]
    for r in results:
        d = r["direction"]
        L.append(f"| {r['model']} | {d['n']} | {_fmt(d['acc'])} | {d['n_far_from_boundary']} | {_fmt(d['acc_far_from_boundary'])} |")
    for r in results:
        cm = r["direction"]["confusion"]
        L += ["", f"Confusion ({r['model']}; rows = GT zone, cols = predicted zone):", "",
              "| GT \\ Pred | left | center | right |", "|---|---|---|---|"]
        for a in ("left", "center", "right"):
            L.append(f"| {a} | {cm[a]['left']} | {cm[a]['center']} | {cm[a]['right']} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--pred", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True, help="output prefix: writes <out>.md and <out>.json")
    ap.add_argument("--op", default="production", help="'production' or 'global:<conf>'")
    ap.add_argument("--ignore-unmapped", action="store_true",
                    help="predictions on unmapped GT boxes (IoU>=0.5) are neither TP nor FP")
    ap.add_argument("--mapping", type=Path, default=None)
    args = ap.parse_args(argv)
    mapping = load_mapping(args.mapping)
    gt = load_json(args.gt)
    results = [evaluate_one(gt, load_json(p), mapping, args.op, args.ignore_unmapped) for p in args.pred]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.md").write_text(to_markdown(results, mapping), encoding="utf-8")
    save_json({"gt": str(args.gt), "op": args.op, "ignore_unmapped": args.ignore_unmapped, "results": results}, f"{args.out}.json")
    print(f"wrote {args.out}.md / .json")


if __name__ == "__main__":
    main()
