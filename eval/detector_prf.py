"""Precision / recall / F1 per class group for the object detector (paper Table VI).

Inputs (UTF-8 CSV, header required, boxes in pixels, x1<x2, y1<y2)::

    ground truth : image_id,class,x1,y1,x2,y2
    predictions  : image_id,class,score,x1,y1,x2,y2

Class names are lower-cased, mapped through ``synonyms`` and then to a group
with ``eval/config/class_groups.json``. Classes outside the mapping are
ignored on both sides (reported in the JSON as ``unmapped``).

Matching, per image: predictions with ``score >= threshold`` (``--score-thr``
or a per-class value from ``--class-thr``) are sorted by score and greedily
matched to the unmatched ground-truth box with highest IoU >= ``--iou``
(default 0.5), VOC-style. ``--match-level group`` (default) lets a prediction
match any GT box of the same *group* (synonym boxes such as stairs/steps are
then interchangeable); ``class`` requires the canonical class to match.

Per group: TP, FP, FN pooled over all images; P = TP/(TP+FP), R = TP/(TP+FN),
F1 = 2PR/(P+R); ``N`` = number of GT instances. Macro-average = unweighted
mean of the per-group P, R and F1 (as in the paper's footnote).
95 % CIs: Wilson for P and R; image-level percentile bootstrap for F1 and for
the macro values (``--n-boot``, ``--seed``).

Usage::

    python eval/detector_prf.py data/detection/gt.csv data/detection/pred.csv \\
        --out eval/results/detector
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from stats_ci import wilson_ci

DEFAULT_GROUPS = Path(__file__).with_name("config") / "class_groups.json"
PAPER_THRESHOLDS = {"stairs": 0.07, "staircase": 0.07, "steps": 0.08, "stop sign": 0.50}


def load_groups(path: str | Path = DEFAULT_GROUPS) -> tuple[dict, dict, list[str]]:
    """Return (class -> group, synonym -> canonical, ordered group names)."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    cls2grp = {c.lower(): g for g, cs in cfg["groups"].items() for c in cs}
    syn = {k.lower(): v.lower() for k, v in cfg.get("synonyms", {}).items()}
    return cls2grp, syn, list(cfg["groups"])


def iou(a: tuple, b: tuple) -> float:
    """IoU of two (x1, y1, x2, y2) boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_image(gts: list[dict], preds: list[dict], iou_thr: float, level: str) -> dict:
    """Greedy score-ordered matching for one image. Returns {group: [tp, fp, fn]}."""
    key = "group" if level == "group" else "cls"
    counts: dict = defaultdict(lambda: [0, 0, 0])
    used = [False] * len(gts)
    for p in sorted(preds, key=lambda d: -d["score"]):
        best, best_j = iou_thr, -1
        for j, g in enumerate(gts):
            if used[j] or g[key] != p[key]:
                continue
            o = iou(p["box"], g["box"])
            if o >= best:
                best, best_j = o, j
        if best_j >= 0:
            used[best_j] = True
            counts[gts[best_j]["group"]][0] += 1
        else:
            counts[p["group"]][1] += 1
    for j, g in enumerate(gts):
        if not used[j]:
            counts[g["group"]][2] += 1
    return counts


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision, recall, F1 (0 when undefined)."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _read(path: str, with_score: bool, cls2grp: dict, syn: dict, unmapped: set) -> dict:
    by_img: dict = defaultdict(list)
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            raw = row["class"].strip().lower()
            cls = syn.get(raw, raw)
            grp = cls2grp.get(cls) or cls2grp.get(raw)
            if grp is None:
                unmapped.add(raw)
                continue
            by_img[row["image_id"]].append({
                "cls": cls, "raw": raw, "group": grp,
                "score": float(row["score"]) if with_score else 1.0,
                "box": tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2"))})
    return by_img


def evaluate(gt_by_img: dict, pred_by_img: dict, groups: list[str], iou_thr: float = 0.5,
             level: str = "group", score_thr: float = 0.0, class_thr: dict | None = None,
             n_boot: int = 2000, seed: int = 0) -> list[dict]:
    """Compute per-group and macro P/R/F1 with 95 % CIs. Returns summary rows."""
    class_thr = class_thr or {}
    images = sorted(set(gt_by_img) | set(pred_by_img))
    per_img = {}
    for im in images:
        preds = [p for p in pred_by_img.get(im, [])
                 if p["score"] >= class_thr.get(p["raw"], class_thr.get(p["cls"], score_thr))]
        per_img[im] = match_image(gt_by_img.get(im, []), preds, iou_thr, level)

    def pooled(ims):
        tot = {g: [0, 0, 0] for g in groups}
        for im in ims:
            for g, c in per_img[im].items():
                for i in range(3):
                    tot[g][i] += c[i]
        return tot

    def macro(tot):
        vals = [prf(*tot[g]) for g in groups]
        return tuple(sum(v[i] for v in vals) / len(vals) for i in range(3))

    tot = pooled(images)
    rng = random.Random(seed)
    boot_f1 = {g: [] for g in groups}
    boot_macro = []
    for _ in range(n_boot):
        sample = [images[rng.randrange(len(images))] for _ in images]
        t = pooled(sample)
        for g in groups:
            boot_f1[g].append(prf(*t[g])[2])
        boot_macro.append(macro(t))

    def pct(xs, q):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]

    rows = []
    for g in groups:
        tp, fp, fn = tot[g]
        p, r, f = prf(tp, fp, fn)
        rows.append({"group": g, "N_gt": tp + fn, "TP": tp, "FP": fp, "FN": fn,
                     "precision": p, "p_ci95_low": wilson_ci(tp, tp + fp)[0], "p_ci95_high": wilson_ci(tp, tp + fp)[1],
                     "recall": r, "r_ci95_low": wilson_ci(tp, tp + fn)[0], "r_ci95_high": wilson_ci(tp, tp + fn)[1],
                     "f1": f, "f1_ci95_low": pct(boot_f1[g], 0.025), "f1_ci95_high": pct(boot_f1[g], 0.975)})
    mp, mr, mf = macro(tot)
    rows.append({"group": "macro_average", "N_gt": sum(r["N_gt"] for r in rows),
                 "TP": sum(r["TP"] for r in rows), "FP": sum(r["FP"] for r in rows), "FN": sum(r["FN"] for r in rows),
                 "precision": mp, "p_ci95_low": pct([m[0] for m in boot_macro], 0.025),
                 "p_ci95_high": pct([m[0] for m in boot_macro], 0.975),
                 "recall": mr, "r_ci95_low": pct([m[1] for m in boot_macro], 0.025),
                 "r_ci95_high": pct([m[1] for m in boot_macro], 0.975),
                 "f1": mf, "f1_ci95_low": pct([m[2] for m in boot_macro], 0.025),
                 "f1_ci95_high": pct([m[2] for m in boot_macro], 0.975)})
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gt_csv")
    ap.add_argument("pred_csv")
    ap.add_argument("--groups", default=str(DEFAULT_GROUPS), help="class-group mapping JSON")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--match-level", choices=["group", "class"], default="group")
    ap.add_argument("--score-thr", type=float, default=0.0,
                    help="global score threshold (0 = predictions already filtered by the server)")
    ap.add_argument("--class-thr", default=None,
                    help="JSON file {class: threshold}, or 'paper' for 0.07/0.08 stairs/steps, 0.50 stop sign")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="eval/results/detector")
    a = ap.parse_args(argv)

    cls2grp, syn, groups = load_groups(a.groups)
    unmapped: set = set()
    gt = _read(a.gt_csv, False, cls2grp, syn, unmapped)
    pred = _read(a.pred_csv, True, cls2grp, syn, unmapped)
    class_thr = PAPER_THRESHOLDS if a.class_thr == "paper" else (
        json.loads(Path(a.class_thr).read_text(encoding="utf-8")) if a.class_thr else {})
    rows = evaluate(gt, pred, groups, a.iou, a.match_level, a.score_thr, class_thr, a.n_boot, a.seed)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_name(out.name + "_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out.with_suffix(".json").write_text(json.dumps(
        {"params": vars(a), "n_images": len(set(gt) | set(pred)), "unmapped_classes": sorted(unmapped),
         "summary": rows}, indent=2), encoding="utf-8")

    print(f"{'group':<22} {'N':>4} {'P%':>6} {'95% CI':>15} {'R%':>6} {'95% CI':>15} {'F1%':>6} {'95% CI':>15}")
    for r in rows:
        print(f"{r['group']:<22} {r['N_gt']:>4} {100*r['precision']:6.1f} [{100*r['p_ci95_low']:5.1f},{100*r['p_ci95_high']:5.1f}]"
              f" {100*r['recall']:6.1f} [{100*r['r_ci95_low']:5.1f},{100*r['r_ci95_high']:5.1f}]"
              f" {100*r['f1']:6.1f} [{100*r['f1_ci95_low']:5.1f},{100*r['f1_ci95_high']:5.1f}]")
    if unmapped:
        print(f"ignored unmapped classes: {sorted(unmapped)}")


if __name__ == "__main__":
    main()
