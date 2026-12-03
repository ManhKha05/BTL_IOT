#!/usr/bin/env python3
"""Split, summarise and quality-check the HN-ChestCam YOLO dataset (stdlib only).

Sub-commands
------------
split      Group-aware train/val/test split. The unit is a *walk* (session x route):
           frames from one walk are near-duplicates and must never straddle splits.
           Walks are assigned by random search (``--trials``) to hit the target
           ratios while keeping every class's instance share per split close to
           the target (iterative stratification). ``--holdout-routes`` forces whole
           routes into test for a stricter "unseen street" evaluation.
stats      Per-split / per-class instance counts and metadata breakdowns (markdown).
agreement  Inter-annotator agreement on the double-annotated subset: box F1 at
           IoU>=0.5 (class-agnostic matching) and Cohen's kappa on the classes of
           matched boxes.
remap      Re-index label files exported by a tool that orders classes differently
           (e.g. Label Studio sorts names alphabetically).

Examples
--------
    python split_dataset.py split --images data/anon --labels data/labels \
        --metadata data/metadata.csv --out data/hn_chestcam_v1 --seed 2027
    python split_dataset.py stats --root data/hn_chestcam_v1 --metadata data/metadata.csv
    python split_dataset.py agreement --a data/double/annotator_A --b data/double/annotator_B
    python split_dataset.py remap --labels exported/labels --from-names labelstudio_classes.txt
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

CLASS_NAMES = [
    "person", "motorcycle", "car", "bicycle", "bus", "truck", "trash_bin", "traffic_cone",
    "planter", "road_barrier", "fence", "bollard", "utility_pole", "stairs", "steps", "door",
    "crosswalk", "traffic_light", "stop_sign", "chair", "bench", "dog", "cat", "other_obstacle",
]
SPLITS = ("train", "val", "test")
IMG_EXT = (".jpg", ".jpeg", ".png")


# ----------------------------------------------------------------------- helpers
def read_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            out.append((int(p[0]), *map(float, p[1:5])))
    return out


def read_metadata(path: str | None) -> dict[str, dict]:
    if not path:
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def walk_of(image_id: str, meta: dict) -> str:
    m = meta.get(image_id)
    if m and m.get("session_id") and m.get("route_id"):
        return f"{m['session_id']}_{m['route_id']}"
    parts = image_id.split("_")  # fallback: S01_R03_0007
    return "_".join(parts[:2]) if len(parts) >= 3 else image_id


def route_of(walk: str) -> str:
    return walk.split("_")[-1]


# ------------------------------------------------------------------------- split
def cmd_split(a: argparse.Namespace) -> None:
    images_dir, labels_dir, out = Path(a.images), Path(a.labels), Path(a.out)
    meta = read_metadata(a.metadata)
    ratios = dict(zip(SPLITS, a.ratios))
    if abs(sum(ratios.values()) - 1) > 1e-6:
        sys.exit("--ratios must sum to 1")

    images = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMG_EXT and "_review" not in p.parts)
    excluded = {k for k, m in meta.items() if m.get("exclusion_reason")}
    images = [p for p in images if p.stem not in excluded]
    if not images:
        sys.exit("no images found")

    walks: dict[str, list[Path]] = defaultdict(list)
    walk_cls: dict[str, Counter] = defaultdict(Counter)
    for p in images:
        w = walk_of(p.stem, meta)
        walks[w].append(p)
        walk_cls[w].update(c for c, *_ in read_labels(labels_dir / f"{p.stem}.txt"))

    forced = {w: "test" for w in walks if route_of(w) in set(a.holdout_routes)}
    free = sorted(w for w in walks if w not in forced)
    total_imgs = len(images)
    total_cls = Counter()
    for c in walk_cls.values():
        total_cls.update(c)

    def cost(assign: dict[str, str]) -> float:
        n = Counter()
        cls = {s: Counter() for s in SPLITS}
        for w, s in assign.items():
            n[s] += len(walks[w])
            cls[s].update(walk_cls[w])
        c = sum(abs(n[s] / total_imgs - ratios[s]) for s in SPLITS) * 3
        for k, tot in total_cls.items():
            if k == 23 or tot == 0:
                continue
            for s in SPLITS:
                c += abs(cls[s][k] / tot - ratios[s]) / len(total_cls)
            if cls["test"][k] == 0:
                c += 1.0  # every class must appear in test
        return c

    rng = random.Random(a.seed)
    best, best_cost = None, float("inf")
    for _ in range(a.trials):
        order = free[:]
        rng.shuffle(order)
        assign = dict(forced)
        # greedy fill toward target image counts, in random order
        filled = Counter()
        for w, s in forced.items():
            filled[s] += len(walks[w])
        for w in order:
            need = {s: ratios[s] * total_imgs - filled[s] for s in SPLITS}
            s = max(need, key=lambda k: need[k] + rng.random() * 1e-3)
            assign[w] = s
            filled[s] += len(walks[w])
        c = cost(assign)
        if c < best_cost:
            best, best_cost = assign, c

    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
    manifest = []
    for w, s in sorted(best.items()):
        for p in walks[w]:
            shutil.copy2(p, out / "images" / s / p.name)
            lab = labels_dir / f"{p.stem}.txt"
            dst = out / "labels" / s / f"{p.stem}.txt"
            if lab.exists():
                shutil.copy2(lab, dst)
            else:
                dst.write_text("")
            manifest.append({"image_id": p.stem, "walk": w, "split": s})
    with open(out / "split_manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["image_id", "walk", "split"])
        wr.writeheader()
        wr.writerows(manifest)
    (out / "split_config.json").write_text(json.dumps(
        {"seed": a.seed, "ratios": ratios, "trials": a.trials, "holdout_routes": a.holdout_routes,
         "cost": round(best_cost, 4), "excluded_images": sorted(excluded)}, indent=2))
    print(f"Split written to {out} (cost {best_cost:.3f})\n")
    print(stats_markdown(out, meta))


# ------------------------------------------------------------------------- stats
def stats_markdown(root: Path, meta: dict) -> str:
    rows, n_img, n_empty = defaultdict(Counter), Counter(), Counter()
    meta_break = defaultdict(lambda: defaultdict(Counter))
    for s in SPLITS:
        for lab in sorted((root / "labels" / s).glob("*.txt")):
            labels = read_labels(lab)
            n_img[s] += 1
            n_empty[s] += not labels
            rows[s].update(c for c, *_ in labels)
            m = meta.get(lab.stem, {})
            for key in ("route_id", "time_slot", "lighting", "gait"):
                meta_break[key][m.get(key, "?") or "?"][s] += 1
    lines = ["| Class | " + " | ".join(SPLITS) + " | total |", "|---|" + "---|" * (len(SPLITS) + 1)]
    for k, name in enumerate(CLASS_NAMES):
        vals = [rows[s][k] for s in SPLITS]
        flag = " ⚠" if rows["test"][k] < 30 and k != 23 else ""
        lines.append(f"| {k} {name}{flag} | " + " | ".join(map(str, vals)) + f" | {sum(vals)} |")
    lines.append("| **images** | " + " | ".join(str(n_img[s]) for s in SPLITS) + f" | {sum(n_img.values())} |")
    lines.append("| images w/o objects | " + " | ".join(str(n_empty[s]) for s in SPLITS) + " | |")
    lines.append("\n⚠ = fewer than 30 test instances (collection_protocol.md §2.5).")
    if meta:
        for key, table in meta_break.items():
            lines.append(f"\n**{key}**\n\n| value | " + " | ".join(SPLITS) + " |\n|---|" + "---|" * len(SPLITS))
            for v, c in sorted(table.items()):
                lines.append(f"| {v} | " + " | ".join(str(c[s]) for s in SPLITS) + " |")
    return "\n".join(lines)


def cmd_stats(a: argparse.Namespace) -> None:
    md = stats_markdown(Path(a.root), read_metadata(a.metadata))
    print(md)
    if a.save:
        Path(a.save).write_text(md, encoding="utf-8")


# --------------------------------------------------------------------- agreement
def iou(b1, b2) -> float:
    ax1, ay1, ax2, ay2 = b1[1] - b1[3] / 2, b1[2] - b1[4] / 2, b1[1] + b1[3] / 2, b1[2] + b1[4] / 2
    bx1, by1, bx2, by2 = b2[1] - b2[3] / 2, b2[2] - b2[4] / 2, b2[1] + b2[3] / 2, b2[2] + b2[4] / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = b1[3] * b1[4] + b2[3] * b2[4] - inter
    return inter / union if union > 0 else 0.0


def cohen_kappa(pairs: list[tuple[int, int]]) -> float:
    if not pairs:
        return float("nan")
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def cmd_agreement(a: argparse.Namespace) -> None:
    da, db = Path(a.a), Path(a.b)
    ids = sorted({p.stem for p in da.glob("*.txt")} & {p.stem for p in db.glob("*.txt")})
    tp = fa = fb = 0
    pairs, same_cls = [], 0
    for i in ids:
        la, lb = read_labels(da / f"{i}.txt"), read_labels(db / f"{i}.txt")
        cand = sorted(((iou(x, y), xi, yi) for xi, x in enumerate(la) for yi, y in enumerate(lb)), reverse=True)
        used_a, used_b = set(), set()
        for v, xi, yi in cand:
            if v < a.iou:
                break
            if xi in used_a or yi in used_b:
                continue
            used_a.add(xi)
            used_b.add(yi)
            pairs.append((la[xi][0], lb[yi][0]))
        tp += len(used_a)
        fa += len(la) - len(used_a)
        fb += len(lb) - len(used_b)
    same_cls = sum(x == y for x, y in pairs)
    f1 = 2 * tp / (2 * tp + fa + fb) if tp + fa + fb else float("nan")
    print(f"images compared         : {len(ids)}")
    print(f"matched boxes (IoU>={a.iou}): {tp}  | only A: {fa} | only B: {fb}")
    print(f"box F1 (class-agnostic) : {f1:.3f}   (target >= 0.85)")
    print(f"class agreement matched : {same_cls}/{len(pairs)} = {same_cls / max(len(pairs), 1):.3f}")
    print(f"Cohen's kappa (class)   : {cohen_kappa(pairs):.3f}   (target >= 0.80)")


# ------------------------------------------------------------------------- remap
def cmd_remap(a: argparse.Namespace) -> None:
    names = [n.strip() for n in Path(a.from_names).read_text(encoding="utf-8").splitlines() if n.strip()]
    mapping = {}
    for i, n in enumerate(names):
        key = n.replace(" ", "_")
        if key not in CLASS_NAMES:
            sys.exit(f"unknown class name in {a.from_names}: {n!r}")
        mapping[i] = CLASS_NAMES.index(key)
    for lab in Path(a.labels).glob("*.txt"):
        rows = [l.split() for l in lab.read_text().splitlines() if l.strip()]
        lab.write_text("".join(f"{mapping[int(r[0])]} {' '.join(r[1:])}\n" for r in rows))
    print(f"remapped {len(list(Path(a.labels).glob('*.txt')))} files with {mapping}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--images", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--metadata")
    s.add_argument("--out", required=True)
    s.add_argument("--ratios", type=float, nargs=3, default=[0.6, 0.15, 0.25], metavar=("TRAIN", "VAL", "TEST"))
    s.add_argument("--holdout-routes", nargs="*", default=[], help="route ids forced into test, e.g. R08")
    s.add_argument("--trials", type=int, default=2000)
    s.add_argument("--seed", type=int, default=2027)
    s.set_defaults(fn=cmd_split)
    t = sub.add_parser("stats")
    t.add_argument("--root", required=True)
    t.add_argument("--metadata")
    t.add_argument("--save")
    t.set_defaults(fn=cmd_stats)
    g = sub.add_parser("agreement")
    g.add_argument("--a", required=True)
    g.add_argument("--b", required=True)
    g.add_argument("--iou", type=float, default=0.5)
    g.set_defaults(fn=cmd_agreement)
    r = sub.add_parser("remap")
    r.add_argument("--labels", required=True)
    r.add_argument("--from-names", required=True, help="text file: class names in the exporter's id order")
    r.set_defaults(fn=cmd_remap)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
