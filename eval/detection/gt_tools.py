"""Build the unified ground-truth file (gt.json) for detector evaluation.

Subcommands
  from-yolo   YOLO-txt dataset (e.g. ROD-Dataset test split)  -> gt.json
  from-coco   COCO instances json (e.g. COCO val2017)          -> gt.json
  sample      deterministic subset (fixed seed) of a gt.json, e.g. 120 ROD + 24 COCO images,
              keeping only images that contain >= 1 mapped class; also copies the images.
  merge       concatenate several gt.json (file paths are prefixed by source to stay unique)
  stats       instances per canonical class / group + the class-mapping table (Markdown)

Examples (run from repo root):
  python -m eval.detection.gt_tools from-yolo --root D:/data/ROD/test --names D:/data/ROD/data.yaml --source rod --out eval/data/rod_test_gt.json
  python -m eval.detection.gt_tools from-coco --ann D:/coco/annotations/instances_val2017.json --images D:/coco/val2017 --source coco --out eval/data/coco_val_gt.json
  python -m eval.detection.gt_tools sample --gt eval/data/rod_test_gt.json --n 120 --seed 2026 --copy-to eval/data/bench144/images --out eval/data/rod120.json
  python -m eval.detection.gt_tools merge eval/data/rod120.json eval/data/coco24.json --out eval/data/bench144/gt.json
  python -m eval.detection.gt_tools stats --gt eval/data/bench144/gt.json
"""
from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from .common import group_of, image_size, load_json, load_mapping, save_json

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _read_names(path: Path) -> List[str]:
    """Class names from a YOLO data.yaml (names: list or {id: name}) or a plain text file (one per line)."""
    text = Path(path).read_text(encoding="utf-8")
    if path.suffix.lower() not in (".yaml", ".yml"):
        return [l.strip() for l in text.splitlines() if l.strip()]
    try:
        import yaml  # PyYAML is in server/requirements.txt
        names = yaml.safe_load(text)["names"]
    except ImportError:
        names = _mini_yaml_names(text)
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=int)]
    return list(names)


def _mini_yaml_names(text: str):
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if l.strip().startswith("names:"):
            rest = l.split(":", 1)[1].strip()
            if rest.startswith("["):
                return [s.strip().strip("'\"") for s in rest.strip("[]").split(",")]
            out = {}
            for m in lines[i + 1:]:
                if not m.startswith((" ", "\t", "-")):
                    break
                s = m.strip()
                if s.startswith("-"):
                    out[len(out)] = s[1:].strip().strip("'\"")
                elif ":" in s:
                    k, v = s.split(":", 1)
                    out[int(k)] = v.strip().strip("'\"")
            return out
    raise ValueError("no 'names:' in yaml")


def _alias(mapping: dict, source: str, name: str) -> Optional[str]:
    table = mapping["gt_aliases"].get(source, {})
    if name in table:
        return table[name]
    low = {k.lower(): v for k, v in table.items()}
    if name.lower() in low:
        return low[name.lower()]
    print(f"[warn] {source}: label '{name}' not in class_mapping.json -> treated as unmapped")
    return None


def from_yolo(root: Path, names_path: Path, source: str, mapping: dict) -> dict:
    names = _read_names(names_path)
    img_dir = root / "images" if (root / "images").is_dir() else root
    lbl_dir = root / "labels" if (root / "labels").is_dir() else root
    images = []
    for img in sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT):
        w, h = image_size(img)
        lbl = lbl_dir / img.relative_to(img_dir).with_suffix(".txt")
        boxes = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                cid = int(float(parts[0]))
                xc, yc, bw, bh = (float(x) for x in parts[1:5])
                orig = names[cid]
                boxes.append({"cls": _alias(mapping, source, orig), "orig": orig,
                              "bbox": [round((xc - bw / 2) * w, 1), round((yc - bh / 2) * h, 1),
                                       round((xc + bw / 2) * w, 1), round((yc + bh / 2) * h, 1)]})
        images.append({"file": f"{source}/{img.relative_to(img_dir).as_posix()}", "src_path": str(img),
                       "width": w, "height": h, "source": source, "boxes": boxes})
    return {"images": images}


def from_coco(ann: Path, img_root: Path, source: str, mapping: dict, keep_crowd: bool = False) -> dict:
    data = load_json(ann)
    cats = {c["id"]: c["name"] for c in data["categories"]}
    by_img: Dict[int, list] = {}
    for a in data["annotations"]:
        if a.get("iscrowd") and not keep_crowd:
            # crowd regions -> ignore regions (cls None) so they never create FPs when --ignore-unmapped
            by_img.setdefault(a["image_id"], []).append(
                {"cls": None, "orig": cats[a["category_id"]] + " (crowd)", "bbox": _xywh(a["bbox"])})
            continue
        orig = cats[a["category_id"]]
        by_img.setdefault(a["image_id"], []).append(
            {"cls": _alias(mapping, source, orig) if orig in mapping["gt_aliases"].get(source, {}) else None,
             "orig": orig, "bbox": _xywh(a["bbox"])})
    images = []
    for im in sorted(data["images"], key=lambda x: x["file_name"]):
        images.append({"file": f"{source}/{im['file_name']}", "src_path": str(img_root / im["file_name"]),
                       "width": im["width"], "height": im["height"], "source": source,
                       "boxes": by_img.get(im["id"], [])})
    return {"images": images}


def _xywh(b):
    return [round(b[0], 1), round(b[1], 1), round(b[0] + b[2], 1), round(b[1] + b[3], 1)]


def sample(gt: dict, n: int, seed: int, min_mapped: int = 1, classes: Optional[List[str]] = None) -> dict:
    """Deterministic subset: images with >= min_mapped boxes of the given canonical classes.
    Greedy class-balancing: images are visited in seeded random order, preferring images that contain
    the currently rarest class, so small hazard classes (stairs, cones ...) are not crowded out by cars/persons."""
    cls_ok = set(classes) if classes else None
    pool = [im for im in gt["images"]
            if sum(1 for b in im["boxes"] if b["cls"] and (cls_ok is None or b["cls"] in cls_ok)) >= min_mapped]
    rng = random.Random(seed)
    rng.shuffle(pool)
    chosen, counts = [], Counter()
    while pool and len(chosen) < n:
        def rarity(im):
            cs = {b["cls"] for b in im["boxes"] if b["cls"]}
            return min(counts[c] for c in cs)
        best = min(range(len(pool)), key=lambda i: (rarity(pool[i]), i))
        im = pool.pop(best)
        chosen.append(im)
        counts.update(b["cls"] for b in im["boxes"] if b["cls"])
    if len(chosen) < n:
        print(f"[warn] only {len(chosen)} eligible images (< {n})")
    return {"images": sorted(chosen, key=lambda x: x["file"]), "sampling": {"n": n, "seed": seed, "min_mapped": min_mapped}}


def copy_images(gt: dict, dest: Path) -> None:
    for im in gt["images"]:
        target = dest / im["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(im["src_path"], target)
        im["src_path"] = str(target)


def stats_markdown(gt: dict, mapping: dict) -> str:
    g_of = group_of(mapping)
    cnt = Counter(b["cls"] for im in gt["images"] for b in im["boxes"])
    unm = Counter(b["orig"] for im in gt["images"] for b in im["boxes"] if b["cls"] is None)
    src = Counter(im["source"] for im in gt["images"])
    lines = [f"Images: {len(gt['images'])} ({', '.join(f'{k}={v}' for k, v in sorted(src.items()))}); "
             f"mapped instances: {sum(v for k, v in cnt.items() if k)}; unmapped: {sum(unm.values())}", "",
             "| Group | Class | #GT |", "|---|---|---|"]
    for c in mapping["canonical_classes"]:
        lines.append(f"| {g_of[c]} | {c} | {cnt.get(c, 0)} |")
    if unm:
        lines += ["", "Unmapped GT labels: " + ", ".join(f"{k} ({v})" for k, v in unm.most_common())]
    lines += ["", "| Dataset | Original label | Canonical class |", "|---|---|---|"]
    for ds, table in mapping["gt_aliases"].items():
        for k, v in table.items():
            lines.append(f"| {ds} | {k} | {v or '— (unmapped)'} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mapping", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("from-yolo"); a.add_argument("--root", type=Path, required=True)
    a.add_argument("--names", type=Path, required=True); a.add_argument("--source", default="rod")
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("from-coco"); b.add_argument("--ann", type=Path, required=True)
    b.add_argument("--images", type=Path, required=True); b.add_argument("--source", default="coco")
    b.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("sample"); s.add_argument("--gt", type=Path, required=True)
    s.add_argument("--n", type=int, required=True); s.add_argument("--seed", type=int, default=2026)
    s.add_argument("--min-mapped", type=int, default=1)
    s.add_argument("--classes", nargs="*", default=None, help="restrict eligibility to these canonical classes")
    s.add_argument("--copy-to", type=Path, default=None); s.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("merge"); m.add_argument("inputs", nargs="+", type=Path); m.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("stats"); t.add_argument("--gt", type=Path, required=True)
    args = ap.parse_args(argv)
    mapping = load_mapping(args.mapping)

    if args.cmd == "from-yolo":
        save_json(from_yolo(args.root, args.names, args.source, mapping), args.out)
    elif args.cmd == "from-coco":
        save_json(from_coco(args.ann, args.images, args.source, mapping), args.out)
    elif args.cmd == "sample":
        sub_gt = sample(load_json(args.gt), args.n, args.seed, args.min_mapped, args.classes)
        if args.copy_to:
            copy_images(sub_gt, args.copy_to)
        save_json(sub_gt, args.out)
    elif args.cmd == "merge":
        imgs = []
        for p in args.inputs:
            imgs += load_json(p)["images"]
        files = [im["file"] for im in imgs]
        if len(files) != len(set(files)):
            raise SystemExit("duplicate image entries across inputs")
        save_json({"images": imgs, "merged_from": [str(p) for p in args.inputs]}, args.out)
    elif args.cmd == "stats":
        print(stats_markdown(load_json(args.gt), mapping))
        return
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
