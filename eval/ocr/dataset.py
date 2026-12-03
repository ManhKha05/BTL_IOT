"""
Tập đánh giá biển hiệu từ VinText (Nguyen et al., CVPR 2021) và ground truth theo tầng cỡ chữ.

VinText gốc (vietnamese/): labels/gt_<id>.txt, mỗi dòng "x1,y1,x2,y2,x3,y3,x4,y4,TRANSCRIPT" (một từ),
"###" = chữ không đọc được. Ảnh test: test_image/ (im1201–im1500), unseen_test_images/ (im1501–im2000).
Điều khoản VinText: chỉ dùng cho nghiên cứu, không phân phối lại → ảnh KHÔNG đưa vào repo, chỉ lưu danh sách id.

Ground truth theo tầng được suy ra từ khung chữ thật của VinText bằng CHÍNH các hàm bố cục của server
(gom dòng, xếp mức 75% / 25% so với dòng cao nhất, thứ tự đọc), nên "nội dung chính" có định nghĩa khách quan,
tái lập được và khớp đúng quy tắc mà pipeline cố gắng thực hiện.
"""
from __future__ import annotations

import os
import random
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "server"))

from app.services.ocr_service import (  # noqa: E402
    TIER_DETAIL, TIER_MAIN, TIER_SUB, OCRFragment, assign_tiers, group_fragments_into_lines,
    group_lines_into_blocks, order_blocks,
)

DEFAULT_ROOT = Path(os.getenv("VINTEXT_ROOT", "F:/chiennt/datasets/vintext/vietnamese"))
SPLIT_DIR = Path(__file__).with_name("splits")
IGNORE = "###"


@dataclass
class GTWord:
    text: str
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class Sample:
    image_id: str
    path: Path
    words: List[GTWord]
    ignored: int = 0
    # Chuỗi tham chiếu theo thứ tự đọc (dòng nối bằng '\n')
    gt_all: str = ""
    gt_by_tier: Dict[str, str] = field(default_factory=dict)


def _image_path(root: Path, num: int) -> Optional[Path]:
    for sub in ("test_image", "unseen_test_images", "train_images"):
        p = root / sub / f"im{num:04d}.jpg"
        if p.exists():
            return p
    return None


def read_labels(root: Path, num: int) -> (List[GTWord], int):
    path = root / "labels" / f"gt_{num}.txt"
    words, ignored = [], 0
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        parts = raw.strip().split(",", 8)
        if len(parts) < 9:
            continue
        try:
            pts = [int(float(v)) for v in parts[:8]]
        except ValueError:
            continue
        text = unicodedata.normalize("NFC", parts[8].strip())
        if not text or text == IGNORE:
            ignored += 1
            continue
        xs, ys = pts[0::2], pts[1::2]
        words.append(GTWord(text, min(xs), min(ys), max(xs), max(ys)))
    return words, ignored


def layout(words: List[GTWord]):
    """Khung chữ GT → các dòng có mức, theo thứ tự đọc của server (dùng làm tham chiếu)."""
    frags = [OCRFragment(w.text, 1.0, w.x1, w.y1, max(w.x2, w.x1 + 1), max(w.y2, w.y1 + 1)) for w in words]
    lines = group_fragments_into_lines(frags)
    assign_tiers(lines)
    blocks = group_lines_into_blocks(lines)
    return [ln for b in order_blocks(blocks) for ln in b]


def build_sample(root: Path, num: int) -> Optional[Sample]:
    path = _image_path(root, num)
    if path is None:
        return None
    words, ignored = read_labels(root, num)
    s = Sample(f"im{num:04d}", path, words, ignored)
    lines = layout(words)
    s.gt_all = "\n".join(ln.text for ln in lines)
    s.gt_by_tier = {
        t: "\n".join(ln.text for ln in lines if ln.tier == t) for t in (TIER_MAIN, TIER_SUB, TIER_DETAIL)
    }
    return s


def _eligible(root: Path, num: int) -> bool:
    words, _ = read_labels(root, num)
    legible = [w for w in words if sum(ch.isalnum() for ch in w.text) >= 2]
    return len(legible) >= 2


def make_split(root: Path = DEFAULT_ROOT, n: int = 120, seed: int = 2026) -> Path:
    """
    Lấy ngẫu nhiên (seed cố định) n ảnh từ hai tập test của VinText (im1201–im2000) có >= 2 từ đọc được.
    Không lọc thủ công để tránh thiên lệch chọn mẫu.
    """
    pool = [i for i in range(1201, 2001) if _image_path(root, i) and _eligible(root, i)]
    chosen = sorted(random.Random(seed).sample(pool, n))
    SPLIT_DIR.mkdir(exist_ok=True)
    out = SPLIT_DIR / f"vintext_test_n{n}_seed{seed}.txt"
    out.write_text(
        f"# VinText test (im1201-im2000), eligible={len(pool)}, n={n}, seed={seed}\n"
        + "\n".join(f"im{i:04d}" for i in chosen) + "\n",
        encoding="utf-8",
    )
    return out


def load_split(split: Path, root: Path = DEFAULT_ROOT) -> List[Sample]:
    ids = [ln.strip() for ln in split.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    samples = [build_sample(root, int(i[2:])) for i in ids]
    missing = [i for i, s in zip(ids, samples) if s is None]
    if missing:
        raise FileNotFoundError(f"Thiếu ảnh VinText: {missing[:5]}... (đặt VINTEXT_ROOT)")
    return samples


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Tạo danh sách ảnh đánh giá VinText")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("-n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    print(make_split(a.root, a.n, a.seed))
