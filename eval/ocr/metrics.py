"""
Metric cho đánh giá đọc chữ (mục V-D, Bảng VII).

- Chuẩn hóa: Unicode NFC, bỏ dấu câu, gộp khoảng trắng, (mặc định) không phân biệt hoa/thường vì
  pipeline cố ý đổi chữ IN HOA của biển hiệu sang dạng câu cho TTS đọc tự nhiên.
- CER / WER: khoảng cách Levenshtein (ký tự / từ) chia cho độ dài tham chiếu.
  Báo cả micro (tổng lỗi / tổng độ dài, ảnh dài nặng hơn) và macro (trung bình theo ảnh).
- Exact match: chuỗi chuẩn hóa trùng hoàn toàn (giữ dấu tiếng Việt). Near match: WER <= 10%.
- Bag-of-words P/R/F1: không phụ thuộc thứ tự đọc (ảnh đường phố có nhiều biển, thứ tự đọc mơ hồ).
- Khoảng tin cậy 95%: Wilson cho tỷ lệ, bootstrap theo ảnh (percentile, 10 000 lần, seed cố định) cho CER/WER.

Chỉ dùng thư viện chuẩn + numpy để phiên `repro-package` có thể tái dùng / hợp nhất.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

NEAR_MATCH_WER = 0.10
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text: str, casefold: bool = True) -> str:
    """NFC → (casefold) → bỏ dấu câu → gộp khoảng trắng. '_' coi như dấu cách."""
    text = unicodedata.normalize("NFC", text or "")
    if casefold:
        text = text.casefold()
    text = _PUNCT.sub(" ", text.replace("_", " "))
    return " ".join(text.split())


def tokens(text: str, casefold: bool = True) -> List[str]:
    return normalize(text, casefold).split()


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Khoảng cách chỉnh sửa (thêm / xóa / thay) giữa hai dãy ký tự hoặc dãy từ."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_errors(ref: str, hyp: str, casefold: bool = True) -> Tuple[int, int]:
    """(số lỗi ký tự, số ký tự tham chiếu) trên chuỗi đã chuẩn hóa (tính cả dấu cách giữa từ)."""
    r, h = normalize(ref, casefold), normalize(hyp, casefold)
    return levenshtein(r, h), len(r)


def word_errors(ref: str, hyp: str, casefold: bool = True) -> Tuple[int, int]:
    r, h = tokens(ref, casefold), tokens(hyp, casefold)
    return levenshtein(r, h), len(r)


def rate(errors: int, length: int) -> float:
    """CER/WER một ảnh. Tham chiếu rỗng: 0 nếu dự đoán rỗng, 1 nếu không (đọc ra chữ không có)."""
    if length == 0:
        return 0.0 if errors == 0 else 1.0
    return errors / length


def bag_prf(ref: str, hyp: str, casefold: bool = True) -> Tuple[int, int, int]:
    """(số từ khớp, số từ tham chiếu, số từ dự đoán) theo multiset, không xét thứ tự."""
    r, h = Counter(tokens(ref, casefold)), Counter(tokens(hyp, casefold))
    return sum((r & h).values()), sum(r.values()), sum(h.values())


def prf(tp: int, n_ref: int, n_hyp: int) -> Tuple[float, float, float]:
    p = tp / n_hyp if n_hyp else (1.0 if n_ref == 0 else 0.0)
    r = tp / n_ref if n_ref else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


# ---------------------------------------------------------------------------
# Khoảng tin cậy
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """Khoảng Wilson 95% cho tỷ lệ k/n (đúng hơn khoảng Wald khi n nhỏ hoặc tỷ lệ gần 0/1)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_ci(
    rows: Sequence,
    stat: Callable[[Sequence], float],
    n_boot: int = 10_000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Bootstrap percentile theo ảnh (lấy mẫu lại có hoàn lại các ảnh, tính lại thống kê)."""
    if not rows:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(rows)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = np.array([stat([rows[i] for i in sample]) for sample in idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap_diff(
    a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, seed: int = 2026
) -> Tuple[float, float, float, float]:
    """
    So sánh cặp (cùng ảnh) trung bình a - b. Trả (chênh lệch, CI thấp, CI cao, p hai phía xấp xỉ).
    p = 2 * min(P(diff* <= 0), P(diff* >= 0)).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)), float(min(1.0, p))


# ---------------------------------------------------------------------------
# Tổng hợp theo tập ảnh
# ---------------------------------------------------------------------------

def score_pairs(pairs: Iterable[Tuple[str, str]], casefold: bool = True) -> List[Dict]:
    """Điểm từng ảnh cho các cặp (tham chiếu, dự đoán)."""
    out = []
    for ref, hyp in pairs:
        ce, cl = char_errors(ref, hyp, casefold)
        we, wl = word_errors(ref, hyp, casefold)
        tp, nr, nh = bag_prf(ref, hyp, casefold)
        out.append({
            "ce": ce, "cl": cl, "we": we, "wl": wl, "tp": tp, "nr": nr, "nh": nh,
            "cer": rate(ce, cl), "wer": rate(we, wl),
            "exact": normalize(ref, casefold) == normalize(hyp, casefold),
            "near": rate(we, wl) <= NEAR_MATCH_WER,
        })
    return out


def _micro(rows, e, l):
    total = sum(r[l] for r in rows)
    return sum(r[e] for r in rows) / total if total else 0.0


def summarize(rows: Sequence[Dict], n_boot: int = 10_000) -> Dict:
    """Tổng hợp kèm khoảng tin cậy 95%. Giá trị là tỷ lệ (0-1)."""
    n = len(rows)
    k_exact = sum(r["exact"] for r in rows)
    k_near = sum(r["near"] for r in rows)
    stats = {
        "cer_micro": lambda rs: _micro(rs, "ce", "cl"),
        "wer_micro": lambda rs: _micro(rs, "we", "wl"),
        "cer_macro": lambda rs: float(np.mean([r["cer"] for r in rs])),
        "wer_macro": lambda rs: float(np.mean([r["wer"] for r in rs])),
        "bag_f1": lambda rs: prf(sum(r["tp"] for r in rs), sum(r["nr"] for r in rs), sum(r["nh"] for r in rs))[2],
    }
    res: Dict = {"n": n}
    for name, fn in stats.items():
        res[name] = fn(rows) if n else float("nan")
        res[name + "_ci"] = bootstrap_ci(rows, fn, n_boot=n_boot)
    p, r, f = prf(sum(x["tp"] for x in rows), sum(x["nr"] for x in rows), sum(x["nh"] for x in rows))
    res.update({"bag_p": p, "bag_r": r})
    res.update({
        "exact_k": k_exact, "exact": k_exact / n if n else float("nan"), "exact_ci": wilson_ci(k_exact, n),
        "near_k": k_near, "near": k_near / n if n else float("nan"), "near_ci": wilson_ci(k_near, n),
    })
    return res


def fmt_pct(x: float, ci: Optional[Tuple[float, float]] = None, digits: int = 1) -> str:
    if x != x:  # NaN
        return "–"
    s = f"{100 * x:.{digits}f}"
    if ci is not None:
        s += f" [{100 * ci[0]:.{digits}f}, {100 * ci[1]:.{digits}f}]"
    return s
