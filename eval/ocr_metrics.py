"""OCR metrics for Vietnamese text: CER, WER, exact match, near-match, with 95 % CIs.

Reproduces Table VII of the paper from a CSV of references and model outputs.

Input CSV (UTF-8, header required)::

    id,context,model,reference,hypothesis,status[,fallback_hypothesis]

* ``context``  - e.g. ``signs``, ``labels``, ``documents``
* ``model``    - e.g. ``gemini``, ``easyocr``
* ``status``   - ``ok`` if the model returned a response; anything else
  (``fallback``, ``error``, ``timeout`` ...) marks a non-completed call
* ``fallback_hypothesis`` (optional) - text the deployed pipeline actually
  spoke for a non-completed call (e.g. the EasyOCR fallback output)

Every group (context x model) is scored in up to three *scopes*:

``completed``  only rows with ``status == ok`` (n of N) - the paper's Gemini numbers
``all_strict`` all N rows; a non-completed call counts as an empty output
               (CER = WER = 100 %, not exact) - a strict lower bound
``all_combined`` all N rows; non-completed calls use ``fallback_hypothesis``
               (only when that column is present and non-empty)

Normalisation (applied to both sides before scoring): Unicode NFC (so
pre-composed and combining Vietnamese diacritics compare equal), collapse
runs of whitespace, strip. ``--lowercase`` and ``--strip-punct`` are optional
and **off** by default, i.e. matching is strict and diacritic-sensitive.

Metrics: macro CER / WER = mean of per-sample rates (as in the paper), plus
micro CER / WER = total edits / total reference length. Exact = normalised
strings identical. Near-match = WER <= ``--near-wer`` (default 0.10).
95 % CIs: Wilson for exact / near-match proportions, percentile bootstrap
(``--n-boot``, ``--seed``) for macro CER / WER.

Python API (used by other sessions / notebooks)::

    from ocr_metrics import normalize_vi, cer, wer, score_pair, evaluate
    cer("Phở Hà Nội", "Pho Ha Noi")      # -> 0.4

Usage::

    python eval/ocr_metrics.py data/ocr/predictions.csv --out eval/results/ocr
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import OrderedDict
from pathlib import Path
from statistics import fmean
from typing import Iterable, Sequence

from stats_ci import bootstrap_ci, wilson_ci

_WS = re.compile(r"\s+")


def normalize_vi(text: str | None, lowercase: bool = False, strip_punct: bool = False) -> str:
    """Normalise Vietnamese text for scoring.

    Steps: ``None`` -> ``""``; Unicode NFC; optional lower-casing; optional
    removal of punctuation (Unicode category P*); whitespace collapsed to a
    single space and stripped. Diacritics are always kept.
    """
    s = unicodedata.normalize("NFC", text or "")
    if lowercase:
        s = s.lower()
    if strip_punct:
        s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("P"))
    return _WS.sub(" ", s).strip()


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Edit distance (insert/delete/substitute, unit cost) between two sequences."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str, normalize: bool = True, **norm_kw) -> float:
    """Character error rate = char edit distance / reference length (NFC-normalised).

    An empty reference returns 0.0 if the hypothesis is empty too, else 1.0.
    """
    r = normalize_vi(reference, **norm_kw) if normalize else reference
    h = normalize_vi(hypothesis, **norm_kw) if normalize else hypothesis
    if not r:
        return 0.0 if not h else 1.0
    return levenshtein(r, h) / len(r)


def wer(reference: str, hypothesis: str, normalize: bool = True, **norm_kw) -> float:
    """Word error rate = word edit distance / number of reference words."""
    r = (normalize_vi(reference, **norm_kw) if normalize else reference).split()
    h = (normalize_vi(hypothesis, **norm_kw) if normalize else hypothesis).split()
    if not r:
        return 0.0 if not h else 1.0
    return levenshtein(r, h) / len(r)


def score_pair(reference: str, hypothesis: str, near_wer: float = 0.10, **norm_kw) -> dict:
    """Score one sample. Returns cer, wer, exact, near, plus edit counts and lengths."""
    r, h = normalize_vi(reference, **norm_kw), normalize_vi(hypothesis, **norm_kw)
    ce, we = levenshtein(r, h), levenshtein(r.split(), h.split())
    nc, nw = len(r), len(r.split())
    c = ce / nc if nc else float(bool(h))
    w = we / nw if nw else float(bool(h))
    return {"cer": c, "wer": w, "exact": r == h, "near": w <= near_wer + 1e-12,
            "char_edits": ce, "ref_chars": nc, "word_edits": we, "ref_words": nw}


def _summarise(scored: list[dict], N: int, n_boot: int, seed: int) -> dict:
    n = len(scored)
    k_exact = sum(s["exact"] for s in scored)
    k_near = sum(s["near"] for s in scored)
    cers, wers = [s["cer"] for s in scored], [s["wer"] for s in scored]
    out = OrderedDict(n=n, N=N)
    if n == 0:
        return out
    out["cer_macro"] = fmean(cers)
    out["cer_ci95_low"], out["cer_ci95_high"] = bootstrap_ci(cers, n_boot=n_boot, seed=seed)
    out["wer_macro"] = fmean(wers)
    out["wer_ci95_low"], out["wer_ci95_high"] = bootstrap_ci(wers, n_boot=n_boot, seed=seed)
    tc = sum(s["ref_chars"] for s in scored)
    tw = sum(s["ref_words"] for s in scored)
    out["cer_micro"] = sum(s["char_edits"] for s in scored) / tc if tc else float("nan")
    out["wer_micro"] = sum(s["word_edits"] for s in scored) / tw if tw else float("nan")
    out["exact_k"] = k_exact
    out["exact_rate"] = k_exact / n
    out["exact_ci95_low"], out["exact_ci95_high"] = wilson_ci(k_exact, n)
    out["near_k"] = k_near
    out["near_rate"] = k_near / n
    out["near_ci95_low"], out["near_ci95_high"] = wilson_ci(k_near, n)
    return out


def evaluate(rows: Iterable[dict], near_wer: float = 0.10, n_boot: int = 10000, seed: int = 0,
             **norm_kw) -> tuple[list[dict], list[dict]]:
    """Score all rows and aggregate per (context, model, scope).

    Args:
        rows: dicts with keys ``id, context, model, reference, hypothesis, status``
            and optionally ``fallback_hypothesis``.
        near_wer: WER threshold for near-match.
        n_boot, seed: bootstrap settings for CER/WER CIs.
        **norm_kw: forwarded to :func:`normalize_vi` (``lowercase``, ``strip_punct``).

    Returns:
        ``(per_sample, summary)`` lists of dicts, ready for CSV/JSON output.
    """
    groups: "OrderedDict[tuple, list[dict]]" = OrderedDict()
    for row in rows:
        groups.setdefault((row["context"].strip(), row["model"].strip()), []).append(row)

    per_sample, summary = [], []
    for (ctx, model), grp in groups.items():
        by_scope: dict[str, list[dict]] = {"completed": [], "all_strict": [], "all_combined": []}
        has_fb = all(("fallback_hypothesis" in r) for r in grp)
        combined_ok = True
        for r in grp:
            ok = (r.get("status") or "ok").strip().lower() == "ok"
            s_strict = score_pair(r["reference"], r["hypothesis"] if ok else "", near_wer, **norm_kw)
            by_scope["all_strict"].append(s_strict)
            if ok:
                by_scope["completed"].append(s_strict)
                by_scope["all_combined"].append(s_strict)
            else:
                fb = (r.get("fallback_hypothesis") or "").strip() if has_fb else ""
                if fb:
                    by_scope["all_combined"].append(score_pair(r["reference"], fb, near_wer, **norm_kw))
                else:
                    combined_ok = False
            per_sample.append({"id": r["id"], "context": ctx, "model": model, "status": "ok" if ok else r["status"],
                               "reference_norm": normalize_vi(r["reference"], **norm_kw),
                               "hypothesis_norm": normalize_vi(r["hypothesis"] if ok else "", **norm_kw),
                               **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in s_strict.items()}})
        N = len(grp)
        scopes = ["completed", "all_strict"] + (["all_combined"] if has_fb and combined_ok else [])
        if by_scope["completed"] and len(by_scope["completed"]) == N:
            scopes = ["completed"]  # every call completed: the three scopes coincide
        for sc in scopes:
            summary.append(OrderedDict(context=ctx, model=model, scope=sc,
                                       **_summarise(by_scope[sc], N, n_boot, seed)))
    return per_sample, summary


def _fmt_pct(x: float) -> str:
    return f"{100 * x:6.2f}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="input CSV (see module docstring for columns)")
    ap.add_argument("--out", default="eval/results/ocr", help="output prefix")
    ap.add_argument("--near-wer", type=float, default=0.10, help="near-match WER threshold")
    ap.add_argument("--lowercase", action="store_true", help="case-insensitive matching")
    ap.add_argument("--strip-punct", action="store_true", help="ignore punctuation")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    with open(a.csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    missing = {"id", "context", "model", "reference", "hypothesis"} - set(rows[0] if rows else {})
    if missing:
        sys.exit(f"missing columns: {sorted(missing)}")

    norm = dict(lowercase=a.lowercase, strip_punct=a.strip_punct)
    per_sample, summary = evaluate(rows, a.near_wer, a.n_boot, a.seed, **norm)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for name, data in (("_per_sample.csv", per_sample), ("_summary.csv", summary)):
        with open(out.with_name(out.name + name), "w", newline="", encoding="utf-8") as f:
            fields = list(OrderedDict.fromkeys(k for d in data for k in d))
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
    out.with_suffix(".json").write_text(json.dumps({"params": vars(a), "summary": summary},
                                                    indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'context':<10} {'model':<9} {'scope':<12} {'n/N':>6} {'CER%':>7} {'95% CI':>17} {'WER%':>7}"
          f" {'Exact%':>7} {'95% CI':>17} {'Near%':>7}")
    for s in summary:
        if not s["n"]:
            continue
        print(f"{s['context']:<10} {s['model']:<9} {s['scope']:<12} {s['n']:>3}/{s['N']:<2} {_fmt_pct(s['cer_macro'])} "
              f"[{_fmt_pct(s['cer_ci95_low'])},{_fmt_pct(s['cer_ci95_high'])}] {_fmt_pct(s['wer_macro'])} "
              f"{_fmt_pct(s['exact_rate'])} [{_fmt_pct(s['exact_ci95_low'])},{_fmt_pct(s['exact_ci95_high'])}] "
              f"{_fmt_pct(s['near_rate'])}")


if __name__ == "__main__":
    main()
