"""Quantization error of the firmware's integer distance conversion ``cm = us / 58``.

Reproduces the paper's statement (Section V-A): sweeping the true distance over
2-200 cm in 0.1 cm steps, the integer conversion gives a 0.34 cm mean absolute
error, 1 cm max and 0.88 % mean relative error.

Model (ideal sensor, no noise), matching ``readDistanceCm()`` in
``firmware/ESP32_CAM_AI_Button_Detect_OCR/ESP32_CAM_AI_Button_Detect_OCR.ino``::

    echo_us = floor(2 * d_cm / (c_m_s * 1e-4))   # pulseIn() returns whole microseconds
    cm      = echo_us // 58                      # integer division, as in firmware

The sweep is deterministic; there is no random component (``--seed`` is accepted
for a uniform CLI and recorded in the output).

Usage::

    python eval/sim_quantization.py --out eval/results/quantization
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def firmware_cm(d_true_cm: float, sound_speed_m_s: float = 343.0, divisor: int = 58) -> int:
    """Distance (cm) the firmware would report for an ideal echo from ``d_true_cm``."""
    echo_us = math.floor(2.0 * d_true_cm / (sound_speed_m_s * 1e-4) + 1e-9)
    return echo_us // divisor


def sweep(d_min: float = 2.0, d_max: float = 200.0, step: float = 0.1,
          sound_speed_m_s: float = 343.0, divisor: int = 58) -> list[dict]:
    """Return one row per true distance with the firmware reading and its error."""
    rows = []
    n = int(round((d_max - d_min) / step))
    for i in range(n + 1):
        d = round(d_min + i * step, 6)
        cm = firmware_cm(d, sound_speed_m_s, divisor)
        err = cm - d
        rows.append({"d_true_cm": d, "d_firmware_cm": cm, "error_cm": round(err, 6),
                     "abs_error_cm": round(abs(err), 6), "rel_error_pct": round(abs(err) / d * 100, 6)})
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "n_points": n,
        "mean_abs_error_cm": sum(r["abs_error_cm"] for r in rows) / n,
        "max_abs_error_cm": max(r["abs_error_cm"] for r in rows),
        "mean_signed_error_cm": sum(r["error_cm"] for r in rows) / n,
        "mean_rel_error_pct": sum(r["rel_error_pct"] for r in rows) / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d-min", type=float, default=2.0)
    ap.add_argument("--d-max", type=float, default=200.0)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--sound-speed", type=float, default=343.0, help="m/s (paper: 343)")
    ap.add_argument("--divisor", type=int, default=58, help="firmware divisor (us per cm)")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic sweep), recorded for uniformity")
    ap.add_argument("--out", default="eval/results/quantization", help="output prefix (.csv/.json appended)")
    a = ap.parse_args()

    rows = sweep(a.d_min, a.d_max, a.step, a.sound_speed, a.divisor)
    summary = {"params": vars(a), **summarize(rows),
               "paper": {"mean_abs_error_cm": 0.34, "max_abs_error_cm": 1.0, "mean_rel_error_pct": 0.88}}

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"points={summary['n_points']}  mean|err|={summary['mean_abs_error_cm']:.3f} cm  "
          f"max|err|={summary['max_abs_error_cm']:.2f} cm  mean rel={summary['mean_rel_error_pct']:.2f} %  "
          f"(paper: 0.34 / 1 / 0.88)")


if __name__ == "__main__":
    main()
