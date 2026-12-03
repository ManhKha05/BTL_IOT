"""Discrete-event simulation of the collision-warning latency (paper Section V-A).

Question answered: an obstacle suddenly appears at distance ``d`` in front of a
silent device. How long until the buzzer turns on?

The model replays the two FreeRTOS tasks of the firmware
(``firmware/ESP32_CAM_AI_Button_Detect_OCR/ESP32_CAM_AI_Button_Detect_OCR.ino``):

* ``sensorTask`` (period ``T_s`` = 60 ms, ``vTaskDelayUntil``): at each scan start
  it triggers the HY-SRF05 and blocks in ``pulseIn`` until the echo ends, i.e.
  ``echo_us = 2 d / c`` later (bounded by ``T_echo`` = 25 ms). It then stores the
  reading in a 3-slot ring buffer and publishes ``median3`` to ``g_distanceCm``.
  Before the obstacle appears all slots hold "no object" (999), so the median
  becomes valid only after **two** post-appearance readings.
* ``buzzerTask``: while silent it re-reads ``g_distanceCm`` every ``T_b`` = 20 ms
  (``vTaskDelay(20)``) and switches the tone on at the first check that sees
  ``d < 150 cm``.

Each trial draws, independently and uniformly (on the 1 ms FreeRTOS tick grid by default; ``--phase-res-ms 0`` = continuous), the obstacle appearance time
relative to the sensor schedule (phase in {0..59} ms) and the buzzer polling phase
(in {0..19} ms). Latency = buzzer-on time - appearance time. A scan whose ping
was emitted before the obstacle appeared does not see it (ideal sensor).

Analytical check (continuous phases): mean = T_s/2 + T_s + echo + T_b/2 = 100 ms + echo
(99 ms + echo with integer-ms phases, whose means are 29.5 and 9.5 ms),
worst case = 2 T_s + echo + T_b <= 165 ms (paper eq. 4); with integer phases the max is
(T_s-1) + T_s + echo + (T_b-1) = 138 ms + echo.

Optional ``--tick-ms`` rounds task wake-ups to the FreeRTOS tick (1 ms on
ESP32 Arduino) and ``--overhead-ms`` adds a fixed task/LEDC start-up cost.

Usage::

    python eval/sim_latency.py --trials 20000 --seed 42 --out eval/results/latency
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from statistics import fmean, pstdev

from stats_ci import percentile

ALERT_FAR_CM = 150   # buzzer stays silent at or beyond this distance
NO_OBJECT = 999


def echo_ms(d_cm: float, sound_speed_m_s: float = 343.0) -> float:
    """Round-trip ECHO pulse width in ms for an ideal reflector at ``d_cm``."""
    return 2.0 * d_cm / (sound_speed_m_s * 1e-4) / 1000.0


def _q(t: float, tick: float) -> float:
    """Round a wake-up time up to the next scheduler tick (no-op if tick <= 0)."""
    return math.ceil(t / tick - 1e-9) * tick if tick > 0 else t


def _phase(rng: random.Random, period: float, res: float) -> float:
    """Random phase in [0, period): continuous if res <= 0, else uniform on {0, res, ..., period-res}."""
    return rng.uniform(0.0, period) if res <= 0 else res * rng.randrange(int(round(period / res)))


def simulate_trial(rng: random.Random, d_cm: float, ts: float = 60.0, t_echo: float = 25.0,
                   tb: float = 20.0, sound_speed: float = 343.0, tick: float = 0.0,
                   overhead: float = 0.0, phase_res: float = 0.0) -> float:
    """Return one warning latency (ms) for an obstacle appearing at ``d_cm``.

    Time origin = obstacle appearance. The first scan starts ``U(0, T_s)`` later;
    the buzzer task's polling grid has an independent ``U(0, T_b)`` phase.
    """
    if d_cm >= ALERT_FAR_CM:
        raise ValueError("obstacle must be closer than the 150 cm alert threshold")
    e = min(echo_ms(d_cm, sound_speed), t_echo)
    first_scan = _phase(rng, ts, phase_res)
    # Ring buffer starts full of NO_OBJECT; median3 is valid after 2 new readings.
    hist = [NO_OBJECT] * 3
    i = 0
    valid_at = None
    for k in range(3):
        scan = _q(first_scan + k * ts, tick)
        hist[i] = int(d_cm)
        i = (i + 1) % 3
        if sorted(hist)[1] < ALERT_FAR_CM:
            valid_at = scan + e  # g_distanceCm written when pulseIn returns
            break
    assert valid_at is not None
    poll_phase = _phase(rng, tb, phase_res)
    # first buzzer poll at or after valid_at on grid poll_phase + n*tb
    n = max(0, math.ceil((valid_at - poll_phase) / tb - 1e-12))
    buzzer_on = _q(poll_phase + n * tb, tick)
    if buzzer_on < valid_at:  # tick rounding can't move it earlier, but be safe
        buzzer_on += tb
    return buzzer_on + overhead


def run(distances: list[float], trials: int, seed: int, **kw) -> tuple[list[dict], list[dict]]:
    """Simulate ``trials`` latencies per distance. Returns (per-trial rows, summary rows)."""
    rows, summary = [], []
    for j, d in enumerate(distances):
        rng = random.Random(seed * 1000 + j)  # independent, reproducible stream per distance
        lat = [simulate_trial(rng, d, **kw) for _ in range(trials)]
        rows += [{"distance_cm": d, "trial": t, "latency_ms": round(x, 4)} for t, x in enumerate(lat)]
        s = sorted(lat)
        # n is large (default 20 000): normal-approximation CI of the mean (Monte-Carlo error).
        half = 1.959964 * pstdev(lat) / math.sqrt(len(lat))
        lo, hi = fmean(lat) - half, fmean(lat) + half
        summary.append({
            "distance_cm": d, "trials": trials,
            "mean_ms": fmean(lat), "mean_ci95_low": lo, "mean_ci95_high": hi,
            "sd_ms": pstdev(lat), "median_ms": percentile(s, 50), "p95_ms": percentile(s, 95),
            "p99_ms": percentile(s, 99), "max_ms": s[-1], "min_ms": s[0],
            "analytic_mean_ms": kw.get("ts", 60.0) * 1.5 + min(echo_ms(d, kw.get("sound_speed", 343.0)),
                                                              kw.get("t_echo", 25.0)) + kw.get("tb", 20.0) / 2
                                + kw.get("overhead", 0.0),
        })
    return rows, summary


PAPER = {30: 100.9, 80: 103.9, 120: 105.9}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distances", type=float, nargs="+", default=[30, 80, 120], help="cm, each < 150")
    ap.add_argument("--trials", type=int, default=20000, help="trials per distance")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ts", type=float, default=60.0, help="scan period T_s (ms)")
    ap.add_argument("--t-echo", type=float, default=25.0, help="ECHO timeout T_echo (ms)")
    ap.add_argument("--tb", type=float, default=20.0, help="buzzer re-check period T_b (ms)")
    ap.add_argument("--sound-speed", type=float, default=343.0, help="m/s")
    ap.add_argument("--tick-ms", type=float, default=0.0, help="FreeRTOS tick for wake-ups (0 = continuous)")
    ap.add_argument("--phase-res-ms", type=float, default=1.0,
                    help="task phases drawn on a grid of this step; 1 = integer ms = FreeRTOS tick (default), 0 = continuous")
    ap.add_argument("--overhead-ms", type=float, default=0.0, help="fixed task/LEDC start-up overhead")
    ap.add_argument("--out", default="eval/results/latency", help="output prefix (.csv/.json appended)")
    ap.add_argument("--no-trials-csv", action="store_true", help="write only the summary")
    a = ap.parse_args()

    kw = dict(ts=a.ts, t_echo=a.t_echo, tb=a.tb, sound_speed=a.sound_speed, tick=a.tick_ms, overhead=a.overhead_ms, phase_res=a.phase_res_ms)
    rows, summary = run(a.distances, a.trials, a.seed, **kw)
    bound = 2 * a.ts + a.t_echo + a.tb + a.overhead_ms

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_name(out.name + "_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    if not a.no_trials_csv:
        with open(out.with_name(out.name + "_trials.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    out.with_suffix(".json").write_text(json.dumps(
        {"params": vars(a), "theoretical_bound_ms": bound, "summary": summary,
         "overall_max_ms": max(s["max_ms"] for s in summary),
         "paper": {"mean_ms": PAPER, "p95_ms": "130-135", "max_ms": 145, "bound_ms": 165}}, indent=2),
        encoding="utf-8")

    print(f"{'d(cm)':>6} {'mean':>7} {'95% CI':>17} {'p95':>7} {'max':>7} {'analytic':>8} {'paper':>6}")
    for s in summary:
        p = PAPER.get(int(s["distance_cm"]), float("nan"))
        print(f"{s['distance_cm']:>6.0f} {s['mean_ms']:>7.1f} [{s['mean_ci95_low']:>6.1f}, {s['mean_ci95_high']:>6.1f}]"
              f" {s['p95_ms']:>7.1f} {s['max_ms']:>7.1f} {s['analytic_mean_ms']:>8.1f} {p:>6.1f}")
    print(f"theoretical bound (eq. 4) = {bound:.0f} ms; overall simulated max = "
          f"{max(s['max_ms'] for s in summary):.1f} ms (paper: 145 ms)")


if __name__ == "__main__":
    main()
