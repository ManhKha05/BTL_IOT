# Reproducibility package — evaluation scripts

Every script uses only the Python standard library (Python >= 3.9; tested on 3.13), has a
fixed default seed, a `--help` CLI, and writes CSV + JSON next to the `--out` prefix.
Run all commands from the repository root.

| Paper item | Script | Needs data? | Status |
|---|---|---|---|
| Quantization error of `t/58` (Sec. V-A) | `sim_quantization.py` | no | reproduced exactly |
| Warning latency, 20 000 trials (Sec. V-A, eq. 4) | `sim_latency.py` | no | reproduced (means within 0.1–0.2 ms, max 145 ms) |
| Detector P / R / F1 by class group (Table VI) | `detector_prf.py` | `data/detection/*.csv` | script ready, data pending |
| OCR CER / WER / exact / near-match (Table VII) | `ocr_metrics.py` | `data/ocr/predictions.csv` | script ready, data pending |

Shared helpers: `stats_ci.py` (Wilson interval, percentile bootstrap, percentile).

## Quick start

```bash
python -m unittest discover -s eval/tests -v         # 11 tests, < 1 s
python eval/sim_quantization.py                      # -> eval/results/quantization.{csv,json}
python eval/sim_latency.py --trials 20000 --seed 42  # -> eval/results/latency{.json,_summary.csv,_trials.csv}
python eval/detector_prf.py data/detection/gt.csv data/detection/pred.csv --class-thr paper
python eval/ocr_metrics.py data/ocr/predictions.csv
```

Toy inputs to try the last two without the real data:

```bash
python eval/detector_prf.py eval/examples/det_gt.csv eval/examples/det_pred.csv --out eval/results/toy_detector
python eval/ocr_metrics.py eval/examples/ocr_example.csv --out eval/results/toy_ocr
```

## 1. `sim_quantization.py`

Sweeps the true distance 2–200 cm in 0.1 cm steps, converts it to an integer echo width
(`pulseIn` resolution, 343 m/s) and applies the firmware's `us / 58`.

| | Script | Paper |
|---|---|---|
| Mean absolute error | 0.342 cm | 0.34 cm |
| Max absolute error | 1.00 cm | 1 cm |
| Mean relative error | 0.88 % | 0.88 % |

## 2. `sim_latency.py`

Discrete-event model of the two FreeRTOS tasks of the firmware (60 ms sensor period with
`vTaskDelayUntil`, echo time `2d/c` capped at 25 ms, 3-sample median that needs two
fresh readings, 20 ms buzzer re-check with independent phase). See the module docstring.
Options: `--tick-ms 1` (FreeRTOS tick rounding), `--overhead-ms` (fixed start-up cost),
`--ts --t-echo --tb --sound-speed`.

Default run (`--seed 42`, 20 000 trials per distance, task phases on the 1 ms FreeRTOS tick grid;
95 % CI of the mean = Monte-Carlo error):

| Distance | Mean (95 % CI) | Median | p95 | p99 | Max | Paper mean |
|---|---|---|---|---|---|---|
| 30 cm | 101.0 (100.7–101.2) ms | 101 | 130 ms | 136 ms | 140 ms | 100.9 ms |
| 80 cm | 104.1 (103.8–104.3) ms | 104 | 133 ms | 139 ms | 143 ms | 103.9 ms |
| 120 cm | 105.9 (105.6–106.1) ms | 106 | 135 ms | 141 ms | 145 ms | 105.9 ms |

Overall max 145 ms (< 165 ms bound of eq. 4). With `--phase-res-ms 0` (continuous phases) the
means are 1.0 ms higher (101.7 / 104.5 / 106.8 ms) and the max is 146.9 ms; the committed
`latency_continuous.*` files hold that variant. Across seeds 1, 2, 42 the integer-phase means
vary by ±0.2 ms, i.e. the paper's 100.9 / 103.9 / 105.9 ms lie inside the seed-to-seed spread.
Analytic mean = `99 ms + 2d/c` (integer phases) or `100 ms + 2d/c` (continuous).

## 3. `detector_prf.py`

Greedy score-ordered matching at IoU >= 0.5 per image; `--match-level group` (default,
synonym boxes such as stairs/steps interchangeable) or `class`. Optional per-class score
thresholds: `--class-thr paper` = 0.07 stairs/staircase, 0.08 steps, 0.50 stop sign.
Outputs per-group N, TP, FP, FN, P, R, F1 and the macro-average (unweighted mean of the
four groups, as in Table VI). CIs: Wilson for P and R, image-level bootstrap for F1 and
for the macro values.

## 4. `ocr_metrics.py`

Strict, diacritic-sensitive scoring after Unicode NFC + whitespace normalisation
(`--lowercase`, `--strip-punct` optional). Reports, per context x model:

* `completed` — only calls with `status=ok` (n of N; the paper's Gemini rows),
* `all_strict` — all N, failed calls counted as empty output (lower bound),
* `all_combined` — all N, failed calls scored with `fallback_hypothesis`.

Metrics: macro CER/WER (mean of per-image rates, as in the paper) with bootstrap 95 % CI,
micro CER/WER, exact and near-match (WER <= 10 %) with Wilson 95 % CI.

Python API for other analyses:

```python
import sys; sys.path.insert(0, "eval")
from ocr_metrics import normalize_vi, cer, wer, score_pair, evaluate
from stats_ci import wilson_ci, bootstrap_ci
```

## Outputs

`eval/results/` holds the outputs of the two simulations at their default settings so
reviewers can diff a re-run against them. The per-trial latency CSV is not committed
(regenerate with the command above).
