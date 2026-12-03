# Paper changes proposed by the reproducibility-package session

Internal note for the writing session. **Nothing in the paper text may cite or refer to any
markdown/README file; cite the repository by URL only.** The paper (.docx) was not edited.

## 1. Why the first simulation run differed from the paper

First run (continuous uniform phases): 101.7 / 104.5 / 106.8 ms, max 146.9 ms.
Paper: 100.9 / 103.9 / 105.9 ms, max 145 ms.

Cause: **phase sampling, not the firmware parameters.** All constants (T_s = 60, T_echo = 25,
T_b = 20 ms, median-of-3, t/58, 343 m/s) are identical. The paper's numbers correspond to
task phases drawn on the **integer-millisecond grid** (scan phase in {0..59}, buzzer phase in
{0..19}), which is also the physical tick of the ESP32 FreeRTOS scheduler (`pdMS_TO_TICKS`, 1 kHz).
Integer phases have means 29.5 and 9.5 ms (not 30 and 10), lowering every mean by 1.0 ms, and the
maximum becomes 59 + 60 + echo + 19 = 138 ms + echo = 145 ms at 120 cm, exactly the paper's value.
Re-running with that model (`python eval/sim_latency.py --seed 42`) reproduces the paper within
Monte-Carlo error. The original script was not preserved, so the paper values were re-derived,
not copied.

## 2. Final numbers to use in Section V-A (seed 42, 20 000 trials per distance)

| Distance | Mean (95 % CI) | Median | p95 | p99 | Max |
|---|---|---|---|---|---|
| 30 cm | 101.0 (100.7–101.2) ms | 101 ms | 130 ms | 136 ms | 140 ms |
| 80 cm | 104.1 (103.8–104.3) ms | 104 ms | 133 ms | 139 ms | 143 ms |
| 120 cm | 105.9 (105.6–106.1) ms | 106 ms | 135 ms | 141 ms | 145 ms |

Recommended rewording of the latency paragraph (replaces "average warning latency was 100.9 ms
… 145 ms max"):

> Across 20,000 simulated sudden-obstacle trials per distance, with scan and buzzer-polling
> phases drawn uniformly on the 1 ms FreeRTOS tick grid, the mean warning latency was 101.0 ms
> (30 cm), 104.1 ms (80 cm) and 105.9 ms (120 cm) (95% CI half-width ≤ 0.3 ms), with a 95th
> percentile of 130–135 ms and a maximum of 145 ms, below the 165 ms bound in (4). The latency is
> dominated by the two scan cycles the median filter needs to follow a step change.

Note: the paper's earlier means (100.9 / 103.9 / 105.9) differ from these by ≤ 0.2 ms, which is
the seed-to-seed spread (seeds 1, 2, 42), so either set is statistically the same; using the
committed seed-42 values keeps every number re-runnable. Quantization (unchanged, exact match):
0.34 cm mean absolute error, 1 cm max, 0.88 % mean relative error.

## 3. Proposed text for Section V-B (reproducibility / statistical reporting)

> **Reproducibility and statistical reporting.** All simulation and scoring scripts are
> deterministic given a fixed random seed (42) and use only the Python standard library.
> Proportions (exact match, near-match, precision, recall) are reported with 95% Wilson score
> intervals, and CER, WER and F1 with 95% percentile-bootstrap intervals (10,000 resamples over
> images; 2,000 for F1). OCR text is compared after Unicode NFC normalization and whitespace
> collapsing, with Vietnamese diacritics and case kept significant. For Gemini, metrics are
> reported both on completed API responses (n) and on all N images, where a failed call counts
> as an empty output (strict lower bound) and, separately, where it is replaced by the EasyOCR
> fallback actually spoken to the user. Detector precision and recall are computed by greedy
> score-ordered matching at IoU ≥ 0.5, pooled over images per class group; the macro-average is
> the unweighted mean of the four groups.

*(The OCR/detector intervals can only be filled in once the per-image predictions are available;
the scripts are ready. Until then do not add CI numbers for Tables VI–VII.)*

## 4. Proposed "Data and Code Availability" section

> **Data and Code Availability.** The ESP32-CAM firmware, the FastAPI server, the scripts that
> reproduce the simulated warning latency, the quantization error and the detector and OCR
> metrics (including confidence intervals), and the per-image predictions and scoring files are
> publicly available at https://github.com/<ORG-OR-USER>/<REPOSITORY> and archived with a
> persistent identifier at Zenodo (DOI: 10.5281/zenodo.<XXXXXXX>), release v1.0. Wi-Fi
> credentials and API keys are excluded and replaced by a template. The third-party images are
> not redistributed: the image identifiers used from ROD-Dataset [21], COCO 2017 [19] and
> VinText [20] are listed in the repository so that the same subsets can be rebuilt from the
> original sources under their licences. The team-collected product-label and document images
> are available on request / in the archive [choose one after consent and licence check]. The
> Gemini and Edge-TTS cloud services are non-deterministic and may change over time; recorded
> model outputs are therefore released so that the reported scores can be recomputed exactly.

Checklist before submission: create the public repo, push, tag `v1.0`, enable the Zenodo–GitHub
integration to mint the DOI, then replace both placeholders; delete or confirm
`firmware/**/secrets.h` is absent from history; add `data/detection/image_list.txt`,
`data/ocr/image_list.txt` and the prediction CSVs.

## 5. Open items (need real data)

* Table VI and VII CIs: need `data/detection/{gt,pred}.csv` and `data/ocr/predictions.csv`.
* Table V (sensor): raw 40-sample readings, if kept, for Wilson/bootstrap CIs on MAE.
* The setup() log in the firmware prints "GPIO16 ready" while the button is GPIO3 (cosmetic;
  GPIO16 is tied to PSRAM on the AI Thinker board). Not changed here to keep the firmware identical
  to the tested build.
