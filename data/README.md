# Evaluation data

The image datasets are **not** redistributed here (third-party licences). This folder
documents where to get them and the exact file layout the scripts in `eval/` expect.
Place the files at the paths below (or pass other paths on the command line).

## Object detection (paper Table VI) — 144 images, 367 GT instances

| Source | Images | Licence / access |
|---|---|---|
| ROD-Dataset [21] | 120 | from the dataset authors |
| COCO 2017 val [19] | 24 | CC BY 4.0, cocodataset.org |

The list of image IDs used must be released as `data/detection/image_list.txt` so the
subset can be rebuilt. Expected files:

```
data/detection/gt.csv     image_id,class,x1,y1,x2,y2
data/detection/pred.csv   image_id,class,score,x1,y1,x2,y2   (server output, one row per box)
```

Class names are mapped to the four groups by `eval/config/class_groups.json`.

## OCR (paper Table VII) — 85 Vietnamese images

| Context | N | Source |
|---|---|---|
| Signs | 30 | VinText [20] test split (list IDs in `data/ocr/image_list.txt`) |
| Product labels | 25 | team-collected; release images if consent/licence allows |
| Documents | 30 | team-collected printed/scanned pages |

Expected file (one row per image *per model*):

```
data/ocr/predictions.csv
id,context,model,reference,hypothesis,status,fallback_hypothesis
```

* `reference`: ground-truth main-content text (UTF-8, any Unicode normal form; the script applies NFC).
* `status`: `ok` when the model returned a response, otherwise e.g. `fallback` / `error`.
* `fallback_hypothesis`: for Gemini rows that did not complete, the EasyOCR text the
  pipeline actually spoke (optional; enables the `all_combined` scope).

A toy file with the same format is in `eval/examples/ocr_example.csv`.

## Ultrasonic sensor (paper Table V)

Raw ruler-verified readings (40 samples per checkpoint) and the 30-trial surface
detection logs, if kept, belong in `data/sensor/` as CSV
(`actual_cm,trial,reading_cm` and `surface,trial,detected`).

## Not included

Gemini scene-description ratings (6 raters x 20 scenes) can be added as
`data/scene_ratings.csv` (`scene_id,rater,label`) to recompute Fleiss' kappa.
