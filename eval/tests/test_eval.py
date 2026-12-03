"""Unit tests for the eval scripts (stdlib unittest, no extra dependencies).

Run from the repository root::

    python -m unittest discover -s eval/tests -v
"""
import random
import sys
import unicodedata
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import detector_prf as det  # noqa: E402
import ocr_metrics as ocr  # noqa: E402
import sim_latency as lat  # noqa: E402
import sim_quantization as quant  # noqa: E402
from stats_ci import bootstrap_ci, wilson_ci  # noqa: E402

EX = Path(__file__).resolve().parents[1] / "examples"


class TestStats(unittest.TestCase):
    def test_wilson_reference_values(self):
        # 11/28 -> [0.2358, 0.5755] (standard Wilson score, z = 1.95996)
        lo, hi = wilson_ci(11, 28)
        self.assertAlmostEqual(lo, 0.2358, places=3)
        self.assertAlmostEqual(hi, 0.5755, places=3)
        self.assertEqual(wilson_ci(0, 30)[0], 0.0)
        self.assertEqual(wilson_ci(30, 30)[1], 1.0)

    def test_bootstrap_reproducible(self):
        vals = [random.Random(1).random() for _ in range(30)]
        self.assertEqual(bootstrap_ci(vals, n_boot=500, seed=3), bootstrap_ci(vals, n_boot=500, seed=3))


class TestOCR(unittest.TestCase):
    def test_nfc_equivalence(self):
        nfd = unicodedata.normalize("NFD", "Sữa tươi")
        self.assertNotEqual(nfd, "Sữa tươi")
        self.assertEqual(ocr.cer("Sữa tươi", nfd), 0.0)
        self.assertTrue(ocr.score_pair("Sữa tươi", nfd)["exact"])

    def test_diacritics_count_as_errors(self):
        self.assertAlmostEqual(ocr.cer("Phở Hà Nội", "Pho Ha Noi"), 3 / 10)  # ở, à, ộ
        self.assertAlmostEqual(ocr.wer("Phở Hà Nội", "Pho Ha Noi"), 1.0)

    def test_whitespace_collapse(self):
        self.assertTrue(ocr.score_pair("Nước mắm", " Nước  mắm ")["exact"])

    def test_scopes(self):
        import csv
        with open(EX / "ocr_example.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        _, summary = ocr.evaluate(rows, n_boot=200, seed=0)
        g = {(s["context"], s["model"], s["scope"]): s for s in summary}
        comp = g[("signs", "gemini", "completed")]
        strict = g[("signs", "gemini", "all_strict")]
        self.assertEqual((comp["n"], comp["N"], comp["exact_k"]), (2, 3, 1))
        self.assertEqual((strict["n"], strict["exact_k"]), (3, 1))
        self.assertIn(("signs", "gemini", "all_combined"), g)
        self.assertEqual(g[("labels", "gemini", "completed")]["exact_k"], 2)
        self.assertNotIn(("signs", "easyocr", "all_strict"), g)  # all completed -> one scope


class TestSimulations(unittest.TestCase):
    def test_quantization_matches_paper(self):
        s = quant.summarize(quant.sweep())
        self.assertAlmostEqual(s["mean_abs_error_cm"], 0.34, delta=0.005)
        self.assertAlmostEqual(s["max_abs_error_cm"], 1.0, delta=0.01)
        self.assertAlmostEqual(s["mean_rel_error_pct"], 0.88, delta=0.01)

    def test_latency_mean_and_bound(self):
        rng = random.Random(0)
        xs = [lat.simulate_trial(rng, 80, phase_res=0) for _ in range(20000)]
        self.assertAlmostEqual(sum(xs) / len(xs), 100 + lat.echo_ms(80), delta=0.5)
        rng = random.Random(0)
        xi = [lat.simulate_trial(rng, 80, phase_res=1) for _ in range(20000)]  # default: integer-ms phases
        self.assertAlmostEqual(sum(xi) / len(xi), 99 + lat.echo_ms(80), delta=0.5)
        self.assertLessEqual(max(xs), 165.0)
        self.assertGreaterEqual(min(xs), 60.0 + lat.echo_ms(80))  # needs >= 2 fresh samples


class TestDetector(unittest.TestCase):
    def test_toy_example(self):
        cls2grp, syn, groups = det.load_groups()
        unm = set()
        gt = det._read(str(EX / "det_gt.csv"), False, cls2grp, syn, unm)
        pr = det._read(str(EX / "det_pred.csv"), True, cls2grp, syn, unm)
        rows = {r["group"]: r for r in det.evaluate(gt, pr, groups, n_boot=50, seed=0)}
        self.assertEqual((rows["people_vehicles"]["TP"], rows["people_vehicles"]["FP"]), (2, 1))
        self.assertEqual(rows["structures_navigation"]["TP"], 1)  # steps == stairs synonym
        self.assertEqual(rows["sidewalk_obstacles"]["TP"], 1)     # flower pot == potted plant
        self.assertEqual(rows["amenities_animals"]["TP"], 1)      # cat matches dog at group level
        rows_c = {r["group"]: r for r in det.evaluate(gt, pr, groups, level="class", n_boot=50, seed=0)}
        self.assertEqual(rows_c["amenities_animals"]["TP"], 0)

    def test_paper_class_thresholds(self):
        cls2grp, syn, groups = det.load_groups()
        unm = set()
        gt = det._read(str(EX / "det_gt.csv"), False, cls2grp, syn, unm)
        pr = det._read(str(EX / "det_pred.csv"), True, cls2grp, syn, unm)
        rows = {r["group"]: r for r in det.evaluate(gt, pr, groups, score_thr=0.35,
                                                    class_thr=det.PAPER_THRESHOLDS, n_boot=50)}
        self.assertEqual(rows["structures_navigation"]["TP"], 1)  # 0.09 >= 0.08 for steps

    def test_group_mapping_has_25_classes(self):
        cls2grp, _, groups = det.load_groups()
        self.assertEqual(len(cls2grp), 25)
        self.assertEqual(len(groups), 4)


if __name__ == "__main__":
    unittest.main()
