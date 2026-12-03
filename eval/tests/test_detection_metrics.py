"""Stdlib unit tests: python -m unittest discover -s eval/tests -t ."""
import unittest

from eval.detection.common import iou, position, class_aware_nms
from eval.detection.metrics import average_precision, ap_table, counts_at_operating_point, prf, class_agnostic_recall
from eval.detection.production_policy import passes_production_filter, apply_operating_point
from eval.detection.evaluate import evaluate_one
from eval.detection.common import load_mapping


def _gt(boxes, w=100, h=100, file="a.jpg"):
    return {"file": file, "width": w, "height": h, "source": "t", "boxes": [{"cls": c, "orig": c, "bbox": b} for c, b in boxes]}


def _pr(boxes, w=100, h=100, file="a.jpg"):
    return {"file": file, "width": w, "height": h, "infer_ms": 10.0,
            "boxes": [{"cls": c, "raw": c, "conf": s, "bbox": b} for c, s, b in boxes]}


class TestMetrics(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 15, 10]), 50 / 150)
        self.assertEqual(iou([0, 0, 1, 1], [2, 2, 3, 3]), 0.0)

    def test_position_matches_server_thresholds(self):
        self.assertEqual(position([0, 0, 64, 10], 100), "left")     # cx 32
        self.assertEqual(position([0, 0, 66, 10], 100), "center")   # cx 33
        self.assertEqual(position([0, 0, 134, 10], 100), "center")  # cx 67
        self.assertEqual(position([0, 0, 136, 10], 200), "center")
        self.assertEqual(position([60, 0, 76, 10], 100), "right")   # cx 68

    def test_ap_perfect_and_half(self):
        self.assertAlmostEqual(average_precision([(0.9, True), (0.8, True)], 2), 1.0)
        # one TP then one FP, 2 GT -> recall caps at 0.5: AP = 51/101
        self.assertAlmostEqual(average_precision([(0.9, True), (0.8, False)], 2), 51 / 101)
        # FP ranked first: precision 0.5 at recall 1.0 envelope -> 0.5
        self.assertAlmostEqual(average_precision([(0.9, False), (0.8, True)], 1), 0.5)

    def test_ap_table_iou_range(self):
        gt = {"images": [_gt([("car", [0, 0, 10, 10])])]}
        # IoU = 0.81 -> TP for thresholds 0.50..0.80 (7 of 10)
        pr = {"images": [_pr([("car", 0.9, [0, 0, 10, 9 * 0.9])])]}
        v = iou([0, 0, 10, 10], [0, 0, 10, 8.1])
        t = ap_table(gt, pr, ["car"])
        self.assertAlmostEqual(t["car"]["AP50"], 1.0)
        n_pass = sum(1 for k in range(10) if v >= 0.5 + 0.05 * k - 1e-12)
        self.assertAlmostEqual(t["car"]["AP50_95"], n_pass / 10)

    def test_class_aware_and_duplicates(self):
        gt = {"images": [_gt([("car", [0, 0, 10, 10]), ("person", [50, 50, 60, 60])])]}
        pr = {"images": [_pr([("car", 0.9, [0, 0, 10, 10]), ("car", 0.8, [0, 0, 10, 10]),  # duplicate -> FP
                              ("dog", 0.9, [50, 50, 60, 60])])]}                            # wrong class -> FP + FN
        c = counts_at_operating_point(gt, pr, ["car", "person", "dog"])
        self.assertEqual((c["car"]["tp"], c["car"]["fp"], c["car"]["fn"]), (1, 1, 0))
        self.assertEqual(c["person"]["fn"], 1)
        self.assertEqual(c["dog"]["fp"], 1)
        found, total = class_agnostic_recall(gt, pr, ["car", "person", "dog"])
        self.assertEqual((found, total), (2, 2))

    def test_ignore_regions(self):
        gt = {"images": [_gt([(None, [0, 0, 10, 10])])]}
        pr = {"images": [_pr([("car", 0.9, [0, 0, 10, 10])])]}
        self.assertEqual(counts_at_operating_point(gt, pr, ["car"], use_ignore=False)["car"]["fp"], 1)
        self.assertEqual(counts_at_operating_point(gt, pr, ["car"], use_ignore=True)["car"]["fp"], 0)

    def test_prf(self):
        self.assertEqual(prf(1, 1, 1), (0.5, 0.5, 0.5))
        self.assertEqual(prf(0, 0, 3)[2], 0.0)

    def test_nms_merges_synonyms(self):
        b = class_aware_nms([{"cls": "stairs", "conf": 0.2, "bbox": [0, 0, 10, 10]},
                             {"cls": "stairs", "conf": 0.1, "bbox": [0, 0, 10, 9]},
                             {"cls": "door", "conf": 0.3, "bbox": [0, 0, 10, 10]}])
        self.assertEqual(sorted((x["cls"], x["conf"]) for x in b), [("door", 0.3), ("stairs", 0.2)])


class TestProductionPolicy(unittest.TestCase):
    def test_thresholds(self):
        self.assertFalse(passes_production_filter("car", 0.34, [0, 0, 50, 50], 100, 100))
        self.assertTrue(passes_production_filter("car", 0.35, [0, 0, 50, 50], 100, 100))
        self.assertFalse(passes_production_filter("stop sign", 0.45, [0, 0, 50, 50], 100, 100))
        self.assertTrue(passes_production_filter("stairs", 0.10, [0, 50, 50, 100], 100, 100))
        # tiny + high in frame + low conf hazard -> dropped
        self.assertFalse(passes_production_filter("stairs", 0.10, [0, 0, 10, 10], 100, 100))

    def test_end_to_end(self):
        mapping = load_mapping()
        gt = {"images": [_gt([("car", [0, 0, 30, 30]), ("stairs", [40, 60, 80, 100])], file="x.jpg"),
                         _gt([("person", [70, 10, 90, 90])], file="y.jpg")]}
        pr = {"model": "fake", "device": "cpu", "imgsz": 640, "images": [
            _pr([("car", 0.9, [1, 1, 30, 30]), ("stairs", 0.1, [40, 61, 80, 100])], file="x.jpg"),
            _pr([("person", 0.2, [70, 10, 90, 90])], file="y.jpg")]}
        pr["images"][0]["boxes"][1]["raw"] = "steps"
        r = evaluate_one(gt, pr, mapping, "production", False)
        self.assertAlmostEqual(r["mAP50_all"], 1.0)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (2, 0, 1))  # person below 0.35 at operating point
        self.assertEqual(r["direction"]["n"], 2)
        self.assertAlmostEqual(r["direction"]["acc"], 1.0)
        op = apply_operating_point(pr, "global", 0.15)
        self.assertEqual(sum(len(i["boxes"]) for i in op["images"]), 2)


if __name__ == "__main__":
    unittest.main()
