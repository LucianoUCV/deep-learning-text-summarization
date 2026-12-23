"""Integrity checks for the archived comparison. No network or GPU required."""
import unittest
from pathlib import Path

import numpy as np

from src.data import OUT, SIZES, load
from src.metrics import LABELS, METRICS, average, compare_gains, read_table, select_candidate
from src.review import review_plan, CATEGORIES


class ResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = load(OUT / "test-ids.json")
        cls.scores = {m: read_table(OUT / "test" / f"{m}.csv") for m in LABELS}

    def test_checkpoints(self):
        for name in ("bart", "t5"):
            log = load(OUT / f"{name}-training.json")
            self.assertEqual(len(log["losses"]), SIZES["train"] // 8)
            self.assertTrue(np.isfinite(log["losses"]).all())
            self.assertEqual(log["parameters"][0], 1179648)
            val = log["validation"]
            self.assertEqual(log["best_step"], int(min(val, key=val.get)))

    def test_validation_selection(self):
        result = select_candidate(read_table(OUT / "validation" / "means.csv"))
        self.assertEqual(load(Path("model/selection.json")), result)
        config = load(Path("model/adapter_config.json"))
        self.assertEqual(config["base_model_name_or_path"], "google-t5/t5-base")
        self.assertEqual(config["r"], 16)

    def test_alignment_and_means(self):
        for row in read_table(OUT / "test" / "means.csv"):
            model = row["model"]
            if model != "lead":
                texts = load(OUT / "test" / f"{model}.json")
                self.assertEqual(self.ids, list(texts))
                self.assertTrue(all(t.strip() for t in texts.values()))
            scores = self.scores[model]
            self.assertEqual(self.ids, [r["id"] for r in scores])
            means = average(model, scores)
            for k in (*METRICS, "words", "flagged", "n"):
                self.assertAlmostEqual(float(row[k]), means[k])

    def test_paired_contrasts(self):
        for r in read_table(OUT / "test" / "intervals.csv"):
            a, b = [self.scores[r[side]] for side in ("first", "second")]
            k = r["metric"]
            diff = [float(x[k])-float(y[k]) for x, y in zip(a, b, strict=True)]
            self.assertAlmostEqual(sum(diff)/len(diff), float(r["difference"]), delta=0.00000051)
            self.assertEqual(sum(v > 0 for v in diff), int(r["wins"]))

    def test_paired_gains(self):
        row, = read_table(OUT / "test" / "gains.csv")
        scores = dict(self.scores)
        scores["t5"] = scores["t5"][::-1]
        comparison = compare_gains(scores)
        for key, value in comparison.items():
            self.assertAlmostEqual(value, float(row[key]))
        self.assertAlmostEqual(comparison["difference"], 0.987207, places=6)
        self.assertAlmostEqual(comparison["low"], 0.415147, places=6)
        self.assertAlmostEqual(comparison["high"], 1.55454, places=6)

    def test_masked_labels(self):
        labels = read_table(OUT / "review.csv")
        self.assertEqual(len(labels), 300)
        self.assertEqual(len(set(r["id"] for r in labels)), 100)
        for label, item in zip(labels, review_plan(), strict=True):
            self.assertEqual((label["id"], label["case"]), (item["id"], item["case"]))
            self.assertIn(label["category"], CATEGORIES)
            self.assertIn(label["main_point"], ("yes", "no"))

    def test_review_diagnostics(self):
        rows = read_table(OUT / "review-counts.csv")
        for r in rows:
            self.assertEqual(sum(int(r[k]) for k in CATEGORIES), 100)
            self.assertEqual(int(r["errors"]), 100 - int(r["supported"]) - int(r["unclear"]))
            self.assertLessEqual(int(r["supported_omissions"]), int(r["main_omitted"]))
        for key, expected in (("errors", 45), ("errors_flagged", 2), ("errors_factkb_ge_099", 42)):
            self.assertEqual(sum(int(r[key]) for r in rows), expected)
