"""Cross-check the archived scores against story IDs and the reported contrasts."""
import csv
import json
import unittest

import numpy as np

from data import RESULTS, SIZES
from evaluate import METRICS


def rows(filename):
    with (RESULTS / filename).open() as f:
        return list(csv.DictReader(f))


class ArchivedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = json.loads((RESULTS / "ids.json").read_text())
        cls.scores = rows("scores.csv")

    def test_story_alignment(self):
        manifest = self.ids
        self.assertEqual(len(set(sum(manifest.values(), []))), sum(SIZES.values()))
        for model in ["base", "early", "tuned", "wide", "tuned43", "wide43", "tuned44", "wide44"]:
            pred = json.loads((RESULTS / f"{model}.json").read_text())
            self.assertEqual(list(pred), manifest["test"])
            self.assertTrue(all(s.strip() for s in pred.values()))
        keys = {(r["id"], r["model"], r["seed"]) for r in self.scores}
        self.assertEqual(len(keys), len(self.scores))
        self.assertEqual(len(keys), 12 * SIZES["test"])

    def test_summary_means(self):
        for result in rows("summary.csv"):
            group = [r for r in self.scores if r["model"] == result["model"]]
            self.assertEqual(len(group), int(result["n"]))
            self.assertEqual(sum(bool(r["missing_numbers"]) for r in group), int(result["flagged"]))
            for key in METRICS + ["words", "novel"]:
                mean = sum(float(r[key]) for r in group) / len(group)
                self.assertAlmostEqual(mean, float(result[key]), delta=0.000051)

    def test_paired_contrasts(self):
        # Reconstruct the means by story ID independently of the CSV row order.
        for contrast in rows("intervals.csv"):
            means = []
            for model in (contrast["first"], contrast["second"]):
                grouped = {key: [] for key in self.ids["test"]}
                for r in self.scores:
                    if r["model"] != model:
                        continue
                    if contrast["second"] == "early" and r["seed"] != "42":
                        continue
                    grouped[r["id"]].append(float(r[contrast["metric"]]))
                self.assertTrue(all(grouped.values()))
                means.append(np.array([np.mean(values) for values in grouped.values()]))
            difference = means[0] - means[1]
            self.assertAlmostEqual(difference.mean(), float(contrast["difference"]), delta=0.000051)
            self.assertEqual(int((difference > 0).sum()), int(contrast["wins"]))
