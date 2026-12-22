import unittest
from unittest.mock import patch

from nltk.tokenize import PunktSentenceTokenizer

from app.__main__ import present, selected_model
from src.metrics import LABELS, METRICS, intervals, lead_three, measure, numbers, rouge_scores
from src.metrics import select_candidate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.punkt = PunktSentenceTokenizer()

    def test_lead_three(self):
        rows = [dict(id="a", article="First lead. Next event. Third item. Fourth topic.")]
        self.assertEqual(lead_three(rows, self.punkt)["a"], "First lead. Next event. Third item.")

    def test_perfect_rouge(self):
        text = "They won the cup.\nTickets sold out."
        for value in rouge_scores(text, text, self.punkt).values():
            self.assertAlmostEqual(value, 100)

    def test_summary_boundaries(self):
        result = rouge_scores("First team won.\nFans celebrated.",
                              "Fans celebrated.\nFirst team won.", self.punkt)
        self.assertGreater(result["rougeLsum"], result["rougeL"])

    def test_reversed_claim(self):
        result = rouge_scores("X defeated Y.", "Y defeated X.", self.punkt)
        self.assertAlmostEqual(result["rouge1"], 100)
        self.assertLess(result["rouge2"], 100)

    def test_alignment(self):
        rows = [dict(id="abc", article="Facts", highlights="Facts")]
        with self.assertRaises(AssertionError):
            measure(rows, {"abc": "Facts"}, {"xyz": 0.9}, self.punkt)

    def test_number_format(self):
        self.assertEqual(numbers("£2,500 and 3.14%"), {"2500", "3.14"})

    def test_model_choice(self):
        scores = [dict(model="bart-lora", rougeLsum=40.5, factkb=0.8),
                  dict(model="t5-lora", rougeLsum=40, factkb=0.9),
                  dict(model="cnn-bart", rougeLsum=55, factkb=0.999)]
        self.assertEqual(select_candidate(scores)["system"], "t5-lora")
        scores[0]["rougeLsum"] = 40.51
        self.assertEqual(select_candidate(scores)["system"], "bart-lora")

    def test_paired_by_id(self):
        groups = {name: [dict(id=key, **dict.fromkeys(METRICS, value))
                         for key, value in [("a", 0.1), ("b", 0.7)]] for name in LABELS}
        groups["t5"].reverse()
        self.assertTrue(all(c["low"] == c["high"] == 0 for c in intervals(groups)))

    def test_external_checkpoint_cannot_serve(self):
        with patch("app.__main__.load", return_value={"system": "cnn-bart"}):
            with self.assertRaises(ValueError):
                selected_model()

    def test_whitespace(self):
        self.assertEqual(present("About 3.14 million .\nNext."), "About 3.14 million. Next.")
