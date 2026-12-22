import unittest

from evaluate import SCORER, novel_bigrams, numbers, splitter, trim_fragment
from data import sample, read


class EvaluationTests(unittest.TestCase):
    def test_exact_match(self):
        text = "The road closed on Monday.\nTraffic resumed on Tuesday."
        for score in SCORER.score(text, text).values():
            self.assertAlmostEqual(score.fmeasure, 1)

    def test_overlap_can_miss_a_reversal(self):
        correct = "Liverpool beat Chelsea 2-1."
        reversed_result = "Chelsea beat Liverpool 2-1."
        self.assertEqual(SCORER.score(correct, reversed_result)["rouge1"].fmeasure, 1)
        self.assertEqual(numbers(correct), numbers(reversed_result))

    def test_number_format(self):
        self.assertEqual(numbers("12,300 tickets cost $4.50 each."), {"12300", "4.50"})

    def test_bigrams(self):
        self.assertEqual(novel_bigrams("one two three", "One, two four"), 50)

    def test_trim_preserves_complete_sentences(self):
        tok = splitter()
        self.assertEqual(trim_fragment("School opens. The next", tok), "School opens.")
        self.assertEqual(trim_fragment("School opens. It closes.", tok), "School opens. It closes.")
        self.assertEqual(trim_fragment("School opens", tok), "School opens")

    def test_test_order(self):
        self.assertEqual(sample("test"), read("test"))


if __name__ == "__main__":
    unittest.main()
