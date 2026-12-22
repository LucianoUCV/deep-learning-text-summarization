import unittest

from src.data import OUT, SIZES, load
from src.train import RANK, source_text


class DesignTests(unittest.TestCase):
    def test_partitions(self):
        used = set()
        excluded = load(OUT / "excluded.json")
        for split, size in SIZES.items():
            ids = set(load(OUT / f"{split}-ids.json"))
            self.assertEqual(len(ids), size)
            self.assertFalse(used & ids)
            self.assertFalse(ids.intersection(excluded.get(split, [])))
            used.update(ids)

    def test_decoder_parameters(self):
        for model, depth in [("bart", 6), ("t5", 12)]:
            count = depth * 2 * 2 * (768 + 768) * RANK[model]
            self.assertEqual(count, 1179648)

    def test_task_prefix(self):
        self.assertEqual(source_text("t5", "Article"), "summarize: Article")
        self.assertEqual(source_text("bart", "Article"), "Article")
