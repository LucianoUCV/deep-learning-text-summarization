"""Measure how much of each split fits each tokenizer's context."""
import numpy as np
from transformers import AutoTokenizer

from src.data import SIZES, OUT, read_split, fetch_model
from src.metrics import write_table
from src.train import SOURCE, TARGET, source_text


def measure_lengths():
    results = []
    for model in ("bart", "t5"):
        tokenizer = AutoTokenizer.from_pretrained(fetch_model(model))
        for split in SIZES:
            rows = read_split(split)
            for key, limit in (("article", SOURCE), ("highlights", TARGET)):
                texts = [source_text(model, r[key]) if key == "article" else r[key] for r in rows]
                lengths = []
                for i in range(0, len(texts), 256):
                    lengths.extend(tokenizer(texts[i:i+256], return_length=True, verbose=False).length)
                results.append(dict(model=model, split=split, field=key, n=len(rows),
                                    words=round(np.mean([len(r[key].split()) for r in rows]), 2),
                                    median=np.median(lengths), limit=limit,
                                    truncated=int(np.sum(np.array(lengths) > limit))))
                print(model, split, key, flush=True)
    write_table(OUT / "lengths.csv", results)


if __name__ == "__main__":
    measure_lengths()
