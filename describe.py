"""Measure truncation before training and check split integrity."""
import re

import numpy as np
from transformers import AutoTokenizer

from data import MODEL, SIZES, read
from evaluate import save_csv
from train import SOURCE, TARGET


def describe():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    summary = []
    articles = {}
    for split in SIZES:
        rows = read(split)
        articles[split] = {re.sub(r"\s+", " ", r["article"].strip().lower()) for r in rows}
        for field, cap in [("article", SOURCE), ("highlights", TARGET)]:
            texts = [r[field] for r in rows]
            lengths = np.array(tokenizer(texts, return_length=True, verbose=False).length)
            summary.append(dict(split=split, field=field, n=len(rows),
                                words=round(np.mean([len(s.split()) for s in texts]), 2),
                                median=np.median(lengths), p90=round(np.percentile(lengths, 90), 1),
                                limit=cap, truncated=int((lengths > cap).sum())))
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        print(a, b, "shared articles", len(articles[a] & articles[b]))
    save_csv("lengths.csv", summary)


if __name__ == "__main__":
    describe()
