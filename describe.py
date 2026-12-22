"""Measure truncation before training and check split integrity."""
import re

import numpy as np
from transformers import AutoTokenizer

from data import MODEL, SIZES, read
from evaluate import novel_bigrams, save_csv, splitter
from train import SOURCE, TARGET


def reference_coverage(rows, tokenizer):
    """Mean fraction of reference word pairs found verbatim in each source window."""
    punkt = splitter()
    articles = [r["article"] for r in rows]
    windows = {"Lead-3": [" ".join(punkt.tokenize(s)[:3]) for s in articles]}
    for cap in (128, 256, SOURCE, 512, 640, 768, 896, 1024):
        ids = tokenizer(articles, max_length=cap, truncation=True).input_ids
        windows[str(cap)] = tokenizer.batch_decode(ids, skip_special_tokens=True,
                                                   clean_up_tokenization_spaces=False)
    windows["Full article"] = articles
    results = []
    for window, texts in windows.items():
        coverage = [100 - novel_bigrams(text, row["highlights"])
                    for text, row in zip(texts, rows, strict=True)]
        results.append(dict(window=window, coverage=round(np.mean(coverage), 4)))
    save_csv("coverage.csv", results)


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
    reference_coverage(read("test"), tokenizer)


if __name__ == "__main__":
    describe()
