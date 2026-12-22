"""Mask the model names for a paired review against the complete articles."""
import argparse

import numpy as np

from src.data import OUT, SEED, load, read_split
from src.metrics import write_table, read_table

REVIEW_MODELS = ("bart-lora", "t5-lora", "cnn-bart")
CATEGORIES = ("supported", "entity", "number", "time", "relation", "unsupported", "unclear")


def review_plan():
    rng = np.random.default_rng(SEED)
    ids = load(OUT / "test-ids.json")
    for n, index in enumerate(rng.choice(len(ids), 100, replace=False), 1):
        for letter, model in zip("ABC", rng.permutation(REVIEW_MODELS), strict=True):
            yield dict(case=f"{n:03}{letter}", id=ids[index], model=str(model))


def show_cases(first, last):
    rows = {r["id"]: r for r in read_split("test")}
    predictions = {name: load(OUT / "test" / f"{name}.json") for name in REVIEW_MODELS}
    for item in review_plan():
        label, key = item["case"], item["id"]
        if first <= int(label[:3]) <= last:
            if label[-1] == "A":
                print("\nSource", label[:3], "\n", rows[key]["article"])
            print("\n", label, predictions[item["model"]][key])


def review_totals():
    labels = read_table(OUT / "review.csv")
    totals = {m: dict.fromkeys(CATEGORIES, 0) for m in REVIEW_MODELS}
    for record, item in zip(labels, review_plan(), strict=True):
        assert record["case"] == item["case"] and record["id"] == item["id"]
        totals[item["model"]][record["category"]] += 1
    write_table(OUT / "review-counts.csv", [dict(model=m, **v) for m, v in totals.items()])
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs=2, type=int)
    args = parser.parse_args()
    if args.cases:
        show_cases(*args.cases)
    else:
        print(review_totals())
