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
    scores = {m: {r["id"]: r for r in read_table(OUT / "test" / f"{m}.csv")}
              for m in REVIEW_MODELS}
    fields = (*CATEGORIES, "main_omitted", "supported_omissions", "errors",
              "errors_flagged", "errors_factkb_ge_099")
    totals = {m: dict.fromkeys(fields, 0) for m in REVIEW_MODELS}
    for record, item in zip(labels, review_plan(), strict=True):
        assert record["case"] == item["case"] and record["id"] == item["id"]
        assert record["main_point"] in ("yes", "no")
        category = record["category"]
        assert category in CATEGORIES
        omitted = record["main_point"] == "no"
        counts = totals[item["model"]]
        counts[category] += 1
        counts["main_omitted"] += int(omitted)
        counts["supported_omissions"] += int(omitted and category == "supported")
        if category not in ("supported", "unclear"):
            score = scores[item["model"]][item["id"]]
            counts["errors"] += 1
            counts["errors_flagged"] += int(bool(score["missing"]))
            counts["errors_factkb_ge_099"] += int(float(score["factkb"]) >= 0.99)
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
