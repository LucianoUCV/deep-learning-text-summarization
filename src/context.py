"""Audit whether the adapter comparison varies with input truncation."""
import numpy as np
from transformers import AutoTokenizer

from src.data import OUT, SEED, fetch_model, read_split
from src.metrics import read_table, write_table
from src.train import SOURCE, source_text


def context_groups():
    rows = read_split("test")
    fits = []
    for model in ("bart", "t5"):
        tokenizer = AutoTokenizer.from_pretrained(fetch_model(model))
        texts = [source_text(model, r["article"]) for r in rows]
        lengths = tokenizer(texts, return_length=True, verbose=False).length
        fits.append(np.asarray(lengths) <= SOURCE)
    return rows, np.sum(fits, axis=0)


def context_comparison():
    rows, fits = context_groups()
    values = {}
    for model in ("bart-lora", "t5-lora"):
        scores = read_table(OUT / "test" / f"{model}.csv")
        assert [s["id"] for s in scores] == [r["id"] for r in rows]
        values[model] = np.array([float(r["rougeLsum"]) for r in scores])
    result = []
    for count, label in [(2, "both"), (1, "one"), (0, "neither")]:
        bart, t5 = [values[m][fits == count] for m in ("bart-lora", "t5-lora")]
        diff = bart - t5
        if not len(diff):
            continue
        draws = np.random.default_rng(SEED).integers(len(diff), size=(5000, len(diff)))
        lo, hi = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
        result.append(dict(fits=label, n=len(diff), bart=round(bart.mean(), 4),
                           t5=round(t5.mean(), 4), difference=round(diff.mean(), 4),
                           low=round(lo, 4), high=round(hi, 4)))
    write_table(OUT / "test" / "context.csv", result)
    return result


if __name__ == "__main__":
    print(context_comparison())
