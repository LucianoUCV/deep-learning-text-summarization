"""Score paired test predictions, including the two extraction controls."""
import csv
import hashlib
import json
import re
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from nltk.tokenize.punkt import PunktSentenceTokenizer, load_punkt_params
from rouge_score.rouge_scorer import RougeScorer

from data import DATA, RESULTS, SEED, read

PUNKT = "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/tokenizers/punkt_tab.zip"
METRICS = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
SCORER = RougeScorer(METRICS, use_stemmer=True)
LABELS = {"lead": "Lead-3", "base": "BART-base", "early": "Rank 8 (512)",
          "tuned": "Rank 8", "wide": "Rank 32", "prefix": "Matched prefix"}


def splitter():
    archive = DATA.parent / "punkt_tab.zip"
    if not archive.exists():
        urlretrieve(PUNKT, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106":
        raise ValueError("Unexpected Punkt archive")
    with ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith("punkt_tab/english/"):
                z.extract(name, DATA.parent)
    return PunktSentenceTokenizer(load_punkt_params(DATA.parent / "punkt_tab/english"))


def numbers(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def novel_bigrams(article, summary):
    def pairs(text):
        words = re.findall(r"[a-z0-9]+", text.lower())
        return list(zip(words, words[1:]))
    seen = set(pairs(article))
    predicted = pairs(summary)
    return 100 * sum(p not in seen for p in predicted) / max(1, len(predicted))


def score(row, prediction, tokenizer):
    reference = row["highlights"]
    hypothesis = "\n".join(tokenizer.tokenize(prediction))
    rouge = SCORER.score(reference, hypothesis)
    return {**{k: 100 * v.fmeasure for k, v in rouge.items()},
            "words": len(prediction.split()),
            "novel": novel_bigrams(row["article"], prediction),
            "missing_numbers": " ".join(sorted(numbers(prediction) - numbers(row["article"])))}


def save_csv(name, rows):
    with (RESULTS / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(scores):
    avg, intervals = [], []
    arrays = {}
    for model in LABELS:
        group = [r for r in scores if r["model"] == model]
        arrays[model] = np.array([[r[k] for k in METRICS] for r in group])
        means = {k: round(float(np.mean([r[k] for r in group])), 4)
                 for k in METRICS + ["words", "novel"]}
        avg.append(dict(model=model, **means, flagged=sum(bool(r["missing_numbers"]) for r in group)))
    save_csv("summary.csv", avg)
    n = len(arrays["lead"])
    samples = np.random.default_rng(SEED).integers(n, size=(5000, n))
    for a, b in [("tuned", "base"), ("tuned", "early"), ("tuned", "lead"),
                 ("tuned", "prefix"), ("wide", "tuned"), ("wide", "lead")]:
        diff = arrays[a] - arrays[b]
        for j, metric in enumerate(METRICS):
            delta = diff[:, j]
            low, high = np.percentile(delta[samples].mean(axis=1), [2.5, 97.5])
            intervals.append(dict(first=a, second=b, metric=metric,
                                  difference=round(delta.mean(), 4), low=round(low, 4),
                                  high=round(high, 4), wins=int((delta > 0).sum())))
    save_csv("intervals.csv", intervals)


def evaluate():
    test = read("test")
    ids = [r["id"] for r in test]
    assert ids == json.loads((RESULTS / "ids.json").read_text())["test"]
    tokenizer = splitter()
    predictions = {}
    for model in ("base", "early", "tuned", "wide"):
        pred = json.loads((RESULTS / f"{model}.json").read_text())
        assert list(pred) == ids and all(s.strip() for s in pred.values())
        predictions[model] = pred
    scores = []
    for row in test:
        key = row["id"]
        texts = {m: pred[key] for m, pred in predictions.items()}
        texts["lead"] = " ".join(tokenizer.tokenize(row["article"])[:3])
        # Copy exactly as many whitespace-separated words as rank 8 generated.
        texts["prefix"] = " ".join(row["article"].split()[:len(texts["tuned"].split())])
        for name in LABELS:
            scores.append(dict(id=key, model=name, **score(row, texts[name], tokenizer)))
    save_csv("scores.csv", scores)
    aggregate(scores)
    print((RESULTS / "summary.csv").read_text())


if __name__ == "__main__":
    evaluate()
