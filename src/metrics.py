"""Per-article measurements and paired intervals."""
import csv
import hashlib
import re
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from nltk.tokenize.punkt import PunktSentenceTokenizer, load_punkt_params
from rouge_score.rouge_scorer import RougeScorer

from src.data import ROOT, OUT, SEED, load, save
from src.generate import CANDIDATES

PUNKT = "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/tokenizers/punkt_tab.zip"
ROUGE = ("rouge1", "rouge2", "rougeL", "rougeLsum")
METRICS = (*ROUGE, "factkb")
SCORER = RougeScorer(ROUGE, use_stemmer=True)
LABELS = {"lead": "Lead-3", "bart": "BART-base", "bart-lora": "BART + LoRA",
          "t5": "T5-base", "t5-lora": "T5 + LoRA", "cnn-bart": "BART-large-CNN"}


def splitter():
    archive = ROOT / "punkt_tab.zip"
    if not archive.exists():
        ROOT.mkdir(exist_ok=True)
        urlretrieve(PUNKT, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106":
        raise ValueError("Unexpected Punkt archive")
    with ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith("punkt_tab/english/"):
                z.extract(name, ROOT)
    return PunktSentenceTokenizer(load_punkt_params(ROOT / "punkt_tab/english"))


def numbers(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def lead_three(rows, punkt):
    return {r["id"]: " ".join(punkt.tokenize(r["article"])[:3]) for r in rows}


def rouge_scores(reference, text, punkt):
    candidate = "\n".join(s for line in text.splitlines() for s in punkt.tokenize(line))
    result = SCORER.score(reference, candidate)
    return {k: round(100 * v.fmeasure, 7) for k, v in result.items()}


def measure(rows, predictions, facts, punkt):
    ids = [row["id"] for row in rows]
    assert list(predictions) == list(facts) == ids and len(set(ids)) == len(rows)
    scores = []
    for r in rows:
        key = r["id"]
        text = predictions[key]
        assert text.strip() and 0 <= facts[key] <= 1
        flags = sorted(numbers(text) - numbers(r["article"]))
        scores.append(dict(id=key, **rouge_scores(r["highlights"], text, punkt),
                           factkb=facts[key], words=len(text.split()), missing=" ".join(flags)))
    return scores


def average(system, scores):
    means = {k: round(float(np.mean([float(r[k]) for r in scores])), 6)
             for k in (*METRICS, "words")}
    return dict(model=system, n=len(scores), **means,
                flagged=sum(bool(r["missing"]) for r in scores))


def select_candidate(validation):
    values = {r["model"]: r for r in validation}
    a, b = [values[key] for key in CANDIDATES]
    gap = abs(float(a["rougeLsum"]) - float(b["rougeLsum"]))
    metric = "factkb" if gap <= 0.5 else "rougeLsum"
    winner = max([a, b], key=lambda r: (float(r[metric]), float(r["rougeLsum"])))
    return dict(system=winner["model"], criterion=metric, split="validation")


def compare_gains(groups):
    """Compare within-family ROUGE-Lsum changes on the same articles."""
    models = ("t5-lora", "t5", "bart-lora", "bart")
    scores = {m: {r["id"]: float(r["rougeLsum"]) for r in groups[m]} for m in models}
    ids = [r["id"] for r in groups["lead"]]
    for m in models:
        assert len(groups[m]) == len(ids) and scores[m].keys() == scores["t5"].keys()
    tuned_t5, t5, tuned_bart, bart = (np.array([scores[m][i] for i in ids]) for m in models)
    gain_t5, gain_bart = tuned_t5 - t5, tuned_bart - bart
    difference = gain_t5 - gain_bart
    draws = np.random.default_rng(SEED).integers(len(ids), size=(5000, len(ids)), dtype=np.int32)
    low, high = np.percentile(difference[draws].mean(axis=1), [2.5, 97.5])
    return dict(n=len(ids), t5_gain=round(gain_t5.mean(), 6), bart_gain=round(gain_bart.mean(), 6),
                difference=round(difference.mean(), 6), low=round(low, 6), high=round(high, 6))


def intervals(groups):
    comparisons = [("bart-lora", "bart"), ("t5-lora", "t5"), ("bart-lora", "t5-lora"),
                   ("bart-lora", "lead"), ("t5-lora", "lead"),
                   ("bart-lora", "cnn-bart"), ("t5-lora", "cnn-bart")]
    ids = [r["id"] for r in groups["lead"]]
    values = {}
    for model, records in groups.items():
        by_id = {r["id"]: r for r in records}
        assert len(records) == len(by_id) == len(ids) and set(ids) == set(by_id)
        values[model] = np.array([[float(by_id[i][k]) for k in METRICS] for i in ids])
    draws = np.random.default_rng(SEED).integers(len(ids), size=(5000, len(ids)), dtype=np.int32)
    result = []
    for a, b in comparisons:
        for k, diff in zip(METRICS, (values[a] - values[b]).T, strict=True):
            lo, hi = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
            result.append(dict(first=a, second=b, metric=k, difference=round(diff.mean(), 6),
                               low=round(lo, 6), high=round(hi, 6), wins=int((diff > 0).sum())))
    return result
