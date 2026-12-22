"""Source consistency screening with Feng et al.'s FactKB classifier."""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from huggingface_hub import hf_hub_download

from src.data import ROOT
from src.train import DEVICE

CHECKER = "bunsenfeng/FactKB", "d56496a37c37331ed7c76df8af9a0a510ea7b28b"
ROBERTA = "FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b"


def fetch_checker():
    for (repo, rev), folder, files in [
        (ROBERTA, "roberta", ["config.json", "merges.txt", "vocab.json", "tokenizer.json",
                              "tokenizer_config.json"]),
        (CHECKER, "factkb", ["config.json", "pytorch_model.bin"]),
    ]:
        for name in files:
            if not (ROOT / folder / name).exists():
                hf_hub_download(repo, name, revision=rev, local_dir=ROOT / folder)


def checker():
    fetch_checker()
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "roberta")
    model = AutoModelForSequenceClassification.from_pretrained(
        ROOT / "factkb", num_labels=2, weights_only=True)
    return tokenizer, model.to(DEVICE).eval()


@torch.inference_mode()
def consistency(rows, predictions, tokenizer, model):
    scores = {}
    for i in range(0, len(rows), 16):
        batch = rows[i:i + 16]
        pairs = [(predictions[r["id"]], r["article"]) for r in batch]
        inputs = tokenizer(pairs, padding="max_length", max_length=512, truncation=True,
                           return_tensors="pt").to(DEVICE)
        values = torch.softmax(model(**inputs).logits, dim=1)[:, 1].tolist()
        scores.update((r["id"], round(s, 7)) for r, s in zip(batch, values, strict=True))
    return scores


if __name__ == "__main__":
    fetch_checker()
