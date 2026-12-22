"""Generate one summary per test story with each fixed BART checkpoint."""
import argparse
import json
from time import perf_counter

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from data import MODEL, RESULTS, read
from train import DEVICE, SOURCE, TARGET, backbone

CHECKPOINTS = {
    "base": None,
    "early": "cache/step-64",
    "tuned": "cache/step-512",
    "wide": "cache/r32-step-512",
}
for seed in (43, 44):
    CHECKPOINTS[f"tuned{seed}"] = f"cache/s{seed}-step-512"
    CHECKPOINTS[f"wide{seed}"] = f"cache/s{seed}-r32-step-512"
DECODE_BATCH = 32


def load_model(path=None):
    model = backbone()
    if path:
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
    return model.to(DEVICE).eval()


@torch.inference_mode()
def summarize(articles, model, tokenizer):
    x = tokenizer(articles, truncation=True, max_length=SOURCE, padding="max_length",
                  return_tensors="pt").to(DEVICE)
    output = model.generate(**x, num_beams=1, do_sample=False, early_stopping=False,
                            min_new_tokens=16, max_new_tokens=TARGET, no_repeat_ngram_size=3)
    return tokenizer.batch_decode(output, skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)


def generate(names=None):
    test = read("test")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    for name in names or CHECKPOINTS:
        path = CHECKPOINTS[name]
        model = load_model(path)
        start = perf_counter()
        predictions = {}
        for i in range(0, len(test), DECODE_BATCH):
            rows = test[i:i + DECODE_BATCH]
            outputs = summarize([r["article"] for r in rows], model, tokenizer)
            predictions.update({r["id"]: s.strip() for r, s in zip(rows, outputs)})
            print(name, len(predictions), round(perf_counter() - start, 1), flush=True)
        (RESULTS / f"{name}.json").write_text(json.dumps(predictions, indent=2) + "\n")
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=CHECKPOINTS)
    generate(parser.parse_args().models)
