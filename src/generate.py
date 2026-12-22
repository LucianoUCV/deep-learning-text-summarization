"""Generate aligned summaries, with a resumable cache for long evaluation runs."""
from time import perf_counter

from peft import PeftModel
import torch
from transformers import AutoTokenizer

from src.data import ROOT, OUT, fetch_model, load, save
from src.train import DEVICE, SOURCE, TARGET, base_model, source_text

SYSTEMS = {
    "bart": ("bart", False), "t5": ("t5", False),
    "bart-lora": ("bart", True), "t5-lora": ("t5", True),
    "cnn-bart": ("cnn-bart", False),
}
CANDIDATES = ("bart-lora", "t5-lora")
BEAMS = 4
DECODE_BATCH = 32


def load_generator(system, adapter_dir=None):
    name, adapted = SYSTEMS[system]
    tokenizer = AutoTokenizer.from_pretrained(fetch_model(name))
    model = base_model(name)
    model.generation_config.min_length = 0
    if adapted:
        model = PeftModel.from_pretrained(model, adapter_dir or ROOT / f"study-{name}")
        model = model.merge_and_unload()
    return name, tokenizer, model.to(DEVICE).eval()


@torch.inference_mode()
def summarize(articles, generator, beams=BEAMS):
    name, tokenizer, model = generator
    encoded = tokenizer([source_text(name, t) for t in articles], max_length=SOURCE,
                        truncation=True, padding="max_length", return_tensors="pt").to(DEVICE)
    output = model.generate(**encoded, num_beams=beams, do_sample=False, early_stopping=False,
                            length_penalty=1.0, min_new_tokens=16,
                            max_new_tokens=TARGET, no_repeat_ngram_size=3)
    return [s.strip() for s in tokenizer.batch_decode(output, skip_special_tokens=True,
                                                       clean_up_tokenization_spaces=False)]


def predict(rows, system, stage, beams=BEAMS):
    path = OUT / stage / f"{system}.json"
    ids = [r["id"] for r in rows]
    if path.exists():
        predictions = load(path)
        assert list(predictions) == ids and all(predictions.values())
        return predictions
    partial = ROOT / "pending" / stage / f"{system}.json"
    predictions = load(partial) if partial.exists() else {}
    assert list(predictions) == ids[:len(predictions)]
    generator = load_generator(system)
    start = perf_counter()
    for i in range(len(predictions), len(rows), DECODE_BATCH):
        batch = rows[i:i + DECODE_BATCH]
        texts = summarize([r["article"] for r in batch], generator, beams)
        assert all(texts)
        predictions.update((r["id"], text) for r, text in zip(batch, texts, strict=True))
        save(partial, predictions)
        print(stage, system, len(predictions), round(perf_counter()-start, 1), flush=True)
    save(path, predictions)
    partial.unlink(missing_ok=True)
    return predictions
