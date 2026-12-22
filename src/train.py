"""Fit equal-size decoder adapters and select by validation cross-entropy."""
import argparse
from time import perf_counter

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, set_seed

from src.data import ROOT, OUT, MODELS, SEED, fetch_model, read_split, save

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
SOURCE, TARGET, BATCH = 512, 128, 8
RANK = {"bart": 32, "t5": 16}
MODULES = {
    "bart": r".*decoder\.layers\.\d+\.(self_attn|encoder_attn)\.(q_proj|v_proj)",
    "t5": r".*decoder\.block\.\d+\.layer\.[01]\.(SelfAttention|EncDecAttention)\.(q|v)",
}


def base_model(name):
    return AutoModelForSeq2SeqLM.from_pretrained(fetch_model(name), attn_implementation="eager")


def make_adapter(name):
    rank = RANK[name]
    config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=rank, lora_alpha=2 * rank,
                        lora_dropout=0.05, target_modules=MODULES[name], bias="none")
    model = get_peft_model(base_model(name), config)
    model.peft_config["default"].base_model_name_or_path = MODELS[name][0]
    model.peft_config["default"].revision = MODELS[name][1]
    assert model.get_nb_trainable_parameters()[0] == 1179648
    return model.to(DEVICE)


def source_text(name, text):
    return "summarize: " + text if name == "t5" else text


def training_tensors(name, rows, tokenizer):
    parts = []
    for i in range(0, len(rows), 256):
        group = rows[i:i + 256]
        x = tokenizer([source_text(name, r["article"]) for r in group], max_length=SOURCE,
                      truncation=True, padding="max_length", return_tensors="pt")
        y = tokenizer([r["highlights"] for r in group], max_length=TARGET,
                      truncation=True, padding="max_length", return_tensors="pt").input_ids
        parts.append({"input_ids": x.input_ids, "attention_mask": x.attention_mask,
                      "labels": y.masked_fill(y == tokenizer.pad_token_id, -100)})
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def batch(data, start):
    return {k: v[start:start + BATCH].to(DEVICE) for k, v in data.items()}


@torch.no_grad()
def validation_loss(model, data):
    model.eval()
    total, tokens = 0.0, 0
    for i in range(0, len(data["labels"]), BATCH):
        n = int((data["labels"][i:i+BATCH] != -100).sum())
        total += model(**batch(data, i), use_cache=False).loss.item() * n
        tokens += n
    model.train()
    return total / tokens


def fit(name):
    set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(fetch_model(name))
    model = make_adapter(name)
    print(name, DEVICE, model.get_nb_trainable_parameters(), flush=True)
    data = training_tensors(name, read_split("train"), tok)
    valid = training_tensors(name, read_split("validation"), tok)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.0003, weight_decay=0.01, foreach=False)
    steps = len(data["labels"]) // BATCH
    warmup = steps // 20
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min((i + 1) / warmup, (steps - i) / (steps - warmup + 1)))
    log = dict(name=name, seed=SEED, rank=RANK[name], device=DEVICE, torch=torch.__version__,
               parameters=model.get_nb_trainable_parameters(), losses=[], validation={})
    best = float("inf")
    start = perf_counter()
    model.train()
    for i in range(steps + 1):
        if i % 500 == 0:
            val = validation_loss(model, valid)
            log["validation"][i] = val
            if i and val < best:
                best = val
                log["best_step"] = i
                model.save_pretrained(ROOT / f"study-{name}", save_embedding_layers=False)
            log["seconds"] = round(perf_counter() - start, 1)
            save(OUT / f"{name}-training.json", log)
            print(name, i, "validation", val, log["seconds"], flush=True)
        if i == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch(data, i * BATCH), use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        log["losses"].append(loss.item())
        if i % 50 == 0:
            print(name, i + 1, round(loss.item(), 4), round(perf_counter()-start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=RANK)
    fit(parser.parse_args().name)
