"""One pass over the sampled articles, with validation at fixed intervals."""
import argparse
import json
from time import perf_counter

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoTokenizer, BartForConditionalGeneration, set_seed

from data import MODEL, RESULTS, SEED, read

SOURCE = 384
TARGET = 96
BATCH = 8
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def backbone():
    return BartForConditionalGeneration.from_pretrained(MODEL, attn_implementation="eager")


def adapter(rank):
    config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM, r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
        target_modules=r".*decoder\.layers\.\d+\.(self_attn|encoder_attn)\.(q_proj|v_proj)",
        bias="none",
    )
    model = get_peft_model(backbone(), config)
    assert model.get_nb_trainable_parameters()[0] == 24 * 2 * 768 * rank
    return model.to(DEVICE)


def encode(rows, tokenizer):
    def tokens(key, limit):
        return tokenizer([r[key] for r in rows], truncation=True, max_length=limit,
                         padding="max_length", return_tensors="pt")
    x = tokens("article", SOURCE)
    y = tokens("highlights", TARGET).input_ids
    return dict(input_ids=x.input_ids, attention_mask=x.attention_mask,
                labels=y.masked_fill(y == tokenizer.pad_token_id, -100))


def batch(data, start):
    return {k: v[start:start + BATCH].to(DEVICE) for k, v in data.items()}


@torch.no_grad()
def validate(model, data):
    model.eval()
    total = 0
    count = 0
    for i in range(0, len(data["labels"]), BATCH):
        n = int((data["labels"][i:i+BATCH] != -100).sum())
        total += model(**batch(data, i), use_cache=False).loss.item() * n
        count += n
    return total / count


def train(rank=8, seed=SEED):
    prefix = "" if rank == 8 else f"r{rank}-"
    if seed != SEED:
        prefix = f"s{seed}-" + prefix
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    train_data = encode(read("train"), tok)
    val_data = encode(read("validation"), tok)
    model = adapter(rank)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.0005, weight_decay=0.01, foreach=False)
    steps = len(train_data["labels"]) // BATCH
    lr = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min((i + 1) / 32, (steps - i) / (steps - 31)))
    run = dict(seed=seed, rank=rank, device=DEVICE, torch=torch.__version__, steps=steps,
               parameters=model.get_nb_trainable_parameters(), validation={}, losses=[])
    print(DEVICE, run["parameters"], flush=True)
    start = perf_counter()
    for step in range(steps + 1):
        if step % 64 == 0 or step == steps:
            loss = validate(model, val_data)
            run["validation"][step] = loss
            run["seconds"] = perf_counter() - start
            print(f"{step}: validation {loss:.4f}, {run['seconds']:.1f}s", flush=True)
            if step:
                model.save_pretrained(f"cache/{prefix}step-{step}", save_embedding_layers=False)
            (RESULTS / f"{prefix}training.json").write_text(json.dumps(run, indent=2) + "\n")
            model.train()
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch(train_data, step * BATCH), use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        lr.step()
        run["losses"].append(loss.item())
        if step % 16 == 0:
            print(f"update {step+1}: {loss.item():.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, choices=[8, 32], default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train(args.rank, args.seed)
