"""Model revisions and deterministic CNN/DailyMail samples."""
import json
from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq

ROOT = Path("cache")
DATA = ROOT / "cnn"
OUT = Path("results/study")
DATA_REV = "96df5e686bee6baa90b8bee7c28b81fa3fa6223d"
MODELS = {
    "bart": ("facebook/bart-base", "aadd2ab0ae0c8268c7c9693540e9904811f36177"),
    "t5": ("google-t5/t5-base", "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"),
    "cnn-bart": ("facebook/bart-large-cnn", "37f520fa929c961707657b28798b30c003dd100b"),
}
SIZES = {"train": 20000, "validation": 1000, "test": 2000}
SEED = 2026


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text())


def fetch_model(name):
    repo, revision = MODELS[name]
    folder = ROOT / name
    files = ["config.json", "tokenizer.json", "model.safetensors"]
    files += ["spiece.model"] if name == "t5" else ["merges.txt", "vocab.json"]
    if name != "bart":
        files.append("generation_config.json")
    for f in files:
        if not (folder / f).exists():
            hf_hub_download(repo, f, revision=revision, local_dir=folder)
    return folder


def read_split(split):
    return load(DATA / f"study-{split}.json")


def split_files(split):
    n = 3 if split == "train" else 1
    DATA.mkdir(exist_ok=True, parents=True)
    for i in range(n):
        name = f"{split}-{i:05d}-of-{n:05d}.parquet"
        dest = DATA / name
        if not dest.exists():
            src = hf_hub_download("abisee/cnn_dailymail", "3.0.0/" + name,
                                  repo_type="dataset", revision=DATA_REV)
            shutil.copyfile(src, dest)
        yield pq.ParquetFile(dest)


def draw(split, exclude):
    files = list(split_files(split))
    size = sum(f.metadata.num_rows for f in files)
    order = np.random.default_rng(SEED).permutation(size)
    wanted = order[:SIZES[split] + len(exclude) + 100]
    rows = {}
    offset = 0
    for f in files:
        for batch in f.iter_batches(batch_size=4096):
            indices = wanted[(wanted >= offset) & (wanted < offset + len(batch))]
            if len(indices):
                rows.update(zip(indices, batch.take(indices - offset).to_pylist(), strict=True))
            offset += len(batch)
    chosen, seen = [], set()
    for i in wanted:
        row = rows[i]
        key = " ".join(row["article"].lower().split())
        if row["id"] in exclude or key in seen:
            continue
        seen.add(key)
        chosen.append(row)
        if len(chosen) == SIZES[split]:
            return chosen
    raise ValueError(f"Insufficient eligible articles in {split}")


def prepare_data(splits=tuple(SIZES)):
    excluded = load(OUT / "excluded.json")
    seen = set()
    for split in splits:
        rows = draw(split, set(excluded.get(split, [])))
        texts = {" ".join(r["article"].lower().split()) for r in rows}
        assert not seen.intersection(texts), "Identical article in different splits"
        seen.update(texts)
        ids = [r["id"] for r in rows]
        dest = OUT / f"{split}-ids.json"
        if dest.exists():
            assert ids == load(dest), "Sample drift"
        assert len(set(ids)) == SIZES[split]
        save(dest, ids)
        save(DATA / f"study-{split}.json", rows)
        print(split, len(ids), flush=True)


if __name__ == "__main__":
    prepare_data()
