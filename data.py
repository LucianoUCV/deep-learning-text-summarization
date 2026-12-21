"""Reproduce the sample from the original CNN/DailyMail split files."""
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

BART = "aadd2ab0ae0c8268c7c9693540e9904811f36177"
CNN = "96df5e686bee6baa90b8bee7c28b81fa3fa6223d"
MODEL = Path("cache/bart")
DATA = Path("cache/cnn")
RESULTS = Path("results")
SEED = 42
SIZES = {"train": 4096, "validation": 128, "test": 512}


def shards(split):
    count = 3 if split == "train" else 1
    return [f"{split}-{i:05d}-of-{count:05d}.parquet" for i in range(count)]


def download():
    for path in (MODEL, DATA, RESULTS):
        path.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "merges.txt", "tokenizer.json", "vocab.json", "model.safetensors"):
        if not (MODEL / name).exists():
            hf_hub_download("facebook/bart-base", name, revision=BART, local_dir=MODEL)
    for split in SIZES:
        for name in shards(split):
            if not (DATA / name).exists():
                src = hf_hub_download("abisee/cnn_dailymail", "3.0.0/" + name,
                                      repo_type="dataset", revision=CNN)
                shutil.copyfile(src, DATA / name)


def sample(split):
    files = [pq.ParquetFile(DATA / f) for f in shards(split)]
    total = sum(f.metadata.num_rows for f in files)
    indices = np.random.default_rng(SEED).choice(total, SIZES[split], replace=False)
    rows = {}
    offset = 0
    for file in files:
        for batch in file.iter_batches(batch_size=4096):
            selected = indices[(indices >= offset) & (indices < offset + len(batch))]
            if len(selected):
                values = batch.take(selected - offset).to_pylist()
                rows.update(zip(selected, values))
            offset += len(batch)
    return [rows[i] for i in indices]


def prepare():
    download()
    manifest = {}
    for split in SIZES:
        rows = sample(split)
        manifest[split] = [row["id"] for row in rows]
        print(split, len(rows))
        (DATA / f"{split}.json").write_text(json.dumps(rows))
    ids = sum(manifest.values(), [])
    assert len(set(ids)) == len(ids), "Duplicate story ID in sample"
    (RESULTS / "ids.json").write_text(json.dumps(manifest, indent=2) + "\n")


def read(split):
    return json.loads((DATA / f"{split}.json").read_text())


if __name__ == "__main__":
    prepare()
