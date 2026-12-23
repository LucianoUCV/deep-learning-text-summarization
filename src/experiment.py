"""Generate and score validation predictions before touching the test split."""
import argparse
import gc
import shutil
from pathlib import Path

import torch

from src.data import ROOT, OUT, read_split, load, save
from src.factuality import checker, consistency
from src.generate import BEAMS, CANDIDATES, SYSTEMS, predict
from src.metrics import LABELS, splitter, lead_three, measure, average, select_candidate, intervals
from src.metrics import compare_gains, write_table
from src.train import DEVICE


def clear_device():
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()


def generate_stage(stage, rows, systems):
    for name in systems:
        if name != "lead":
            predict(rows, name, stage, 1 if stage == "greedy" else BEAMS)
            clear_device()


def score_stage(stage, rows, systems, recompute=False):
    path = OUT / stage
    path.mkdir(exist_ok=True, parents=True)
    punkt = splitter()
    classifier = None
    groups = {}
    for system in systems:
        predictions = (lead_three(rows, punkt) if system == "lead"
                       else load(path / f"{system}.json"))
        scores_path = path / f"{system}-factkb.json"
        if recompute or not scores_path.exists():
            if classifier is None:
                classifier = checker()
            save(scores_path, consistency(rows, predictions, *classifier))
        scores = measure(rows, predictions, load(scores_path), punkt)
        groups[system] = scores
        write_table(path / f"{system}.csv", scores)
        print(stage, average(system, scores), flush=True)
    means = [average(k, v) for k, v in groups.items()]
    write_table(path / "means.csv", means)
    if stage == "test":
        write_table(path / "intervals.csv", intervals(groups))
        write_table(path / "gains.csv", [compare_gains(groups)])
    return groups, means


def release_adapter(decision):
    assert decision["system"] in CANDIDATES
    name = SYSTEMS[decision["system"]][0]
    dest = Path("model")
    dest.mkdir(exist_ok=True)
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copyfile(ROOT / f"study-{name}" / f, dest / f)
    save(dest / "selection.json", decision)


def experiment(generate=False, recompute=False):
    validation = read_split("validation")
    assert [r["id"] for r in validation] == load(OUT / "validation-ids.json")
    groups = {}
    for stage, rows in (("greedy", validation[:128]), ("validation", validation)):
        if generate:
            generate_stage(stage, rows, CANDIDATES)
        groups[stage], means = score_stage(stage, rows, CANDIDATES, recompute)
        clear_device()
    paired = [dict(decoder=stage, **average(name, by_model[name][:128]))
              for stage, by_model in groups.items() for name in CANDIDATES]
    write_table(OUT / "decoding.csv", paired)
    decision = select_candidate(means)
    if generate:
        release_adapter(decision)
    else:
        assert decision == load(Path("model/selection.json"))
    print("Selected on validation", decision, flush=True)
    test = read_split("test")
    assert [r["id"] for r in test] == load(OUT / "test-ids.json")
    if generate:
        generate_stage("test", test, LABELS)
    score_stage("test", test, LABELS, recompute)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--recompute", action="store_true", help="Run FactKB again")
    args = parser.parse_args()
    experiment(args.generate, args.recompute)
