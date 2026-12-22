"""Run from the repository root. New runs never replace the reported results."""
import argparse
import os
from pathlib import Path
import shutil

from src.data import OUT, prepare_data
from src.train import fit
from src.lengths import measure_lengths
from src.context import context_comparison
from src.figures import plot_study
from src.experiment import clear_device, experiment


def new_run(destination):
    directory = Path(destination).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    (directory / OUT).mkdir(parents=True)
    shutil.copyfile(OUT / "excluded.json", directory / OUT / "excluded.json")
    os.chdir(directory)
    prepare_data()
    for model in ("bart", "t5"):
        fit(model)
        clear_device()
    experiment(generate=True)
    measure_lengths()
    context_comparison()
    plot_study()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", help="Path to a new directory")
    args = parser.parse_args()
    new_run(args.destination)
