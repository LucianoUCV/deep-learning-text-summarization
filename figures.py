"""Rebuild report figures from the recorded training logs and paired scores."""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from data import RESULTS

INK, TEAL, RED = "#19324a", "#00796d", "#ac442d"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": "#a8b7be", "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
})


def export(fig, name):
    directory = RESULTS / "figures"
    directory.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5), layout="constrained")
    for prefix, label, color, marker in [("", "Rank 8", TEAL, "o"), ("r32-", "Rank 32", RED, "s")]:
        runs = [json.loads((RESULTS / f"{seed}{prefix}training.json").read_text())
                for seed in ("", "s43-", "s44-")]
        train = np.array([r["losses"] for r in runs]).reshape(3, -1, 16).mean(axis=2)
        val = np.array([list(r["validation"].values()) for r in runs])
        for ax, values, steps in [(axes[0], train, np.arange(16, 513, 16)),
                                  (axes[1], val, np.arange(0, 513, 64))]:
            ax.fill_between(steps, values.min(axis=0), values.max(axis=0),
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(steps, values.mean(axis=0), lw=1.5, color=color, label=label,
                    marker=marker if ax is axes[1] else None, markersize=4)
    for ax, title in zip(axes, ["Training loss", "Validation loss"]):
        ax.set_title(title, fontsize=10, loc="left", weight="bold")
        ax.set(xticks=[0, 128, 256, 384, 512], xlabel="Optimizer update", xlim=(-12, 524))
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False)
    export(fig, "loss")


def differences():
    with (RESULTS / "intervals.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["metric"] == "rougeLsum"]
    labels = ["Rank 8 vs. BART-base", "Rank 8 vs. early", "Rank 8 vs. Lead-3",
              "Rank 8 vs. matched prefix", "Rank 32 vs. rank 8", "Rank 32 vs. Lead-3"]
    fig, ax = plt.subplots(figsize=(7, 2.65), layout="constrained")
    ax.axvline(0, color=INK, lw=.9, ls="--")
    for i, row in enumerate(rows):
        low, x, high = (float(row[k]) for k in ("low", "difference", "high"))
        color = RED if i == 4 else TEAL
        ax.errorbar(x, i, xerr=[[x-low], [high-x]], color=color, marker="o", capsize=3)
        ax.text(1.02, i, f"{x:+.2f}", va="center", color=color, transform=ax.get_yaxis_transform())
    ax.set(yticks=range(len(rows)), yticklabels=labels, ylim=(5.6, -.6),
           xlabel="Mean difference in ROUGE-Lsum (points)")
    ax.grid(axis="x", alpha=.18)
    export(fig, "differences")


if __name__ == "__main__":
    curves()
    differences()
