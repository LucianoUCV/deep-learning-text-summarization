"""Rebuild the figures from losses and paired article scores."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import OUT, load
from src.metrics import read_table, LABELS

INK, ACCENT, GREY = "#19394a", "#a7331c", "#68767d"


def finish(fig, stem):
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True, parents=True)
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"{stem}.{extension}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_study():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GREY, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), layout="constrained")
    for ax, name, color in zip(axes, ("bart", "t5"), (INK, ACCENT)):
        log = load(OUT / f"{name}-training.json")
        train = np.array(log["losses"]).reshape(-1, 50).mean(axis=1)
        steps = np.array([int(k) for k in log["validation"]])
        valid = np.array(list(log["validation"].values()))
        ax.plot(np.arange(1, len(train)+1)*50, train, color=GREY, lw=1.5, label="Training")
        ax.plot(steps, valid, "o-", color=color, ms=4, label="Validation")
        ax.set(title=LABELS[name+"-lora"], xlabel="Update", xticks=steps)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e4e6")
        ax.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("Cross-entropy per token")
    finish(fig, "training")

    rows = read_table(OUT / "test" / "intervals.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ("rougeLsum", "factkb"), ("ROUGE-Lsum points", "FactKB score")):
        data = [r for r in rows if r["metric"] == metric][::-1]
        ax.axvline(0, color=GREY, lw=1, linestyle="--")
        labels = []
        for i, record in enumerate(data):
            x, low, high = map(float, [record["difference"], record["low"], record["high"]])
            labels.append(LABELS[record["first"]] + " vs " + LABELS[record["second"]])
            ax.errorbar(x, i, xerr=[[x-low], [high-x]], color=ACCENT if record["first"] == "t5-lora"
                        else INK, fmt="o", capsize=3, ms=5, lw=1.6)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel(title)
        ax.set_ylim(-0.65, len(data)-0.35)
        ax.grid(axis="y", color="#eaedee")
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    finish(fig, "comparisons")


if __name__ == "__main__":
    plot_study()
