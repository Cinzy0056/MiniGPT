"""Plot both losses for every run, with shared axes for comparison."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.train import ROOT


def plot(folder):
    with (folder / "metrics.csv").open() as source:
        runs = {}
        for row in csv.DictReader(source):
            runs.setdefault(row["run"], []).append(row)

    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True, sharey=True,
                             layout="constrained")
    for ax, rows in zip(axes.flat, runs.values()):
        steps = [int(row["step"]) for row in rows]
        for key, label, color in [("train_loss", "Train", "#17669a"),
                                  ("val_loss", "Validation", "#c04e23")]:
            ax.plot(steps, [float(row[key]) for row in rows],
                    marker="o", markersize=4, label=label, color=color)
        last = rows[-1]
        ax.set_title(f"{last['run']}   /   val {float(last['val_loss']):.3f}")
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1, 3].axis("off")
    axes[1, 3].legend(*axes[0, 0].get_legend_handles_labels(), loc="center", frameon=False)
    fig.suptitle("Tiny Shakespeare  /  Character prediction", fontsize=16)
    fig.supxlabel("Optimizer steps")
    fig.supylabel("Cross-entropy (nats per character)")
    fig.savefig(folder / "loss.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(ROOT / "outputs" / "comparison")
