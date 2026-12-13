import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


def plot_training_curves(history: list[dict], best_epoch: int, path: Path) -> None:
    epochs = [entry["epoch"] for entry in history]
    figure = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    figure.suptitle(f"Glyphnet Ka classification · Best epoch {best_epoch}", fontsize=15)

    metrics = {"loss": "Loss", "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy"}
    for axis, (metric, title) in zip(axes.flat, metrics.items()):
        train_label = "Training (weighted)" if metric == "loss" else "Training"
        val_label = "Validation (unweighted)" if metric == "loss" else "Validation"
        axis.plot(epochs, [entry["train"][metric] for entry in history], "o-", label=train_label)
        axis.plot(epochs, [entry["validation"][metric] for entry in history], "s-", label=val_label)
        axis.set_title(title)

    ka_axis = axes[1, 1]
    ka_axis.plot(epochs, [entry["validation"]["ka_precision"] for entry in history], "o-", label="Precision")
    ka_axis.plot(epochs, [entry["validation"]["ka_recall"] for entry in history], "s-", label="Recall")
    ka_axis.set_title("Ka precision and recall on validation")

    for axis in axes.flat:
        axis.axvline(best_epoch, color="0.5", linestyle="--", linewidth=1)
        axis.set_xlabel("Epoch")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(loc="best")
    for axis in (axes[0, 1], axes[1, 0], ka_axis):
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

    figure.savefig(path, dpi=180)


def plot_test_confusion_matrix(confusion: list[list[int]], path: Path) -> None:
    counts = np.asarray(confusion)
    row_totals = counts.sum(axis=1, keepdims=True)
    rates = np.divide(counts, row_totals, out=np.zeros_like(counts, dtype=float), where=row_totals > 0)
    labels = ["Non-Ka", "Ka"]

    figure = Figure(figsize=(6, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    heatmap = axis.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    figure.colorbar(heatmap, ax=axis, label="Share of actual class", format=PercentFormatter(xmax=1))
    axis.set_xticks(range(len(labels)), labels)
    axis.set_yticks(range(len(labels)), labels)
    axis.set(xlabel="Predicted class", ylabel="Actual class", title="Test confusion matrix")

    for (row, column), count in np.ndenumerate(counts):
        rate = rates[row, column]
        axis.text(
            column, row, f"{count:,}\n{rate:.1%}",
            ha="center", va="center", color="white" if rate > 0.6 else "black",
        )

    figure.savefig(path, dpi=180)


def plot_training_report(report_path: Path) -> None:
    with report_path.open(encoding="utf-8") as file:
        report = json.load(file)

    output_dir = report_path.parent
    plot_training_curves(report["history"], report["best_epoch"], output_dir / "training_curves.png")
    plot_test_confusion_matrix(report["test"]["confusion"], output_dir / "test_confusion_matrix.png")


if __name__ == "__main__":
    from config import KA_BINARY_OUTPUT_DIR

    plot_training_report(KA_BINARY_OUTPUT_DIR / "training_history.json")
