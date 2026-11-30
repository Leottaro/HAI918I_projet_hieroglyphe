from functools import reduce
import json
import shutil
import pandas as pd
import torch

import matplotlib.pyplot as plt

from pathlib import Path
from typing import Any

from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from config import *
from dataset import *
from glyphnet import *


def load_model(model_path: Path) -> tuple[Glyphnet, dict[str, int]]:
    checkpoint: dict[str, any] = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    class_to_idx: dict[str, int] = checkpoint["class_to_idx"]

    model: Glyphnet = Glyphnet(num_classes=len(class_to_idx))

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    return model, class_to_idx


def plot_training_history(history_path: Path, output_dir: Path, model_name: str, verbose: bool):
    # read history
    record: dict[str, any] = json.loads(history_path.read_text(encoding="utf-8"))

    history: list[dict[str, any]] = record["history"]

    if not history:
        raise ValueError("training history is empty.")

    epochs: list[int] = []
    
    train_losses: list[float] = []
    val_losses: list[float] = []
    clean_train_losses: list[float] = []
    
    train_accuracies: list[float] = []
    val_accuracies: list[float] = []
    clean_train_accuracies: list[float] = []

    # collecte datas
    for item in history:
        epochs.append(item["epoch"])

        train_losses.append(item["train_loss"])
        val_losses.append(item["val_loss"])
        clean_train_losses.append(item["clean_train_loss"])

        train_accuracies.append(item["train_accuracy"] * 100)
        val_accuracies.append(item["val_accuracy"] * 100)
        clean_train_accuracies.append(item["clean_train_accuracy"] * 100)

    # draw figures
    figure, (loss_ax, accuracy_ax) = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(12, 5),
    )

    # loss figure
    loss_ax.plot(epochs, train_losses, label="Train loss")
    loss_ax.plot(epochs, val_losses, label="Validation loss")
    loss_ax.plot(epochs, clean_train_losses, label="Clean Train loss")

    loss_ax.set_title(f"{model_name} Loss")
    loss_ax.set_xlabel("Epoch")
    loss_ax.set_ylabel("Loss")
    loss_ax.legend()
    loss_ax.grid(True, alpha=0.3)

    # accuracy figure
    accuracy_ax.plot(epochs, train_accuracies, label="Train accuracy")
    accuracy_ax.plot(epochs, val_accuracies, label="Validation accuracy")
    accuracy_ax.plot(epochs, clean_train_accuracies, label="Clean Train accuracy")

    accuracy_ax.set_title(f"{model_name} Accuracy")
    accuracy_ax.set_xlabel("Epoch")
    accuracy_ax.set_ylabel("Accuracy (%)")
    accuracy_ax.set_ylim(0, 100)
    accuracy_ax.legend()
    accuracy_ax.grid(True, alpha=0.3)

    # save figures
    output_dir.mkdir(parents=True, exist_ok=True)

    image_path: Path = (output_dir / f"{history_path.stem}_curves.png")

    figure.tight_layout()
    figure.savefig(image_path, dpi=180)
    plt.close(figure)

    if verbose: 
        print(f"Saved curves to path: {image_path}")


def collect_predictions(model: Glyphnet, dataloader: DataLoader) -> tuple[list[int], list[int]]:
    y_true: list[int] = []
    y_pred: list[int] = []

    model.eval()
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)

            # get predicted score for every classes
            logits: Tensor = model(images)

            # get predicted class
            predictions: Tensor = logits.argmax(dim=1)

            # put batch data into list
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())

    return y_true, y_pred
                    

def report_results(y_true: list[int], y_pred: list[int], class_to_idx: dict[str, int], matrix_path: Path, model_name: str, verbose: bool) -> dict[str, Any]:
    # get label index in order
    label_indices: list[int] = sorted(class_to_idx.values())

    # remapping index to class name
    idx_to_class: dict[int, str] = {}

    for class_name, class_index in class_to_idx.items():
        idx_to_class[class_index] = class_name

    # get class name by order of index
    class_names: list[str] = []
    for class_index in label_indices:
        class_names.append(idx_to_class[class_index])

    # get report by sklearn.metrics
    report: str = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    if verbose:
        print("Report: ", report)

    report_metrics: dict[str, Any] = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    # confusion matrix
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=label_indices,
        normalize="true",
    )

    figure, ax = plt.subplots(figsize=(16, 14))

    display: ConfusionMatrixDisplay = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names,
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        include_values=False,
    )

    ax.set_title(f"Normalized confusion matrix for {model_name}")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.tick_params(axis="both", labelsize=8)

    matrix_path.parent.mkdir(parents=True, exist_ok=True)

    figure.tight_layout()
    figure.savefig(matrix_path, dpi=180)
    plt.close(figure)

    if verbose:
        print(f"Saved confusion matrix to path: {matrix_path}")

    return {k:v for k,v in report_metrics.items() if k not in class_to_idx}

def compare_to_best(model_name: str, config_dir: Path = OUTPUT_DIR / CONFIG.getDirName()):
    current_model_dir: Path = config_dir / model_name
    current_history_path: Path = current_model_dir / TRAINING_HISTORY_FILE
    current_history: Any = None
    if not current_history_path.exists():
        return
    try:
        current_history = json.loads(current_history_path.read_text(encoding="utf-8"))
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return
    
    for best_name, metrics in BEST_CONFIG_METRICS.items():
        best_model_dir: Path = BEST_OUTPUT_DIR / best_name / model_name
        best_history_path: Path = best_model_dir / TRAINING_HISTORY_FILE
        best_history: Any = None
        try:
            best_history = json.loads(best_history_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
            
        current_score: float = reduce((lambda value, key: value[key]), metrics, current_history["report"])
        best_score: float = 0. if best_history is None else reduce((lambda value, key: value[key]), metrics, best_history["report"])
        if current_score > best_score:
            print(f"found new model with score {current_score}")
            if best_model_dir.exists():
                shutil.rmtree(best_model_dir)
            shutil.copytree(current_model_dir, best_model_dir)

def main():
    set_seed(CONFIG.seed)

    BEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for config_dir in OUTPUT_DIR.iterdir():
        if not config_dir.is_dir() or config_dir == BEST_OUTPUT_DIR:
            continue

        for model_dir in config_dir.iterdir():
            if model_dir.is_dir():
                compare_to_best(model_dir.name, config_dir)

if __name__ == "__main__":
    main()