import json
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader

from config import (
    KA_BINARY_BATCH_SIZE,
    KA_BINARY_CHECKPOINT,
    KA_BINARY_DATA_DIR,
    KA_BINARY_EPOCHS,
    KA_BINARY_IMAGE_SIZE,
    KA_BINARY_LEARNING_RATE,
    KA_BINARY_NEGATIVES_PER_POSITIVE,
    KA_BINARY_OUTPUT_DIR,
    KA_BINARY_TEST_FRACTION,
    KA_BINARY_VAL_FRACTION,
    KA_BINARY_WEIGHT_DECAY,
    SEED,
    device,
)
from glyphnet import Glyphnet
from ka_binary import CLASS_TO_IDX, PREPROCESSING, KaCropDataset, KaSample, load_ka_samples
from plot_ka_binary import plot_training_report


@dataclass(frozen=True)
class Metrics:
    loss: float
    accuracy: float
    balanced_accuracy: float | None
    ka_precision: float
    ka_recall: float | None
    confusion: list[list[int]]


def split_by_source(
    samples: list[KaSample],
    fraction: float,
) -> tuple[list[KaSample], list[KaSample]]:
    sources: list[str] = [sample.source for sample in samples]
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=fraction,
        random_state=SEED,
    )
    first_indices, second_indices = next(
        splitter.split(samples, groups=sources)
    )

    first: list[KaSample] = [samples[index] for index in first_indices]
    second: list[KaSample] = [samples[index] for index in second_indices]
    return first, second


def split_samples(
    samples: list[KaSample],
) -> tuple[list[KaSample], list[KaSample], list[KaSample]]:
    held_fraction = KA_BINARY_VAL_FRACTION + KA_BINARY_TEST_FRACTION
    train, held = split_by_source(samples, held_fraction)
    val, test = split_by_source(
        held,
        KA_BINARY_TEST_FRACTION / held_fraction,
    )

    expected_labels = set(CLASS_TO_IDX.values())
    for name, subset in (("train", train), ("validation", val), ("test", test)):
        if {sample.target for sample in subset} != expected_labels:
            raise ValueError(f"{name} must contain both Ka and non-Ka samples.")

    return train, val, test


def add_augmented_positives(train: list[KaSample]) -> list[KaSample]:
    augmented_positives: list[KaSample] = [
        replace(sample, augment=True)
        for sample in train
        if sample.target == CLASS_TO_IDX["ka"]
    ]
    return train + augmented_positives

def run_epoch(
    model: Glyphnet,
    loader: DataLoader,
    loss_fn: nn.CrossEntropyLoss,
    target_device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Metrics:
    model.train(optimizer is not None)
    total_loss = 0.0
    confusion = torch.zeros(4, dtype=torch.int64)
    with (torch.enable_grad() if optimizer is not None else torch.inference_mode()):
        for images, labels in loader:
            images, labels = images.to(target_device), labels.to(target_device)
            logits = model(images)
            losses = loss_fn(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad()
                losses.mean().backward()
                optimizer.step()
            total_loss += losses.detach().sum().item()
            decisions = (logits[:, 1] >= logits[:, 0]).long()
            confusion += torch.bincount((2 * labels + decisions).cpu(), minlength=4)
    return summarize_metrics(total_loss, confusion.tolist())


def summarize_metrics(total_loss: float, counts: list[int]) -> Metrics:
    tn, fp, fn, tp = counts
    total = tn + fp + fn + tp
    ka_recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    balanced_accuracy = (
        (ka_recall + specificity) / 2
        if ka_recall is not None and specificity is not None else None
    )
    return Metrics(
        loss=total_loss / total,
        accuracy=(tn + tp) / total,
        balanced_accuracy=balanced_accuracy,
        ka_precision=tp / (tp + fp) if tp + fp else 0.0,
        ka_recall=ka_recall,
        confusion=[[tn, fp], [fn, tp]],
    )


# rotate the training negatives while keeping every training positive in each epoch
def sample_training_epoch(samples: list[KaSample], epoch: int) -> list[KaSample]:
    positives = [sample for sample in samples if sample.target == CLASS_TO_IDX["ka"]]
    original_positive_count: int = sum(1 for sample in positives if not sample.augment)
    noise = [sample for sample in samples if sample.is_noise]
    negatives = [sample for sample in samples if sample.target == CLASS_TO_IDX["non_ka"] and not sample.is_noise]
    if KA_BINARY_NEGATIVES_PER_POSITIVE < 1:
        raise ValueError("Set at least one training negative per positive.")
    rng = np.random.default_rng(SEED + epoch)
    negative_count = min(len(negatives), max(0, KA_BINARY_NEGATIVES_PER_POSITIVE * original_positive_count - len(noise)))
    negative_ids = rng.choice(len(negatives), size=negative_count, replace=False)
    return positives + noise + [negatives[index] for index in negative_ids]


def make_loader(
    samples: list[KaSample],
    *,
    batch_size: int = KA_BINARY_BATCH_SIZE,
    shuffle: bool = False,
    augmentation_seed: int | None = None,
) -> DataLoader:
    dataset = KaCropDataset(samples, KA_BINARY_IMAGE_SIZE, augmentation_seed=augmentation_seed,)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# evaluate the test split once and retain its per-source results
def evaluate_test(
    model: Glyphnet, samples: list[KaSample], loss_fn: nn.CrossEntropyLoss, target_device: torch.device,
) -> tuple[Metrics, dict[str, dict]]:
    groups: dict[str, list[KaSample]] = defaultdict(list)
    for sample in samples:
        groups[sample.source.partition("/")[0] if "/" in sample.source else "other"].append(sample)
    by_corpus: dict[str, dict] = {}
    total_confusion = np.zeros((2, 2), dtype=int)
    total_loss = 0.0
    for corpus, subset in sorted(groups.items()):
        metrics = run_epoch(model, make_loader(subset), loss_fn, target_device)
        by_corpus[corpus] = asdict(metrics)
        total_confusion += metrics.confusion
        total_loss += metrics.loss * len(subset)
    return summarize_metrics(total_loss, total_confusion.ravel().tolist()), by_corpus


def save_checkpoint(checkpoint: dict, path: Path) -> None:
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    torch.manual_seed(SEED)
    target_device = torch.device(device)
    if target_device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    try:
        train, val, test = split_samples(load_ka_samples(KA_BINARY_DATA_DIR))
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error

    # data augmentation
    train = add_augmented_positives(train)

    val_loader = make_loader(val)
    model = Glyphnet(num_classes=len(CLASS_TO_IDX)).to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=KA_BINARY_LEARNING_RATE, weight_decay=KA_BINARY_WEIGHT_DECAY)
    loss_fn: nn.CrossEntropyLoss | None = None
    eval_loss = nn.CrossEntropyLoss(reduction="none")

    print(f"Device: {target_device}")
    split_counts: dict[str, dict[str, int]] = {}
    for split, samples in (("Train", train), ("Validation", val), ("Test", test)):
        negative, positive = np.bincount([sample.target for sample in samples], minlength=2)
        source_count = len({sample.source for sample in samples})
        split_counts[split.lower()] = {
            "ka": int(positive), "non_ka": int(negative), "sources": source_count,
            "noise": sum(sample.is_noise for sample in samples),
        }
        print(f"{split}: {positive} Ka, {negative} non-Ka ({source_count} sources)")

    history: list[dict[str, object]] = []
    best_key = (-1.0, float("-inf"))
    checkpoint: dict | None = None
    KA_BINARY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, KA_BINARY_EPOCHS + 1):
        samples = sample_training_epoch(train, epoch)
        if loss_fn is None:
            # Use the first epoch's sample counts to set weights for the full run.
            counts = np.bincount([sample.target for sample in samples], minlength=2)
            class_weights = torch.tensor(len(samples) / (2 * counts), dtype=torch.float32, device=target_device)
            loss_fn = nn.CrossEntropyLoss(weight=class_weights, reduction="none")
            print(f"Training per epoch: {counts[1]} Ka, {counts[0]} non-Ka")
            print(f"Noise crops included in every epoch: {sum(sample.is_noise for sample in samples)}")

        train_loader = make_loader(samples, shuffle=True, augmentation_seed=SEED + epoch,)
        training = run_epoch(model, train_loader, loss_fn, target_device, optimizer)
        validation = run_epoch(model, val_loader, eval_loss, target_device)
        assert validation.balanced_accuracy is not None
        history.append({"epoch": epoch, "train": asdict(training), "validation": asdict(validation)})
        print(
            f"Epoch {epoch:02d}/{KA_BINARY_EPOCHS}  train loss {training.loss:.4f}  train balanced acc {training.balanced_accuracy:.1f} "
            f"val loss {validation.loss:.4f}  val balanced acc {validation.balanced_accuracy:.1%}  "
            f"val Ka recall {validation.ka_recall:.1%}",
            flush=True,
        )
        key = validation.balanced_accuracy, -validation.loss
        if key > best_key:
            best_key = key
            checkpoint = {
                "class_to_idx": CLASS_TO_IDX,
                "epoch": epoch,
                "image_size": KA_BINARY_IMAGE_SIZE,
                "model_state_dict": {name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items()},
                "preprocessing": PREPROCESSING,
            }
            save_checkpoint(checkpoint, KA_BINARY_OUTPUT_DIR / "best_in_progress.pt")

    # evaluate the selected checkpoint once on the untouched test split
    assert checkpoint is not None
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics, test_by_corpus = evaluate_test(model, test, eval_loss, target_device)
    report = {
        "best_epoch": checkpoint["epoch"],
        "class_to_idx": CLASS_TO_IDX,
        "config": {
            "device": device,
            "image_size": KA_BINARY_IMAGE_SIZE,
            "batch_size": KA_BINARY_BATCH_SIZE,
            "learning_rate": KA_BINARY_LEARNING_RATE,
            "seed": SEED,
            "epochs": KA_BINARY_EPOCHS,
            "train_negatives_per_positive": KA_BINARY_NEGATIVES_PER_POSITIVE,
        },
        "split_counts": split_counts,
        "history": history,
        "test": asdict(metrics),
        "test_by_corpus": test_by_corpus,
    }
    with (KA_BINARY_OUTPUT_DIR / "split_manifest.jsonl").open("w", encoding="utf-8") as file:
        for split, samples in (("train", train), ("validation", val), ("test", test)):
            for sample in samples:
                file.write(json.dumps({
                    "split": split, "file": sample.path.relative_to(KA_BINARY_DATA_DIR).as_posix(),
                    "source": sample.source, "target": sample.target,
                }) + "\n")
    report_path = KA_BINARY_OUTPUT_DIR / "training_history.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (KA_BINARY_OUTPUT_DIR / "best_in_progress.pt").replace(KA_BINARY_CHECKPOINT)
    print(f"Test balanced accuracy {metrics.balanced_accuracy:.1%}, Ka precision {metrics.ka_precision:.1%}, "
          f"Ka recall {metrics.ka_recall:.1%}")
    print(f"Confusion matrix (non-Ka, Ka): {metrics.confusion}")
    print(f"Saved best checkpoint to {KA_BINARY_CHECKPOINT}")
    plot_training_report(report_path)
    print(f"Saved training curves and confusion matrix to {KA_BINARY_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
