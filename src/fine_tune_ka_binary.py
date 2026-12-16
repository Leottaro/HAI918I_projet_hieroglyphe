from functools import partial

import numpy as np
import optuna
import torch
from torch import nn
from torch.utils.data import DataLoader

from config import (
    KA_BINARY_DATA_DIR,
    KA_BINARY_LEARNING_RATE,
    KA_BINARY_OUTPUT_DIR,
    KA_BINARY_TUNING_EPOCHS,
    KA_BINARY_TUNING_TRIALS,
    KA_BINARY_WEIGHT_DECAY,
    KA_BINARY_BATCH_SIZE,
    SEED,
    device,
)
from glyphnet import Glyphnet
from ka_binary import CLASS_TO_IDX, KaSample, load_ka_samples
from train_ka_binary import (
    add_augmented_positives,
    make_loader,
    run_epoch,
    sample_training_epoch,
    split_samples,
)


def objective(
    trial: optuna.Trial,
    *,
    train: list[KaSample],
    val_loader: DataLoader,
    train_loss: nn.CrossEntropyLoss,
    target_device: torch.device,
) -> float:
    # Start each trial from the same random initialization.
    torch.manual_seed(SEED)

    learning_rate: float = trial.suggest_float(
        "learning_rate", 1e-4, 3e-3, log=True
    )
    weight_decay: float = trial.suggest_categorical(
        "weight_decay", [0.0, 1e-5, 1e-4, 1e-3]
    )
    batch_size: int = int(trial.suggest_categorical("batch_size", [8, 16, 32]))

    model = Glyphnet(num_classes=len(CLASS_TO_IDX)).to(target_device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    eval_loss = nn.CrossEntropyLoss(reduction="none")

    best_score: float = -1.0
    best_epoch: int = 0

    for epoch in range(1, KA_BINARY_TUNING_EPOCHS + 1):
        samples = sample_training_epoch(train, epoch)
        train_loader = make_loader(
            samples,
            batch_size=batch_size,
            shuffle=True,
            augmentation_seed=SEED + epoch,
        )
        run_epoch(model, train_loader, train_loss, target_device, optimizer)

        validation = run_epoch(model, val_loader, eval_loss, target_device)
        score = validation.balanced_accuracy
        if score is None:
            raise ValueError("Balanced accuracy requires both validation classes.")

        if score > best_score:
            best_score = score
            best_epoch = epoch

        # Optuna counts intermediate steps from zero.
        trial.report(score, step=epoch - 1)
        if trial.should_prune():
            raise optuna.TrialPruned()

    trial.set_user_attr("best_epoch", best_epoch)
    return best_score


def main() -> None:
    target_device = torch.device(device)
    if target_device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    train, val, _test = split_samples(load_ka_samples(KA_BINARY_DATA_DIR))
    train = add_augmented_positives(train)
    val_loader = make_loader(val)

    # Match the class weighting used by the regular training script.
    first_epoch_samples = sample_training_epoch(train, epoch=1)
    counts = np.bincount(
        [sample.target for sample in first_epoch_samples],
        minlength=len(CLASS_TO_IDX),
    )
    weights = torch.tensor(
        len(first_epoch_samples) / (len(CLASS_TO_IDX) * counts),
        dtype=torch.float32,
        device=target_device,
    )
    train_loss = nn.CrossEntropyLoss(weight=weights, reduction="none")

    output_dir = KA_BINARY_OUTPUT_DIR / "tuning"
    output_dir.mkdir(parents=True, exist_ok=True)
    database = output_dir / "optuna.db"

    study = optuna.create_study(
        study_name="ka_glyphnet_balanced_accuracy_v1",
        storage=f"sqlite:///{database}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=4),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=4,
            n_warmup_steps=5,
        ),
    )
    study.enqueue_trial(
        {
            "learning_rate": KA_BINARY_LEARNING_RATE,
            "weight_decay": KA_BINARY_WEIGHT_DECAY,
            "batch_size": KA_BINARY_BATCH_SIZE,
        },
        skip_if_exists=True,
    )

    run_trial = partial(
        objective,
        train=train,
        val_loader=val_loader,
        train_loss=train_loss,
        target_device=target_device,
    )
    study.optimize(run_trial, n_trials=KA_BINARY_TUNING_TRIALS, n_jobs=1)

    print(f"Best validation balanced accuracy: {study.best_value:.2%}")
    print(f"Best parameters: {study.best_params}")
    print(f"Best epoch in this trial: {study.best_trial.user_attrs['best_epoch']}")


if __name__ == "__main__":
    main()