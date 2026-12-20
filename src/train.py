import math
import time

import torch
import torch.nn as nn
from tqdm import tqdm

import src.config as config


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class WeightedMSELoss(nn.Module):
    def __init__(self, low_rul_threshold=30, low_rul_weight=5.0):
        super().__init__()

        if not math.isfinite(low_rul_threshold) or low_rul_threshold < 0:
            raise ValueError("low_rul_threshold must be finite and nonnegative.")

        if not math.isfinite(low_rul_weight) or low_rul_weight <= 0:
            raise ValueError("low_rul_weight must be finite and positive.")

        self.low_rul_threshold = low_rul_threshold
        self.low_rul_weight = low_rul_weight

    def forward(self, y_pred, y_true):
        if y_pred.shape != y_true.shape:
            raise ValueError("Prediction and target shapes must match.")

        weights = torch.ones_like(y_true)
        weights = torch.where(
            y_true <= self.low_rul_threshold,
            torch.full_like(y_true, self.low_rul_weight),
            weights,
        )

        loss = weights * (y_pred - y_true) ** 2
        return loss.mean()


def get_loss_function(
    loss_type,
    huber_delta=5.0,
    low_rul_threshold=30,
    low_rul_weight=5.0,
):
    loss_type = loss_type.lower()

    if loss_type == "mse":
        return nn.MSELoss()

    if loss_type == "huber":
        if not math.isfinite(huber_delta) or huber_delta <= 0:
            raise ValueError("huber_delta must be finite and positive.")

        return nn.SmoothL1Loss(beta=huber_delta)

    if loss_type == "weighted_mse":
        return WeightedMSELoss(
            low_rul_threshold=low_rul_threshold,
            low_rul_weight=low_rul_weight,
        )

    raise ValueError(f"Unsupported loss_type: {loss_type}")


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    sample_count = 0

    for inputs, targets in tqdm(
        dataloader,
        desc="Training",
        leave=False,
    ):
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        predictions = model(inputs)

        if predictions.shape != targets.shape:
            raise ValueError("Prediction and target shapes must match.")

        loss = criterion(predictions, targets)
        loss_value = loss.item()

        if not math.isfinite(loss_value):
            raise ValueError("Non-finite training loss detected.")

        loss.backward()
        optimizer.step()

        running_loss += loss_value * inputs.size(0)
        sample_count += inputs.size(0)

    if sample_count == 0:
        raise ValueError("Training DataLoader is empty.")

    return running_loss / sample_count


def validate_one_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    sample_count = 0

    with torch.no_grad():
        for inputs, targets in tqdm(
            dataloader,
            desc="Validation",
            leave=False,
        ):
            inputs = inputs.to(device)
            targets = targets.to(device)

            predictions = model(inputs)

            if predictions.shape != targets.shape:
                raise ValueError("Prediction and target shapes must match.")

            loss = criterion(predictions, targets)
            loss_value = loss.item()

            if not math.isfinite(loss_value):
                raise ValueError("Non-finite validation loss detected.")

            running_loss += loss_value * inputs.size(0)
            sample_count += inputs.size(0)

    if sample_count == 0:
        raise ValueError("Validation DataLoader is empty.")

    return running_loss / sample_count


def train_model(
    model,
    train_loader,
    val_loader,
    early_stopping=None,
    learning_rate=None,
    num_epochs=None,
    loss_type=None,
    huber_delta=None,
    low_rul_threshold=None,
    low_rul_weight=None,
):
    if learning_rate is None:
        learning_rate = config.LEARNING_RATE

    if num_epochs is None:
        num_epochs = config.NUM_EPOCHS

    if loss_type is None:
        loss_type = config.LOSS_TYPE

    if huber_delta is None:
        huber_delta = config.HUBER_DELTA

    if low_rul_threshold is None:
        low_rul_threshold = config.LOW_RUL_THRESHOLD

    if low_rul_weight is None:
        low_rul_weight = config.LOW_RUL_WEIGHT

    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")

    if not isinstance(num_epochs, int) or num_epochs <= 0:
        raise ValueError("num_epochs must be a positive integer.")

    device = get_device()
    model = model.to(device)

    criterion = get_loss_function(
        loss_type=loss_type,
        huber_delta=huber_delta,
        low_rul_threshold=low_rul_threshold,
        low_rul_weight=low_rul_weight,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    print(f"\nTraining on device: {device}")
    print(f"Loss function: {loss_type}")

    if loss_type.lower() == "weighted_mse":
        print(f"LOW_RUL_THRESHOLD: {low_rul_threshold}")
        print(f"LOW_RUL_WEIGHT: {low_rul_weight}")

    if device == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        val_loss = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        if early_stopping is not None:
            early_stopping(
                val_loss,
                model,
                epoch=epoch + 1,
                config_dict={
                    "loss_type": loss_type,
                    "huber_delta": huber_delta,
                    "low_rul_threshold": low_rul_threshold,
                    "low_rul_weight": low_rul_weight,
                    "learning_rate": learning_rate,
                    "num_epochs": num_epochs,
                },
            )

            if early_stopping.early_stop:
                print("Early stopping triggered.")
                break

    if device == "cuda":
        torch.cuda.synchronize()

    training_duration = time.perf_counter() - start_time

    print(f"Training duration: {training_duration:.2f} seconds")

    return model, history