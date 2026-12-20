import time
from numbers import Integral

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import SequentialSampler


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def validate_dataloader(dataloader):
    if len(dataloader) == 0:
        raise ValueError("Evaluation DataLoader is empty.")

    if not isinstance(dataloader.sampler, SequentialSampler):
        raise ValueError("Evaluation DataLoader must use sequential sampling.")

    if dataloader.drop_last:
        raise ValueError("Evaluation DataLoader must use drop_last=False.")


def validate_arrays(*arrays):
    arrays = tuple(
        np.asarray(array, dtype=np.float64)
        for array in arrays
    )

    for array in arrays:
        if array.ndim != 1:
            raise ValueError("Evaluation arrays must be one-dimensional.")

        if array.size == 0:
            raise ValueError("Evaluation arrays cannot be empty.")

        if not np.isfinite(array).all():
            raise ValueError("Evaluation arrays contain NaN or Inf values.")

    if any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("Evaluation arrays must have the same shape.")

    return arrays


def predict(model, dataloader, clip_negative=True):
    validate_dataloader(dataloader)

    device = get_device()
    model = model.to(device)
    model.eval()

    predictions = []

    with torch.no_grad():
        for batch in dataloader:
            inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
            inputs = inputs.to(device)

            outputs = model(inputs)

            if outputs.shape != (inputs.size(0),):
                raise ValueError("Invalid prediction shape.")

            if not torch.isfinite(outputs).all():
                raise ValueError("Non-finite predictions detected.")

            if clip_negative:
                outputs = torch.clamp(outputs, min=0.0)

            predictions.extend(outputs.cpu().numpy())

    return np.array(predictions)


def enable_dropout(model):
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def predict_with_uncertainty(
    model,
    dataloader,
    n_iter=50,
    clip_negative=True,
    return_raw=False,
):
    validate_dataloader(dataloader)

    if (
        isinstance(n_iter, bool)
        or not isinstance(n_iter, Integral)
        or n_iter < 2
    ):
        raise ValueError("n_iter must be an integer greater than or equal to 2.")

    device = get_device()
    model = model.to(device)
    model.eval()

    all_predictions = []

    if device == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    try:
        enable_dropout(model)

        with torch.no_grad():
            for _ in range(n_iter):
                iteration_predictions = []

                for batch in dataloader:
                    inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
                    inputs = inputs.to(device)

                    outputs = model(inputs)

                    if outputs.shape != (inputs.size(0),):
                        raise ValueError("Invalid prediction shape.")

                    if not torch.isfinite(outputs).all():
                        raise ValueError("Non-finite MC predictions detected.")

                    iteration_predictions.extend(outputs.cpu().numpy())

                all_predictions.append(iteration_predictions)

    finally:
        model.eval()

    raw_predictions = np.array(
        all_predictions,
        dtype=np.float64,
    )

    if clip_negative:
        all_predictions = np.maximum(raw_predictions, 0.0)
    else:
        all_predictions = raw_predictions.copy()

    mean_pred = np.mean(all_predictions, axis=0)
    std_pred = np.std(all_predictions, axis=0, ddof=0)

    if device == "cuda":
        torch.cuda.synchronize()

    inference_duration = time.perf_counter() - start_time

    print(f"MC inference duration: {inference_duration:.2f} seconds")

    if return_raw:
        return mean_pred, std_pred, all_predictions, raw_predictions

    return mean_pred, std_pred, all_predictions


def compute_rmse(y_true, y_pred):
    y_true, y_pred = validate_arrays(y_true, y_pred)

    return np.sqrt(mean_squared_error(y_true, y_pred))


def compute_mae(y_true, y_pred):
    y_true, y_pred = validate_arrays(y_true, y_pred)

    return mean_absolute_error(y_true, y_pred)


def compute_nasa_score(y_true, y_pred):
    y_true, y_pred = validate_arrays(y_true, y_pred)

    differences = y_pred - y_true
    score = 0.0

    try:
        with np.errstate(over="raise", invalid="raise"):
            for difference in differences:
                if difference < 0:
                    score += np.exp(-difference / 13.0) - 1.0
                else:
                    score += np.exp(difference / 10.0) - 1.0

    except FloatingPointError as error:
        raise ValueError("NASA S-score overflow detected.") from error

    if not np.isfinite(score):
        raise ValueError("Non-finite NASA S-score detected.")

    return score


def evaluate_regression(y_true, y_pred):
    return {
        "rmse": compute_rmse(y_true, y_pred),
        "mae": compute_mae(y_true, y_pred),
        "nasa_score": compute_nasa_score(y_true, y_pred),
    }


def compute_confidence_interval(mean_pred, std_pred, z=1.96):
    mean_pred, std_pred = validate_arrays(mean_pred, std_pred)

    if np.any(std_pred < 0):
        raise ValueError("Standard deviations must be nonnegative.")

    if not np.isfinite(z) or z <= 0:
        raise ValueError("z must be finite and positive.")

    lower = mean_pred - z * std_pred
    upper = mean_pred + z * std_pred

    return lower, upper


def compute_empirical_interval(all_predictions, confidence=0.95):
    all_predictions = np.asarray(
        all_predictions,
        dtype=np.float64,
    )

    if all_predictions.ndim != 2:
        raise ValueError("MC predictions must be a two-dimensional array.")

    if all_predictions.shape[0] < 2 or all_predictions.shape[1] == 0:
        raise ValueError("Insufficient MC predictions.")

    if not np.isfinite(all_predictions).all():
        raise ValueError("MC predictions contain NaN or Inf values.")

    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    alpha = 1.0 - confidence

    lower = np.quantile(
        all_predictions,
        alpha / 2,
        axis=0,
    )

    upper = np.quantile(
        all_predictions,
        1.0 - alpha / 2,
        axis=0,
    )

    return lower, upper


def compute_coverage(y_true, lower, upper):
    y_true, lower, upper = validate_arrays(
        y_true,
        lower,
        upper,
    )

    if np.any(lower > upper):
        raise ValueError("Lower bounds cannot exceed upper bounds.")

    return np.mean((y_true >= lower) & (y_true <= upper))


def safe_correlation(x, y):
    x, y = validate_arrays(x, y)

    if len(x) < 2:
        return np.nan

    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan

    correlation = np.corrcoef(x, y)[0, 1]

    if not np.isfinite(correlation):
        return np.nan

    return correlation


def analyze_uncertainty(
    y_true,
    mean_pred,
    std_pred,
    all_predictions=None,
):
    y_true, mean_pred, std_pred = validate_arrays(
        y_true,
        mean_pred,
        std_pred,
    )

    absolute_error = np.abs(mean_pred - y_true)
    correlation = safe_correlation(absolute_error, std_pred)

    lower_95, upper_95 = compute_confidence_interval(
        mean_pred,
        std_pred,
        z=1.96,
    )

    lower_90, upper_90 = compute_confidence_interval(
        mean_pred,
        std_pred,
        z=1.645,
    )

    lower_80, upper_80 = compute_confidence_interval(
        mean_pred,
        std_pred,
        z=1.282,
    )

    coverage_95 = compute_coverage(y_true, lower_95, upper_95)
    coverage_90 = compute_coverage(y_true, lower_90, upper_90)
    coverage_80 = compute_coverage(y_true, lower_80, upper_80)

    interval_width_95 = upper_95 - lower_95
    average_width_95 = np.mean(interval_width_95)

    calibration_error = np.mean([
        abs(coverage_80 - 0.80),
        abs(coverage_90 - 0.90),
        abs(coverage_95 - 0.95),
    ])

    results = {
        "correlation_error_uncertainty": correlation,
        "coverage_80": coverage_80,
        "coverage_90": coverage_90,
        "coverage_95": coverage_95,
        "avg_interval_width": average_width_95,
        "coverage_calibration_error": calibration_error,
    }

    if all_predictions is not None:
        empirical_coverages = []

        for confidence in [0.80, 0.90, 0.95]:
            lower, upper = compute_empirical_interval(
                all_predictions,
                confidence=confidence,
            )

            coverage = compute_coverage(
                y_true,
                lower,
                upper,
            )

            level = int(round(confidence * 100))

            results[f"empirical_coverage_{level}"] = coverage
            empirical_coverages.append(coverage)

            if level == 95:
                results["empirical_avg_interval_width"] = np.mean(
                    upper - lower
                )

        results["empirical_coverage_calibration_error"] = np.mean(
            np.abs(
                np.array(empirical_coverages)
                - np.array([0.80, 0.90, 0.95])
            )
        )

    return results


def print_uncertainty_analysis(results):
    print("\n=== Uncertainty Analysis ===")

    print(
        "Error-Uncertainty Correlation: "
        f"{results['correlation_error_uncertainty']:.4f}"
    )

    print(f"80% Coverage: {results['coverage_80']:.4f}")
    print(f"90% Coverage: {results['coverage_90']:.4f}")
    print(f"95% Coverage: {results['coverage_95']:.4f}")
    print(f"Avg 95% Interval Width: {results['avg_interval_width']:.2f}")

    if "coverage_calibration_error" in results:
        print(
            "Coverage Calibration Error: "
            f"{results['coverage_calibration_error']:.4f}"
        )

    if "empirical_coverage_95" in results:
        print("\n=== Empirical Uncertainty Analysis ===")

        print(
            "80% Coverage: "
            f"{results['empirical_coverage_80']:.4f}"
        )

        print(
            "90% Coverage: "
            f"{results['empirical_coverage_90']:.4f}"
        )

        print(
            "95% Coverage: "
            f"{results['empirical_coverage_95']:.4f}"
        )

        print(
            "Avg 95% Interval Width: "
            f"{results['empirical_avg_interval_width']:.2f}"
        )

        print(
            "Coverage Calibration Error: "
            f"{results['empirical_coverage_calibration_error']:.4f}"
        )


def top_uncertain_samples(mean_pred, std_pred, y_true, k=10):
    mean_pred, std_pred, y_true = validate_arrays(
        mean_pred,
        std_pred,
        y_true,
    )

    if np.any(std_pred < 0):
        raise ValueError("Standard deviations must be nonnegative.")

    if isinstance(k, bool) or not isinstance(k, Integral) or k <= 0:
        raise ValueError("k must be a positive integer.")

    indices = np.argsort(-std_pred)[:k]

    print("\n=== Top-K Most Uncertain Samples ===")

    for rank, index in enumerate(indices, 1):
        lower = mean_pred[index] - 1.96 * std_pred[index]
        upper = mean_pred[index] + 1.96 * std_pred[index]
        absolute_error = abs(mean_pred[index] - y_true[index])

        print(
            f"[{rank}] "
            f"Mean: {mean_pred[index]:.2f} | "
            f"Std: {std_pred[index]:.2f} | "
            f"PI: [{lower:.2f}, {upper:.2f}] | "
            f"True: {y_true[index]:.2f} | "
            f"Abs Error: {absolute_error:.2f}"
        )