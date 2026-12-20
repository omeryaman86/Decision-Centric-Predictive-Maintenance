
from math import erfc, sqrt

import numpy as np
import pandas as pd


def validate_arrays(*arrays):
    arrays = tuple(
        np.asarray(array, dtype=np.float64)
        for array in arrays
    )

    for array in arrays:
        if array.ndim != 1:
            raise ValueError("Input arrays must be one-dimensional.")

        if array.size == 0:
            raise ValueError("Input arrays must not be empty.")

        if not np.isfinite(array).all():
            raise ValueError("Input arrays must contain finite values.")

    if any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("Input arrays must have the same shape.")

    return arrays


def validate_threshold(threshold):
    if not np.isscalar(threshold):
        raise ValueError("Threshold must be a scalar.")

    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Threshold must be finite and nonnegative.")


def validate_alpha(alpha):
    if not np.isscalar(alpha):
        raise ValueError("Alpha must be a scalar.")

    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1.")


def normal_cdf(x, mean=0.0, std=1.0):
    if not all(np.isscalar(value) for value in (x, mean, std)):
        raise ValueError("CDF inputs must be scalars.")

    x = float(x)
    mean = float(mean)
    std = float(std)

    if not np.isfinite([x, mean, std]).all():
        raise ValueError("CDF inputs must be finite.")

    if std < 0:
        raise ValueError("Standard deviation must be nonnegative.")

    if std == 0:
        return 1.0 if x >= mean else 0.0

    z = ((x - mean) / std) / sqrt(2.0)

    return 0.5 * erfc(-z)


def compute_failure_probability(mean_pred, std_pred, threshold):
    mean_pred, std_pred = validate_arrays(mean_pred, std_pred)

    validate_threshold(threshold)

    if np.any(std_pred < 0):
        raise ValueError("Standard deviations must be nonnegative.")

    probabilities = []

    for mean, std in zip(mean_pred, std_pred):
        probability = normal_cdf(
            threshold,
            mean=mean,
            std=std,
        )
        probabilities.append(probability)

    return np.array(probabilities, dtype=np.float64)


def compute_empirical_failure_probability(all_predictions, threshold):
    all_predictions = np.asarray(
        all_predictions,
        dtype=np.float64,
    )

    validate_threshold(threshold)

    if all_predictions.ndim != 2:
        raise ValueError("MC predictions must be two-dimensional.")

    if all_predictions.shape[0] < 2 or all_predictions.shape[1] == 0:
        raise ValueError("At least two MC iterations are required.")

    if not np.isfinite(all_predictions).all():
        raise ValueError("MC predictions must contain finite values.")

    return np.mean(
        all_predictions <= threshold,
        axis=0,
    )


def maintenance_trigger(prob_failure, alpha=0.8):
    prob_failure, = validate_arrays(prob_failure)

    validate_alpha(alpha)

    if np.any((prob_failure < 0) | (prob_failure > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    return (prob_failure >= alpha).astype(int)


def deterministic_maintenance_trigger(y_pred, threshold=30):
    y_pred, = validate_arrays(y_pred)

    validate_threshold(threshold)

    return (y_pred <= threshold).astype(int)


def compute_decision_metrics(y_true, decisions, threshold=30):
    y_true, decisions = validate_arrays(y_true, decisions)

    validate_threshold(threshold)

    if np.any(y_true < 0):
        raise ValueError("True RUL values must be nonnegative.")

    if not np.isin(decisions, [0, 1]).all():
        raise ValueError("Maintenance decisions must be binary.")

    decisions = decisions.astype(int)

    actual_risk = (y_true <= threshold).astype(int)

    tp = int(np.sum((decisions == 1) & (actual_risk == 1)))
    fp = int(np.sum((decisions == 1) & (actual_risk == 0)))
    fn = int(np.sum((decisions == 0) & (actual_risk == 1)))
    tn = int(np.sum((decisions == 0) & (actual_risk == 0)))

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "num_triggers": int(np.sum(decisions)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "decisions": decisions,
        "actual_risk": actual_risk,
    }


def decision_summary(
    y_true,
    mean_pred,
    std_pred,
    threshold=30,
    alpha=0.8,
    all_predictions=None,
    probability_method="gaussian",
):
    y_true, mean_pred, std_pred = validate_arrays(
        y_true,
        mean_pred,
        std_pred,
    )

    validate_threshold(threshold)
    validate_alpha(alpha)

    if np.any(y_true < 0):
        raise ValueError("True RUL values must be nonnegative.")

    if np.any(std_pred < 0):
        raise ValueError("Standard deviations must be nonnegative.")

    if probability_method == "gaussian":
        prob_failure = compute_failure_probability(
            mean_pred,
            std_pred,
            threshold,
        )

    elif probability_method == "empirical":
        if all_predictions is None:
            raise ValueError("MC predictions are required.")

        prob_failure = compute_empirical_failure_probability(
            all_predictions,
            threshold,
        )

        if prob_failure.shape != y_true.shape:
            raise ValueError("MC predictions and true RUL must align.")

    else:
        raise ValueError(
            f"Unsupported probability method: {probability_method}"
        )

    decisions = maintenance_trigger(
        prob_failure,
        alpha=alpha,
    )

    metrics = compute_decision_metrics(
        y_true,
        decisions,
        threshold,
    )

    return {
        "threshold": threshold,
        "alpha": alpha,
        "num_triggers": metrics["num_triggers"],
        "tp": metrics["tp"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tn": metrics["tn"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "prob_failure": prob_failure,
        "decisions": metrics["decisions"],
        "actual_risk": metrics["actual_risk"],
    }


def compute_brier_score(y_true, prob_failure, threshold=30):
    y_true, prob_failure = validate_arrays(
        y_true,
        prob_failure,
    )

    validate_threshold(threshold)

    if np.any(y_true < 0):
        raise ValueError("True RUL values must be nonnegative.")

    if np.any((prob_failure < 0) | (prob_failure > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    actual_risk = (y_true <= threshold).astype(int)

    return float(
        np.mean((prob_failure - actual_risk) ** 2)
    )


def probability_calibration(
    y_true,
    prob_failure,
    threshold=30,
    n_bins=10,
):
    y_true, prob_failure = validate_arrays(
        y_true,
        prob_failure,
    )

    brier_score = compute_brier_score(
        y_true,
        prob_failure,
        threshold,
    )

    if (
        isinstance(n_bins, (bool, np.bool_))
        or not isinstance(n_bins, (int, np.integer))
        or n_bins <= 0
    ):
        raise ValueError("Number of bins must be a positive integer.")

    actual_risk = (y_true <= threshold).astype(int)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_indices = np.searchsorted(
        bin_edges,
        prob_failure,
        side="right",
    ) - 1

    bin_indices = np.clip(
        bin_indices,
        0,
        n_bins - 1,
    )

    rows = []
    calibration_error = 0.0

    for index in range(n_bins):
        mask = bin_indices == index
        count = int(np.sum(mask))

        if count == 0:
            continue

        mean_probability = float(
            np.mean(prob_failure[mask])
        )

        observed_frequency = float(
            np.mean(actual_risk[mask])
        )

        gap = abs(
            mean_probability - observed_frequency
        )

        calibration_error += (
            count / len(y_true)
        ) * gap

        rows.append(
            {
                "bin_lower": bin_edges[index],
                "bin_upper": bin_edges[index + 1],
                "count": count,
                "mean_probability": mean_probability,
                "observed_frequency": observed_frequency,
                "calibration_gap": gap,
            }
        )

    return {
        "brier_score": brier_score,
        "expected_calibration_error": float(calibration_error),
        "reliability_table": pd.DataFrame(rows),
    }


def print_decision_summary(results):
    print("\n=== Decision Layer Summary ===")
    print(f"Threshold (RUL): {results['threshold']}")
    print(f"Probability threshold alpha: {results['alpha']}")
    print(f"Triggered maintenance: {results['num_triggers']}")
    print(f"TP: {results['tp']}")
    print(f"FP: {results['fp']}")
    print(f"FN: {results['fn']}")
    print(f"TN: {results['tn']}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1: {results['f1']:.4f}")


def print_sample_decisions(
    y_true,
    mean_pred,
    std_pred,
    prob_failure,
    decisions,
    k=10,
):
    y_true, mean_pred, std_pred, prob_failure, decisions = (
        validate_arrays(
            y_true,
            mean_pred,
            std_pred,
            prob_failure,
            decisions,
        )
    )

    if np.any(y_true < 0):
        raise ValueError("True RUL values must be nonnegative.")

    if np.any(std_pred < 0):
        raise ValueError("Standard deviations must be nonnegative.")

    if np.any((prob_failure < 0) | (prob_failure > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    if not np.isin(decisions, [0, 1]).all():
        raise ValueError("Maintenance decisions must be binary.")

    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or k <= 0
    ):
        raise ValueError("k must be a positive integer.")

    print("\n=== Sample Maintenance Decisions ===")

    for index in range(min(k, len(y_true))):
        action = "MAINTAIN" if decisions[index] == 1 else "WAIT"

        print(
            f"[{index}] "
            f"True RUL: {y_true[index]} | "
            f"Pred Mean: {mean_pred[index]:.2f} | "
            f"Std: {std_pred[index]:.2f} | "
            f"P(RUL<=T): {prob_failure[index]:.4f} | "
            f"Decision: {action}"
        )


def sensitivity_analysis(
    y_true,
    mean_pred,
    std_pred,
    thresholds=(20, 30, 40, 50),
    alphas=(0.6, 0.7, 0.8, 0.9),
    all_predictions=None,
    probability_method="gaussian",
):
    thresholds = tuple(thresholds)
    alphas = tuple(alphas)

    if not thresholds or not alphas:
        raise ValueError("Sensitivity grids must not be empty.")

    for threshold in thresholds:
        validate_threshold(threshold)

    for alpha in alphas:
        validate_alpha(alpha)

    if len(set(thresholds)) != len(thresholds):
        raise ValueError("Duplicate thresholds are not allowed.")

    if len(set(alphas)) != len(alphas):
        raise ValueError("Duplicate alpha values are not allowed.")

    rows = []

    for threshold in thresholds:
        for alpha in alphas:
            result = decision_summary(
                y_true=y_true,
                mean_pred=mean_pred,
                std_pred=std_pred,
                threshold=threshold,
                alpha=alpha,
                all_predictions=all_predictions,
                probability_method=probability_method,
            )

            rows.append(
                {
                    "threshold": threshold,
                    "alpha": alpha,
                    "num_triggers": result["num_triggers"],
                    "tp": result["tp"],
                    "fp": result["fp"],
                    "fn": result["fn"],
                    "tn": result["tn"],
                    "precision": result["precision"],
                    "recall": result["recall"],
                    "f1": result["f1"],
                }
            )

    return pd.DataFrame(rows)


def print_sensitivity_analysis(df):
    print("\n=== Sensitivity Analysis ===")
    print(df.to_string(index=False))
