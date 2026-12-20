from math import erfc, exp, pi, sqrt
from numbers import Integral

import numpy as np
import pandas as pd


def _to_numpy(values):
    return np.asarray(values, dtype=float)


def _validate_arrays(*values):
    arrays = tuple(_to_numpy(value) for value in values)
    if any(a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("Expected non-empty finite one-dimensional arrays.")
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Array lengths must match.")
    return arrays


def _validate_nonnegative(value):
    if not np.isscalar(value) or not np.isfinite(value) or value < 0:
        raise ValueError("Expected a finite non-negative scalar.")


def _validate_realized(y_true, decisions, threshold, *costs):
    y_true, decisions = _validate_arrays(y_true, decisions)
    if np.any(y_true < 0) or not np.all(np.isin(decisions, [0, 1])):
        raise ValueError("True RUL must be non-negative and decisions binary.")
    for value in (threshold, *costs):
        _validate_nonnegative(value)
    return y_true, decisions.astype(int)


def _validate_predictions(mean_pred, std_pred, threshold):
    mean_pred, std_pred = _validate_arrays(mean_pred, std_pred)
    _validate_nonnegative(threshold)
    if np.any(std_pred < 0):
        raise ValueError("Standard deviation must be non-negative.")
    return mean_pred, std_pred


def _validate_mc_predictions(all_predictions, num_samples=None):
    predictions = np.asarray(all_predictions, dtype=float)
    if (predictions.ndim != 2 or predictions.shape[0] < 2
            or predictions.shape[1] == 0 or not np.all(np.isfinite(predictions))):
        raise ValueError("Expected finite MC predictions with shape (K, N), K >= 2.")
    if num_samples is not None and predictions.shape[1] != num_samples:
        raise ValueError("MC prediction sample count must match.")
    return predictions


def _validate_grid(values):
    values = tuple(values)
    if not values:
        raise ValueError("Parameter grid must not be empty.")
    for value in values:
        _validate_nonnegative(value)
    if len(set(values)) != len(values):
        raise ValueError("Duplicate grid values.")
    return values


def _validate_probability_method(probability_method):
    if probability_method not in ("gaussian", "empirical"):
        raise ValueError("Unsupported probability method.")


def expected_empirical_excess_rul_above_threshold(
    all_predictions,
    threshold,
):
    _validate_nonnegative(threshold)
    predictions = _validate_mc_predictions(all_predictions)

    result = np.maximum(
        predictions - threshold,
        0.0,
    ).mean(axis=0)

    if not np.all(np.isfinite(result)):
        raise ValueError("Non-finite expected excess RUL.")

    return result


def _normal_cdf(x, mean=0.0, std=1.0):
    if std == 0:
        return 1.0 if x >= mean else 0.0

    return 0.5 * erfc(
        -((x - mean) / std) / sqrt(2.0)
    )


def _normal_pdf(z):
    return exp(-0.5 * z * z) / sqrt(2.0 * pi)


def compute_failure_probability(
    mean_pred,
    std_pred,
    threshold,
):
    """Estimate P(RUL <= threshold) using a Gaussian approximation."""

    from src.decision import compute_failure_probability as decision_probability

    mean_pred, std_pred = _validate_predictions(
        mean_pred,
        std_pred,
        threshold,
    )

    return decision_probability(
        mean_pred,
        std_pred,
        threshold,
    )


def expected_excess_rul_above_threshold(
    mean_pred,
    std_pred,
    threshold,
):
    """Estimate the expected RUL above the maintenance threshold."""

    mean_pred, std_pred = _validate_predictions(
        mean_pred,
        std_pred,
        threshold,
    )

    expected_excess = []

    for mean, std in zip(mean_pred, std_pred):

        if std == 0:
            value = max(mean - threshold, 0.0)

        else:
            z = (mean - threshold) / std

            density = _normal_pdf(z)
            probability = _normal_cdf(z)

            value = (
                std * density
                + (mean - threshold) * probability
            )

            value = max(value, 0.0)

        expected_excess.append(value)

    result = np.array(expected_excess)

    if not np.all(np.isfinite(result)):
        raise ValueError("Non-finite expected excess RUL.")

    return result


def compute_realized_early_maintenance_loss(
    y_true,
    decisions,
    threshold=30,
    lost_life_cost=0.5,
):
    """Calculate the realized cost of maintenance performed too early."""

    y_true, decisions = _validate_realized(
        y_true,
        decisions,
        threshold,
        lost_life_cost,
    )

    early_maintenance = (
        (decisions == 1)
        & (y_true > threshold)
    )

    wasted_life = (
        np.maximum(y_true - threshold, 0.0)
        * early_maintenance
    )

    total_penalty = (
        float(np.sum(wasted_life))
        * lost_life_cost
    )

    if not np.isfinite(total_penalty):
        raise ValueError("Non-finite early maintenance loss.")

    return total_penalty


def _build_cost_result(
    policy_name,
    y_true,
    decisions,
    threshold,
    preventive_cost,
    failure_cost,
    inspection_cost,
    lost_life_cost,
):
    """Build the realized cost summary for one maintenance policy."""

    y_true, decisions = _validate_realized(
        y_true,
        decisions,
        threshold,
        preventive_cost,
        failure_cost,
        inspection_cost,
        lost_life_cost,
    )

    actual_risk = (y_true <= threshold).astype(int)

    true_positive = int(
        np.sum(
            (decisions == 1)
            & (actual_risk == 1)
        )
    )

    false_positive = int(
        np.sum(
            (decisions == 1)
            & (actual_risk == 0)
        )
    )

    false_negative = int(
        np.sum(
            (decisions == 0)
            & (actual_risk == 1)
        )
    )

    true_negative = int(
        np.sum(
            (decisions == 0)
            & (actual_risk == 0)
        )
    )

    num_samples = len(y_true)
    num_actions = int(np.sum(decisions))

    preventive_cost_total = (
        num_actions
        * preventive_cost
    )

    failure_cost_total = (
        false_negative
        * failure_cost
    )

    inspection_cost_total = (
        num_samples
        * inspection_cost
    )

    early_loss_cost_total = (
        compute_realized_early_maintenance_loss(
            y_true=y_true,
            decisions=decisions,
            threshold=threshold,
            lost_life_cost=lost_life_cost,
        )
    )

    total_cost = (
        preventive_cost_total
        + failure_cost_total
        + inspection_cost_total
        + early_loss_cost_total
    )

    if not np.isfinite(total_cost):
        raise ValueError("Non-finite total cost.")

    return {
        "policy": policy_name,
        "threshold": threshold,
        "num_samples": num_samples,
        "num_actions": num_actions,
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "tn": true_negative,
        "preventive_cost_total": float(
            preventive_cost_total
        ),
        "failure_cost_total": float(
            failure_cost_total
        ),
        "inspection_cost_total": float(
            inspection_cost_total
        ),
        "early_loss_cost_total": float(
            early_loss_cost_total
        ),
        "total_cost": float(total_cost),
        "avg_cost_per_sample": float(
            total_cost / num_samples
        ),
    }


def simulate_reactive_policy(
    y_true,
    threshold=30,
    preventive_cost=25.0,
    failure_cost=100.0,
    inspection_cost=1.0,
    lost_life_cost=0.5,
):
    """Evaluate a policy that never performs preventive maintenance."""

    y_true = _to_numpy(y_true)

    decisions = np.zeros_like(
        y_true,
        dtype=int,
    )

    return _build_cost_result(
        policy_name="reactive",
        y_true=y_true,
        decisions=decisions,
        threshold=threshold,
        preventive_cost=preventive_cost,
        failure_cost=failure_cost,
        inspection_cost=inspection_cost,
        lost_life_cost=lost_life_cost,
    )


def simulate_preventive_oracle_policy(
    y_true,
    threshold=30,
    preventive_cost=25.0,
    failure_cost=100.0,
    inspection_cost=1.0,
    lost_life_cost=0.5,
):
    """Evaluate an oracle policy based on the true RUL."""

    y_true = _to_numpy(y_true)

    decisions = (
        y_true <= threshold
    ).astype(int)

    return _build_cost_result(
        policy_name="preventive_oracle",
        y_true=y_true,
        decisions=decisions,
        threshold=threshold,
        preventive_cost=preventive_cost,
        failure_cost=failure_cost,
        inspection_cost=inspection_cost,
        lost_life_cost=lost_life_cost,
    )


def simulate_point_estimate_policy(
    y_true,
    mean_pred,
    threshold=30,
    preventive_cost=25.0,
    failure_cost=100.0,
    inspection_cost=1.0,
    lost_life_cost=0.5,
):
    """Evaluate decisions based on the mean RUL prediction."""

    y_true, mean_pred = _validate_arrays(
        y_true,
        mean_pred,
    )

    _validate_nonnegative(threshold)

    decisions = (
        mean_pred <= threshold
    ).astype(int)

    return _build_cost_result(
        policy_name="predictive_point_estimate",
        y_true=y_true,
        decisions=decisions,
        threshold=threshold,
        preventive_cost=preventive_cost,
        failure_cost=failure_cost,
        inspection_cost=inspection_cost,
        lost_life_cost=lost_life_cost,
    )


def simulate_uncertainty_aware_policy(
    y_true,
    decisions,
    threshold=30,
    preventive_cost=25.0,
    failure_cost=100.0,
    inspection_cost=1.0,
    lost_life_cost=0.5,
):
    """Evaluate externally generated uncertainty-aware decisions."""

    y_true = _to_numpy(y_true)
    decisions = _to_numpy(decisions)

    return _build_cost_result(
        policy_name="predictive_uncertainty_aware",
        y_true=y_true,
        decisions=decisions,
        threshold=threshold,
        preventive_cost=preventive_cost,
        failure_cost=failure_cost,
        inspection_cost=inspection_cost,
        lost_life_cost=lost_life_cost,
    )


def simulate_expected_cost_policy(
    y_true,
    mean_pred,
    std_pred,
    threshold=30,
    preventive_cost=25.0,
    failure_cost=100.0,
    inspection_cost=1.0,
    lost_life_cost=0.5,
    all_predictions=None,
    probability_method="gaussian",
):
    """Choose the action with the lower expected maintenance cost."""

    y_true, mean_pred, std_pred = _validate_arrays(
        y_true,
        mean_pred,
        std_pred,
    )

    for value in (
        threshold,
        preventive_cost,
        failure_cost,
        inspection_cost,
        lost_life_cost,
    ):
        _validate_nonnegative(value)

    _validate_predictions(
        mean_pred,
        std_pred,
        threshold,
    )

    _validate_probability_method(probability_method)

    if probability_method == "gaussian":

        failure_probability = compute_failure_probability(
            mean_pred,
            std_pred,
            threshold,
        )

        expected_wasted_life = (
            expected_excess_rul_above_threshold(
                mean_pred,
                std_pred,
                threshold,
            )
        )

        survival_probability = np.empty_like(
            mean_pred,
            dtype=float,
        )

        deterministic = std_pred == 0
        stochastic = std_pred > 0

        survival_probability[deterministic] = (
            mean_pred[deterministic] > threshold
        ).astype(float)

        survival_probability[stochastic] = np.array([
            0.5 * erfc(
                ((threshold - mu) / sigma)
                / sqrt(2.0)
            )
            for mu, sigma in zip(
                mean_pred[stochastic],
                std_pred[stochastic],
            )
        ])

    else:

        from src.decision import compute_empirical_failure_probability

        all_predictions = _validate_mc_predictions(
            all_predictions,
            len(y_true),
        )

        failure_probability = (
            compute_empirical_failure_probability(
                all_predictions,
                threshold,
            )
        )

        expected_wasted_life = (
            expected_empirical_excess_rul_above_threshold(
                all_predictions,
                threshold,
            )
        )

        survival_probability = np.mean(
            all_predictions > threshold,
            axis=0,
        )

    expected_maintain_cost = (
        inspection_cost
        + preventive_cost
        + expected_wasted_life
        * lost_life_cost
    )

    expected_wait_cost = (
        inspection_cost
        + failure_probability
        * failure_cost
    )

    if (
        not np.all(np.isfinite(expected_maintain_cost))
        or not np.all(np.isfinite(expected_wait_cost))
    ):
        raise ValueError("Non-finite expected cost.")

    # Compare costs without the common inspection cost.
    economic_gap = (
        (preventive_cost - failure_cost)
        + lost_life_cost * expected_wasted_life
        + failure_cost * survival_probability
    )

    # Use the direct expression in the lower probability tail.
    direct_gap = (
        preventive_cost
        + lost_life_cost * expected_wasted_life
        - failure_cost * failure_probability
    )

    economic_gap = np.where(
        failure_probability < 0.5,
        direct_gap,
        economic_gap,
    )

    if probability_method == "empirical":
        economic_gap = direct_gap

    decisions = (economic_gap <= 0).astype(int)

    # A non-degenerate Gaussian has strictly positive survival probability.
    if (
        probability_method == "gaussian"
        and preventive_cost == failure_cost
        and failure_cost > 0
    ):
        decisions[std_pred > 0] = 0

    result = _build_cost_result(
        policy_name="expected_cost_optimal",
        y_true=y_true,
        decisions=decisions,
        threshold=threshold,
        preventive_cost=preventive_cost,
        failure_cost=failure_cost,
        inspection_cost=inspection_cost,
        lost_life_cost=lost_life_cost,
    )

    result["avg_expected_maintain_cost"] = float(
        np.mean(expected_maintain_cost)
    )

    result["avg_expected_wait_cost"] = float(
        np.mean(expected_wait_cost)
    )

    return result


def compare_maintenance_policies(
    y_true,
    mean_pred,
    std_pred,
    decisions,
    threshold=30,
    preventive_cost=25.0,
    failure_cost=100.0,
    inspection_cost=1.0,
    lost_life_cost=0.5,
    all_predictions=None,
    probability_method="gaussian",
):
    """Compare all maintenance policies under the same cost setting."""

    reactive = simulate_reactive_policy(
        y_true=y_true,
        threshold=threshold,
        preventive_cost=preventive_cost,
        failure_cost=failure_cost,
        inspection_cost=inspection_cost,
        lost_life_cost=lost_life_cost,
    )

    oracle = simulate_preventive_oracle_policy(
        y_true=y_true,
        threshold=threshold,
        preventive_cost=preventive_cost,
        failure_cost=failure_cost,
        inspection_cost=inspection_cost,
        lost_life_cost=lost_life_cost,
    )

    point_estimate = simulate_point_estimate_policy(
        y_true=y_true,
        mean_pred=mean_pred,
        threshold=threshold,
        preventive_cost=preventive_cost,
        failure_cost=failure_cost,
        inspection_cost=inspection_cost,
        lost_life_cost=lost_life_cost,
    )

    uncertainty_aware = simulate_uncertainty_aware_policy(
        y_true=y_true,
        decisions=decisions,
        threshold=threshold,
        preventive_cost=preventive_cost,
        failure_cost=failure_cost,
        inspection_cost=inspection_cost,
        lost_life_cost=lost_life_cost,
    )

    expected_cost_optimal = simulate_expected_cost_policy(
        y_true=y_true,
        mean_pred=mean_pred,
        std_pred=std_pred,
        threshold=threshold,
        preventive_cost=preventive_cost,
        failure_cost=failure_cost,
        inspection_cost=inspection_cost,
        lost_life_cost=lost_life_cost,
        all_predictions=all_predictions,
        probability_method=probability_method,
    )

    results = pd.DataFrame(
        [
            reactive,
            oracle,
            point_estimate,
            uncertainty_aware,
            expected_cost_optimal,
        ]
    )

    reactive_cost = reactive["total_cost"]

    results["cost_savings_vs_reactive"] = (
        reactive_cost - results["total_cost"]
    )

    results["cost_reduction_vs_reactive_pct"] = (
        results["cost_savings_vs_reactive"]
        / reactive_cost
        * 100.0
        if reactive_cost > 0
        else np.nan
    )

    return results


def evaluate_top_decision_settings(
    y_true,
    mean_pred,
    std_pred,
    thresholds,
    alphas,
    top_k=3,
    preventive_cost=25.0,
    failure_cost=100.0,
    inspection_cost=1.0,
    lost_life_cost=0.5,
    all_predictions=None,
    probability_method="gaussian",
):
    """Rank threshold-alpha settings by realized total cost."""

    from src.decision import decision_summary

    thresholds = _validate_grid(thresholds)
    alphas = _validate_grid(alphas)

    if any(alpha > 1 for alpha in alphas):
        raise ValueError("Alpha must be between zero and one.")

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, Integral)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer.")

    _validate_probability_method(probability_method)

    rows = []

    for threshold in thresholds:

        for alpha in alphas:

            decision_results = decision_summary(
                y_true=y_true,
                mean_pred=mean_pred,
                std_pred=std_pred,
                threshold=threshold,
                alpha=alpha,
                all_predictions=all_predictions,
                probability_method=probability_method,
            )

            policy_result = simulate_uncertainty_aware_policy(
                y_true=y_true,
                decisions=decision_results["decisions"],
                threshold=threshold,
                preventive_cost=preventive_cost,
                failure_cost=failure_cost,
                inspection_cost=inspection_cost,
                lost_life_cost=lost_life_cost,
            )

            rows.append(
                {
                    "threshold": threshold,
                    "alpha": alpha,
                    "num_actions": int(
                        policy_result["num_actions"]
                    ),
                    "tp": int(
                        policy_result["tp"]
                    ),
                    "fp": int(
                        policy_result["fp"]
                    ),
                    "fn": int(
                        policy_result["fn"]
                    ),
                    "tn": int(
                        policy_result["tn"]
                    ),
                    "preventive_cost_total": float(
                        policy_result[
                            "preventive_cost_total"
                        ]
                    ),
                    "failure_cost_total": float(
                        policy_result[
                            "failure_cost_total"
                        ]
                    ),
                    "inspection_cost_total": float(
                        policy_result[
                            "inspection_cost_total"
                        ]
                    ),
                    "early_loss_cost_total": float(
                        policy_result[
                            "early_loss_cost_total"
                        ]
                    ),
                    "total_cost": float(
                        policy_result["total_cost"]
                    ),
                    "avg_cost_per_sample": float(
                        policy_result[
                            "avg_cost_per_sample"
                        ]
                    ),
                }
            )

    results_df = (
        pd.DataFrame(rows)
        .sort_values(
            by="total_cost",
            ascending=True,
        )
        .reset_index(drop=True)
    )

    top_df = results_df.head(top_k).copy()

    return results_df, top_df


def evaluate_expected_cost_policy_over_thresholds(
    y_true,
    mean_pred,
    std_pred,
    thresholds,
    preventive_cost=25.0,
    failure_cost=100.0,
    inspection_cost=1.0,
    lost_life_cost=0.5,
    all_predictions=None,
    probability_method="gaussian",
):
    """Evaluate the expected-cost policy over several thresholds."""

    thresholds = _validate_grid(thresholds)

    _validate_probability_method(probability_method)

    rows = []

    for threshold in thresholds:

        policy_result = simulate_expected_cost_policy(
            y_true=y_true,
            mean_pred=mean_pred,
            std_pred=std_pred,
            threshold=threshold,
            preventive_cost=preventive_cost,
            failure_cost=failure_cost,
            inspection_cost=inspection_cost,
            lost_life_cost=lost_life_cost,
            all_predictions=all_predictions,
            probability_method=probability_method,
        )

        rows.append(
            {
                "threshold": threshold,
                "num_actions": policy_result[
                    "num_actions"
                ],
                "tp": policy_result["tp"],
                "fp": policy_result["fp"],
                "fn": policy_result["fn"],
                "tn": policy_result["tn"],
                "preventive_cost_total": policy_result[
                    "preventive_cost_total"
                ],
                "failure_cost_total": policy_result[
                    "failure_cost_total"
                ],
                "inspection_cost_total": policy_result[
                    "inspection_cost_total"
                ],
                "early_loss_cost_total": policy_result[
                    "early_loss_cost_total"
                ],
                "total_cost": policy_result[
                    "total_cost"
                ],
                "avg_cost_per_sample": policy_result[
                    "avg_cost_per_sample"
                ],
                "avg_expected_maintain_cost": policy_result[
                    "avg_expected_maintain_cost"
                ],
                "avg_expected_wait_cost": policy_result[
                    "avg_expected_wait_cost"
                ],
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            by="total_cost",
            ascending=True,
        )
        .reset_index(drop=True)
    )


def evaluate_cost_scenarios(
    y_true,
    mean_pred,
    std_pred,
    decisions,
    threshold=30,
    preventive_cost_list=(25.0,),
    failure_cost_list=(100.0,),
    inspection_cost_list=(1.0,),
    lost_life_cost_list=(0.5,),
    all_predictions=None,
    probability_method="gaussian",
):
    """Evaluate the policy comparison for multiple cost combinations."""

    preventive_cost_list = _validate_grid(
        preventive_cost_list
    )

    failure_cost_list = _validate_grid(
        failure_cost_list
    )

    inspection_cost_list = _validate_grid(
        inspection_cost_list
    )

    lost_life_cost_list = _validate_grid(
        lost_life_cost_list
    )

    _validate_probability_method(probability_method)

    rows = []

    for preventive_cost in preventive_cost_list:

        for failure_cost in failure_cost_list:

            for inspection_cost in inspection_cost_list:

                for lost_life_cost in lost_life_cost_list:

                    scenario_results = compare_maintenance_policies(
                        y_true=y_true,
                        mean_pred=mean_pred,
                        std_pred=std_pred,
                        decisions=decisions,
                        threshold=threshold,
                        preventive_cost=preventive_cost,
                        failure_cost=failure_cost,
                        inspection_cost=inspection_cost,
                        lost_life_cost=lost_life_cost,
                        all_predictions=all_predictions,
                        probability_method=probability_method,
                    ).copy()

                    scenario_results[
                        "preventive_cost"
                    ] = preventive_cost

                    scenario_results[
                        "failure_cost"
                    ] = failure_cost

                    scenario_results[
                        "inspection_cost"
                    ] = inspection_cost

                    scenario_results[
                        "lost_life_cost"
                    ] = lost_life_cost

                    scenario_results[
                        "failure_to_preventive_ratio"
                    ] = (
                        failure_cost / preventive_cost
                        if preventive_cost != 0
                        else np.nan
                    )

                    rows.append(scenario_results)

    return pd.concat(
        rows,
        ignore_index=True,
    )


def print_cost_comparison(df):
    print("\n=== Cost Simulation Results ===")
    print(df.to_string(index=False))


def print_top_decision_settings(df):
    print("\n=== Top Decision Settings by Cost ===")
    print(df.to_string(index=False))