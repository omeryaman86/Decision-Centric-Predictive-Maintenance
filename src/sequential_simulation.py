from numbers import Integral

import numpy as np
import pandas as pd

from src.sequential_decision import (
    sequential_decision,
    _nonnegative,
    _interval,
    _probability
)


def validate_trajectory(cycles, mean_pred, std_pred,
                        failure_cycle, all_predictions):

    cycles = np.asarray(cycles)
    mean = np.asarray(mean_pred, dtype=float)
    std = np.asarray(std_pred, dtype=float)

    if cycles.ndim != 1 or len(cycles) == 0:
        raise ValueError("Empty or invalid trajectory.")

    if cycles.dtype.kind not in "iu":
        raise ValueError("Cycles must be integers.")

    if isinstance(failure_cycle, bool) or not isinstance(
        failure_cycle, Integral
    ):
        raise ValueError("Failure cycle must be an integer.")

    start = int(cycles[0])
    end = int(failure_cycle)

    if start < 1 or end <= start:
        raise ValueError("Invalid trajectory boundaries.")

    if not np.array_equal(cycles, np.arange(start, end)):
        raise ValueError("Incomplete trajectory.")

    if mean.shape != cycles.shape or std.shape != cycles.shape:
        raise ValueError("Prediction shape mismatch.")

    for values in (mean, std):
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid predictions.")

    draws = None

    if all_predictions is not None:
        draws = np.asarray(all_predictions, dtype=float)

        if draws.ndim != 2:
            raise ValueError("Invalid MC prediction dimensions.")

        if draws.shape[0] < 2 or draws.shape[1] != len(cycles):
            raise ValueError("Invalid MC prediction shape.")

        if not np.isfinite(draws).all() or (draws < 0).any():
            raise ValueError("Invalid MC predictions.")

    return start, end, mean, std, draws


def compute_oracle(start, end, intervals, threshold,
                   cp, cf, ci, cl):

    # Minimum inspection count for each reachable cycle
    steps = {start: 1}
    parent = {}

    for cycle in range(start, end):

        if cycle not in steps:
            continue

        for interval in intervals:

            next_cycle = cycle + interval

            if next_cycle >= end:
                continue

            count = steps[cycle] + 1

            if count < steps.get(next_cycle, np.inf):
                steps[next_cycle] = count
                parent[next_cycle] = cycle

    costs = {
        cycle: count * ci + cp
        + cl * max(end - cycle - threshold, 0)
        for cycle, count in steps.items()
    }

    best_cycle = min(
        costs,
        key=lambda cycle: (costs[cycle], cycle)
    )

    if cf <= costs[best_cycle]:
        return cf, []

    path = [best_cycle]

    while path[-1] != start:
        path.append(parent[path[-1]])

    path.reverse()

    return costs[best_cycle], path


def inspection_record(cycle, action, interval, selected=None):

    return {
        "cycle": cycle,
        "action": action,
        "interval": interval,
        "failure_probability": (
            selected["failure_probability"]
            if selected is not None else np.nan
        ),
        "edg": (
            selected["edg"]
            if selected is not None else np.nan
        )
    }


def simulate_engine(
    cycles,
    mean_pred,
    std_pred,
    failure_cycle,
    policy,
    all_predictions=None,
    fixed_interval=10,
    candidate_intervals=(1, 5, 10, 20),
    threshold=30,
    alpha=0.8,
    risk_limit=0.05,
    preventive_cost=25.0,
    failure_cost=100.0,
    inspection_cost=1.0,
    lost_life_cost=0.5,
    probability_method="gaussian"
):

    start, end, mean, std, draws = validate_trajectory(
        cycles,
        mean_pred,
        std_pred,
        failure_cycle,
        all_predictions
    )

    if policy not in [f"S{i}" for i in range(1, 10)]:
        raise ValueError("Unknown policy.")

    if probability_method not in ("gaussian", "empirical"):
        raise ValueError("Unknown probability method.")

    method = probability_method

    if policy == "S4":
        method = "gaussian"
    elif policy == "S5":
        method = "empirical"

    if policy not in ("S1", "S2"):
        if method == "empirical" and draws is None:
            raise ValueError("Empirical policy requires MC draws.")

    fixed = _interval(fixed_interval)

    intervals = tuple(sorted(set(
        _interval(d) for d in candidate_intervals
    )))

    if not intervals:
        raise ValueError("Empty candidate intervals.")

    threshold = _nonnegative(threshold, "threshold")
    alpha = _probability(alpha, "alpha")
    risk_limit = _probability(risk_limit, "risk_limit")

    cp = _nonnegative(preventive_cost, "preventive_cost")
    cf = _nonnegative(failure_cost, "failure_cost")
    ci = _nonnegative(inspection_cost, "inspection_cost")
    cl = _nonnegative(lost_life_cost, "lost_life_cost")

    oracle_intervals = sorted(set(intervals + (fixed,)))

    oracle_cost, oracle_path = compute_oracle(
        start, end, oracle_intervals,
        threshold, cp, cf, ci, cl
    )

    history = []
    cycle = start
    maintained = False

    # Reactive policy
    if policy == "S1":
        cycle = end

    # Perfect-information oracle
    elif policy == "S2":

        if not oracle_path:
            cycle = end

        else:

            for a, b in zip(oracle_path, oracle_path[1:]):

                history.append(
                    inspection_record(a, "WAIT", b - a)
                )

            cycle = oracle_path[-1]
            maintained = True

            history.append(
                inspection_record(cycle, "MAINTAIN", 0)
            )

    # Predictive maintenance policies
    else:

        while cycle < end:

            i = cycle - start

            result = sequential_decision(
                mean_pred=mean[i],
                std_pred=std[i],
                policy=policy,
                fixed_interval=fixed,
                candidate_intervals=intervals,
                threshold=threshold,
                alpha=alpha,
                risk_limit=risk_limit,
                preventive_cost=cp,
                failure_cost=cf,
                inspection_cost=ci,
                lost_life_cost=cl,
                all_predictions=(
                    draws[:, i] if draws is not None else None
                ),
                probability_method=method
            )

            action = result["action"]
            interval = result["interval"]

            history.append(
                inspection_record(
                    cycle,
                    action,
                    interval,
                    result["selected"]
                )
            )

            if action == "MAINTAIN":
                maintained = True
                break

            cycle = min(cycle + interval, end)

    # Realized lifetime cost
    failed = not maintained
    inspection_count = len(history)

    maintenance_rul = end - cycle if maintained else np.nan

    inspection_total = inspection_count * ci
    preventive_total = cp if maintained else 0.0
    failure_total = cf if failed else 0.0

    early_loss = (
        cl * max(maintenance_rul - threshold, 0)
        if maintained else 0.0
    )

    total_cost = (
        inspection_total
        + preventive_total
        + failure_total
        + early_loss
    )

    waits = [
        h["interval"] for h in history
        if h["action"] == "WAIT"
    ]

    return {
        "policy": policy,
        "probability_method": (
            "none" if policy in ("S1", "S2") else method
        ),
        "start_cycle": start,
        "terminal_cycle": cycle,
        "maintained": maintained,
        "failed": failed,
        "maintenance_rul": maintenance_rul,
        "operating_cycles": cycle - start,
        "inspection_count": inspection_count,
        "inspection_cost_total": inspection_total,
        "preventive_cost_total": preventive_total,
        "failure_cost_total": failure_total,
        "early_loss_cost_total": early_loss,
        "total_cost": total_cost,
        "oracle_cost": oracle_cost,
        "maintenance_regret": total_cost - oracle_cost,
        "mean_inspection_interval": (
            float(np.mean(waits)) if waits else np.nan
        ),
        "history": history
    }


def simulate_fleet(
    trajectories,
    policies=tuple(f"S{i}" for i in range(1, 10)),
    **kwargs
):

    policies = tuple(policies)

    if not trajectories or not policies:
        raise ValueError("No engines or policies.")

    if len(set(policies)) != len(policies):
        raise ValueError("Duplicate policies.")

    rows = []
    events = []

    for unit_id, trajectory in trajectories.items():

        for policy in policies:

            result = simulate_engine(
                policy=policy,
                **trajectory,
                **kwargs
            )

            history = result.pop("history")

            rows.append({
                "unit_id": unit_id,
                **result
            })

            for event in history:

                events.append({
                    "unit_id": unit_id,
                    "policy": policy,
                    **event
                })

    event_columns = [
        "unit_id",
        "policy",
        "cycle",
        "action",
        "interval",
        "failure_probability",
        "edg"
    ]

    return (
        pd.DataFrame(rows),
        pd.DataFrame(events, columns=event_columns)
    )


def summarize_fleet(results):

    keys = ["unit_id", "policy", "probability_method"]

    if results.empty or results.duplicated(keys).any():
        raise ValueError("Invalid fleet results.")

    return results.groupby(
        ["policy", "probability_method"],
        as_index=False
    ).agg(
        num_engines=("unit_id", "size"),
        total_cost=("total_cost", "sum"),
        mean_cost=("total_cost", "mean"),
        failure_rate=("failed", "mean"),
        preventive_rate=("maintained", "mean"),
        mean_inspections=("inspection_count", "mean"),
        mean_maintenance_rul=("maintenance_rul", "mean"),
        mean_operating_cycles=("operating_cycles", "mean"),
        mean_early_loss=("early_loss_cost_total", "mean"),
        mean_regret=("maintenance_regret", "mean"),
        mean_inspection_interval=("mean_inspection_interval", "mean")
    )