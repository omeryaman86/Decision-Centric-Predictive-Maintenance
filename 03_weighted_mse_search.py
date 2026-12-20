import json
import traceback
import time
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import src.config as config
from src.experiment_runner import run_single_experiment, file_hash


STAGE = "03_weighted_mse_search"
BASELINE_STAGE = "02_baseline_screening"

DATASET = "FD001"
TARGET_COL = "piecewise_rul"
MAX_RUL = 150

MODELS = ["gru", "lstm", "cnn_lstm"]
SEEDS = [1, 7, 13, 21, 42, 55, 67, 77, 88, 99]

THRESHOLDS = [15, 20, 25, 30, 35, 40, 45, 50]
WEIGHTS = [2, 3, 4, 5, 6, 7, 8, 10]

DECISION_THRESHOLD = 30
DECISION_ALPHA = 0.8
MC_ITERATIONS = 50

FORCE_RETRAIN = True
RESUME = True

MODEL_LABELS = {
    "gru": "GRU",
    "lstm": "LSTM",
    "cnn_lstm": "CNN-LSTM",
}

RESULTS_DIR = config.RESULTS_DIR / STAGE
TABLE_DIR = config.TABLE_DIR / STAGE
FIGURE_DIR = config.FIGURE_DIR / STAGE
LOG_DIR = config.LOG_DIR / STAGE

BASELINE_PATH = (
    config.RESULTS_DIR
    / BASELINE_STAGE
    / "baseline_screening_metrics.csv"
)

RESULTS_PATH = RESULTS_DIR / "weighted_mse_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "weighted_mse_summary.csv"
RANKINGS_PATH = RESULTS_DIR / "configuration_rankings.csv"
PARETO_PATH = RESULTS_DIR / "pareto_frontier.csv"
BEST_PATH = RESULTS_DIR / "best_configurations.csv"
FINAL_PATH = RESULTS_DIR / "final_configurations.json"
COMPLETE_PATH = RESULTS_DIR / "stage_complete.json"
PLAN_PATH = RESULTS_DIR / "experiment_plan.json"

KEYS = [
    "model_type",
    "low_rul_threshold",
    "low_rul_weight",
]

RUN_KEYS = KEYS + ["seed"]

METRICS = [
    "rmse",
    "mae",
    "nasa_score",
    "unc_rmse",
    "unc_mae",
    "unc_nasa_score",
    "precision",
    "recall",
    "f1",
    "coverage_80",
    "coverage_90",
    "coverage_95",
    "avg_interval_width",
    "corr_error_uncertainty",
    "ua_total_cost",
    "ua_avg_cost_per_sample",
    "ua_num_actions",
    "expected_cost_total",
    "expected_cost_avg_cost_per_sample",
    "expected_cost_num_actions",
    "reactive_cost_reduction_pct_ua",
    "reactive_cost_reduction_pct_expected",
    "best_epoch",
    "best_val_loss",
]

NORMALIZED_METRICS = [
    "ua_cost_per_100",
    "expected_cost_per_100",
]

COMPARISON_METRICS = [
    "rmse",
    "mae",
    "nasa_score",
    "precision",
    "recall",
    "f1",
    "coverage_95",
    "ua_cost_per_100",
    "expected_cost_per_100",
]

HEATMAP_METRICS = [
    "rmse",
    "mae",
    "nasa_score",
    "precision",
    "recall",
    "f1",
    "coverage_95",
    "ua_cost_per_100",
    "expected_cost_per_100",
]

SETTINGS = dict(
    DATASET=DATASET,
    TARGET_COL=TARGET_COL,
    MAX_RUL=MAX_RUL,
    FORCE_RETRAIN=FORCE_RETRAIN,
    DETERMINISTIC=True,
    WINDOW_SIZE=30,
    DECISION_THRESHOLD=DECISION_THRESHOLD,
    DECISION_ALPHA=DECISION_ALPHA,
    MC_DROPOUT_ITERATIONS=MC_ITERATIONS,
    PREVENTIVE_COST=25.0,
    FAILURE_COST=100.0,
    INSPECTION_COST=1.0,
    LOST_LIFE_COST=0.5,
    SAVE_METRICS=True,
    SAVE_SENSOR_STATS=True,
    SAVE_CONFIG_SNAPSHOT=True,
    SAVE_PREDICTIONS=True,
    SAVE_SENSITIVITY_RESULTS=False,
    SAVE_COST_RESULTS=True,
)

REQUIRED_ARTIFACTS = {
    "config_snapshot.json",
    "split_info.json",
    "feature_columns.csv",
    "sensor_statistics.csv",
    "scaler.pkl",
    "training_history.csv",
    "predictions.csv",
    "metrics.csv",
    "decision_metrics.csv",
    "cost_comparison.csv",
    "cost_comparison_methods.csv",
    "mc_predictions.npz",
    "prediction_metadata.json",
}


def ensure_output_dirs():
    for folder in [
        RESULTS_DIR,
        TABLE_DIR,
        FIGURE_DIR,
        LOG_DIR,
        FIGURE_DIR / "heatmap_data",
    ]:
        folder.mkdir(parents=True, exist_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(data, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=4, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def write_csv(data, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    data.to_csv(temporary, index=False)
    temporary.replace(path)


def patch_config():
    original = {
        key: getattr(config, key)
        for key in SETTINGS
    }

    for key, value in SETTINGS.items():
        setattr(config, key, value)

    return original


def restore_config(original):
    for key, value in original.items():
        setattr(config, key, value)


def get_run_key(row):
    return (
        str(row["model_type"]),
        int(row["low_rul_threshold"]),
        int(row["low_rul_weight"]),
        int(row["seed"]),
    )


def expected_runs():
    return list(
        product(
            MODELS,
            THRESHOLDS,
            WEIGHTS,
            SEEDS,
        )
    )


def build_experiment_plan():
    source_dir = config.BASE_DIR / "src"

    source_hashes = {
        path.name: file_hash(path)
        for path in sorted(source_dir.glob("*.py"))
    }

    return {
        "stage": STAGE,
        "dataset": DATASET,
        "target_col": TARGET_COL,
        "max_rul": MAX_RUL,
        "models": MODELS,
        "seeds": SEEDS,
        "thresholds": THRESHOLDS,
        "weights": WEIGHTS,
        "evaluation_split": "validation",
        "final_test": False,
        "probability_methods": [
            "gaussian",
            "empirical",
        ],
        "primary_probability_method": "gaussian",
        "settings": SETTINGS,
        "selection_method": "balanced_rank",
        "selection_metrics": [
            "rmse",
            "f1",
            "ua_cost_per_100",
        ],
        "tie_break_order": [
            "ua_cost_per_100",
            "f1",
            "rmse",
            "low_rul_threshold",
            "low_rul_weight",
        ],
        "cost_normalization_samples": 100,
        "baseline_sha256": file_hash(BASELINE_PATH),
        "source_hashes": source_hashes,
        "stage_script_sha256": file_hash(
            __import__("pathlib").Path(__file__).resolve()
        ),
        "total_configurations": (
            len(MODELS)
            * len(THRESHOLDS)
            * len(WEIGHTS)
        ),
        "total_runs": len(expected_runs()),
    }


def check_run(
    row,
    model,
    loss,
    seed,
    stage,
    threshold=None,
    weight=None,
):
    expected = dict(
        dataset=DATASET,
        stage=stage,
        evaluation_split="validation",
        model_type=model,
        loss_type=loss,
        seed=seed,
        target_col=TARGET_COL,
        max_rul=MAX_RUL,
    )

    if loss == "weighted_mse":
        expected.update(
            low_rul_threshold=threshold,
            low_rul_weight=weight,
        )

    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(
                f"Invalid {key}: "
                f"{row[key]} != {value}"
            )

    name = row["experiment_name"]

    folder = (
        config.EXPERIMENTS_DIR
        / stage
        / model
        / name
    )

    checkpoint = (
        config.MODELS_DIR
        / stage
        / model
        / f"{name}.pt"
    )

    manifest = read_json(
        folder / "artifact_manifest.json"
    )

    if manifest["run_id"] != row["run_id"]:
        raise ValueError("Run ID mismatch")

    if (
        file_hash(checkpoint)
        != manifest["checkpoint_sha256"]
    ):
        raise ValueError("Checkpoint mismatch")

    if not REQUIRED_ARTIFACTS.issubset(
        manifest["files"]
    ):
        missing = (
            REQUIRED_ARTIFACTS
            - set(manifest["files"])
        )
        raise ValueError(
            f"Missing artifacts: {missing}"
        )

    for filename, digest in manifest["files"].items():
        if file_hash(folder / filename) != digest:
            raise ValueError(
                f"Artifact mismatch: {filename}"
            )

    snapshot = read_json(
        folder / "config_snapshot.json"
    )

    split = read_json(
        folder / "split_info.json"
    )

    train = set(split["train_units"])
    val = set(split["validation_units"])

    if (
        train & val
        or len(train) != 80
        or len(val) != 20
    ):
        raise ValueError("Invalid engine split")

    p = pd.read_csv(
        folder / "predictions.csv"
    )

    meta = read_json(
        folder / "prediction_metadata.json"
    )

    if (
        p.empty
        or p.sample_id.duplicated().any()
        or p.duplicated(
            ["unit_id", "cycle"]
        ).any()
        or not set(p.unit_id).issubset(val)
        or (p.padding_length != 0).any()
    ):
        raise ValueError(
            "Invalid validation samples"
        )

    if (
        meta["run_id"] != row["run_id"]
        or meta["n_samples"] != len(p)
        or meta["evaluation_split"] != "validation"
        or meta["n_iter"] != MC_ITERATIONS
    ):
        raise ValueError(
            "Invalid prediction metadata"
        )

    columns = [
        "y_true",
        "y_pred_det",
        "y_pred_mean",
        "y_pred_std",
    ]

    values = p[columns].to_numpy(dtype=float)

    if (
        not np.isfinite(values).all()
        or (values[:, 0] <= 0).any()
        or (values[:, 1:] < 0).any()
    ):
        raise ValueError("Invalid RUL values")

    with np.load(
        folder / "mc_predictions.npz"
    ) as data:

        draws = data["all_predictions"]

        if (
            draws.shape != (
                MC_ITERATIONS,
                len(p),
            )
            or not np.isfinite(draws).all()
            or (draws < 0).any()
        ):
            raise ValueError("Invalid MC draws")

        for col in [
            "sample_id",
            "unit_id",
            "cycle",
            "history_length",
            "padding_length",
        ] + columns:

            np.testing.assert_allclose(
                data[col],
                p[col],
                rtol=1e-7,
                atol=1e-8,
            )

        np.testing.assert_allclose(
            draws.mean(axis=0),
            p.y_pred_mean,
            rtol=1e-7,
            atol=1e-8,
        )

        np.testing.assert_allclose(
            draws.std(axis=0),
            p.y_pred_std,
            rtol=1e-7,
            atol=1e-8,
        )

        empirical_probability = (
            draws <= DECISION_THRESHOLD
        ).mean(axis=0)

        np.testing.assert_allclose(
            empirical_probability,
            p.prob_failure_empirical,
            rtol=1e-7,
            atol=1e-8,
        )

    for method in ["gaussian", "empirical"]:
        probability = p[
            f"prob_failure_{method}"
        ].to_numpy(dtype=float)

        if (
            not np.isfinite(probability).all()
            or (probability < 0).any()
            or (probability > 1).any()
        ):
            raise ValueError(
                f"Invalid {method} probability"
            )

        expected_decision = (
            probability >= DECISION_ALPHA
        ).astype(int)

        np.testing.assert_array_equal(
            expected_decision,
            p[f"decision_{method}"],
        )

    for total, average in [
        (
            "ua_total_cost",
            "ua_avg_cost_per_sample",
        ),
        (
            "expected_cost_total",
            "expected_cost_avg_cost_per_sample",
        ),
    ]:
        if not np.isclose(
            float(row[total]) / len(p),
            float(row[average]),
            rtol=1e-7,
            atol=1e-8,
        ):
            raise ValueError(
                "Cost normalization mismatch"
            )

    numeric = np.asarray(
        [row[metric] for metric in METRICS],
        dtype=float,
    )

    if not np.isfinite(numeric).all():
        raise ValueError("Invalid metric values")

    row["num_validation_samples"] = len(p)

    row["ua_cost_per_100"] = (
        100.0
        * float(row["ua_avg_cost_per_sample"])
    )

    row["expected_cost_per_100"] = (
        100.0
        * float(
            row["expected_cost_avg_cost_per_sample"]
        )
    )

    endpoints = p[
        [
            "unit_id",
            "cycle",
            "history_length",
            "padding_length",
            "y_true",
        ]
    ].sort_values(
        ["unit_id", "cycle"]
    ).reset_index(drop=True)

    return {
        "endpoints": endpoints,
        "train_units": train,
        "validation_units": val,
        "snapshot": snapshot,
    }


def compare_references(reference, current):
    pd.testing.assert_frame_equal(
        reference["endpoints"],
        current["endpoints"],
        check_exact=True,
    )

    for key in [
        "train_units",
        "validation_units",
    ]:
        if reference[key] != current[key]:
            raise ValueError(
                f"Reference mismatch: {key}"
            )

    reference_snapshot = reference["snapshot"]
    current_snapshot = current["snapshot"]

    excluded = {
        "stage",
        "loss_type",
        "low_rul_threshold",
        "low_rul_weight",
    }

    reference_keys = (
        set(reference_snapshot) - excluded
    )

    current_keys = (
        set(current_snapshot) - excluded
    )

    if reference_keys != current_keys:
        raise ValueError(
            "Snapshot schema mismatch"
        )

    for key in sorted(reference_keys):
        if (
            reference_snapshot[key]
            != current_snapshot[key]
        ):
            raise ValueError(
                f"Configuration mismatch: {key}"
            )


def load_baseline():
    complete = (
        config.RESULTS_DIR
        / BASELINE_STAGE
        / "stage_complete.json"
    )

    if not complete.exists():
        raise FileNotFoundError(
            "Stage 02 completion file not found"
        )

    if not BASELINE_PATH.exists():
        raise FileNotFoundError(BASELINE_PATH)

    baseline = pd.read_csv(BASELINE_PATH)

    expected = set(
        product(
            MODELS,
            ["mse", "huber"],
            SEEDS,
        )
    )

    actual = set(
        baseline[
            ["model_type", "loss_type", "seed"]
        ].itertuples(
            index=False,
            name=None,
        )
    )

    if (
        len(baseline) != len(expected)
        or actual != expected
        or baseline.run_id.duplicated().any()
    ):
        raise ValueError(
            "Incomplete Stage 02 reference"
        )

    references = {}
    verified_rows = []

    for row in baseline.to_dict("records"):
        model = row["model_type"]
        loss = row["loss_type"]
        seed = int(row["seed"])

        current = check_run(
            row=row,
            model=model,
            loss=loss,
            seed=seed,
            stage=BASELINE_STAGE,
        )

        key = (model, seed)

        if key in references:
            compare_references(
                references[key],
                current,
            )
        else:
            references[key] = current

        verified_rows.append(row)

    baseline = pd.DataFrame(verified_rows)

    print(
        f"Stage 02 verified: "
        f"{len(baseline)} runs"
    )

    return baseline, references


def initialize_plan():
    plan = build_experiment_plan()

    if RESUME and RESULTS_PATH.exists():
        if not PLAN_PATH.exists():
            raise ValueError(
                "Existing results have no experiment plan"
            )

        previous_plan = read_json(PLAN_PATH)

        if previous_plan != plan:
            raise ValueError(
                "Experiment plan changed. "
                "Use RESUME=False for a new search."
            )
    else:
        write_json(plan, PLAN_PATH)

    return plan


def load_existing_results(references):
    if not RESUME or not RESULTS_PATH.exists():
        return {}

    if RESULTS_PATH.stat().st_size == 0:
        return {}

    try:
        previous = pd.read_csv(RESULTS_PATH)
    except pd.errors.EmptyDataError:
        return {}

    valid = {}
    rejected = []
    expected = set(expected_runs())

    if previous.duplicated(RUN_KEYS).any():
        raise ValueError(
            "Duplicate runs in resume file"
        )

    for row in previous.to_dict("records"):
        key = get_run_key(row)

        if key not in expected:
            raise ValueError(
                f"Unexpected existing run: {key}"
            )

        model, threshold, weight, seed = key

        try:
            current = check_run(
                row=row,
                model=model,
                loss="weighted_mse",
                seed=seed,
                stage=STAGE,
                threshold=threshold,
                weight=weight,
            )

            compare_references(
                references[(model, seed)],
                current,
            )

            valid[key] = row

        except Exception:
            rejected.append(
                dict(
                    model_type=model,
                    low_rul_threshold=threshold,
                    low_rul_weight=weight,
                    seed=seed,
                    error=traceback.format_exc(),
                )
            )

    if rejected:
        write_csv(
            pd.DataFrame(rejected),
            LOG_DIR / "resume_rejected.csv",
        )

    print(
        f"Verified existing runs: {len(valid)}"
    )

    print(
        f"Rejected existing runs: {len(rejected)}"
    )

    return valid


def save_progress(results):
    if results:
        frame = pd.DataFrame(
            list(results.values())
        )

        frame = frame.sort_values(
            RUN_KEYS
        ).reset_index(drop=True)

        write_csv(frame, RESULTS_PATH)


def run_weighted_mse_search(references):
    results = load_existing_results(references)
    runs = expected_runs()
    total = len(runs)

    initial_completed = len(results)
    completed_now = 0
    start_time = time.perf_counter()

    save_progress(results)

    print("\n=== WEIGHTED MSE GRID SEARCH ===")
    print(f"Dataset: {DATASET}")
    print(f"RUL cap: {MAX_RUL}")
    print(f"Models: {MODELS}")
    print(f"Thresholds: {THRESHOLDS}")
    print(f"Weights: {WEIGHTS}")
    print(f"Seeds: {SEEDS}")
    print(f"Total runs: {total}")
    print(f"Already completed: {initial_completed}")
    print(f"Remaining: {total - initial_completed}")

    for i, key in enumerate(runs, 1):
        model, threshold, weight, seed = key

        if key in results:
            continue

        print("\n" + "=" * 80)
        print(f"Run {i}/{total}")
        print(
            f"Model={model}, "
            f"threshold={threshold}, "
            f"weight={weight}, "
            f"seed={seed}"
        )
        print("=" * 80)

        run_start = time.perf_counter()

        try:
            row = run_single_experiment(
                model_type=model,
                loss_type="weighted_mse",
                seed=seed,
                low_rul_threshold=threshold,
                low_rul_weight=weight,
                stage=STAGE,
                evaluation_split="validation",
                final_test=False,
                probability_methods=(
                    "gaussian",
                    "empirical",
                ),
            )

            current = check_run(
                row=row,
                model=model,
                loss="weighted_mse",
                seed=seed,
                stage=STAGE,
                threshold=threshold,
                weight=weight,
            )

            compare_references(
                references[(model, seed)],
                current,
            )

            row["runtime_seconds"] = (
                time.perf_counter() - run_start
            )

            results[key] = row
            completed_now += 1

            save_progress(results)

            elapsed = (
                time.perf_counter() - start_time
            )

            remaining = total - len(results)

            estimated_seconds = (
                elapsed
                / completed_now
                * remaining
            )

            print(
                f"RMSE: {row['rmse']:.4f}"
            )
            print(
                f"F1: {row['f1']:.4f}"
            )
            print(
                f"UA Cost/100: "
                f"{row['ua_cost_per_100']:.2f}"
            )
            print(
                f"EC Cost/100: "
                f"{row['expected_cost_per_100']:.2f}"
            )
            print(
                f"Completed: {len(results)}/{total}"
            )
            print(
                f"Estimated remaining time: "
                f"{estimated_seconds / 3600:.2f} hours"
            )

        except Exception:
            error = dict(
                model_type=model,
                low_rul_threshold=threshold,
                low_rul_weight=weight,
                seed=seed,
                error=traceback.format_exc(),
            )

            error_path = LOG_DIR / "errors.csv"

            errors = pd.DataFrame([error])

            if error_path.exists():
                errors = pd.concat(
                    [
                        pd.read_csv(error_path),
                        errors,
                    ],
                    ignore_index=True,
                )

            write_csv(errors, error_path)
            save_progress(results)

            print(error["error"])
            raise

    return pd.DataFrame(
        list(results.values())
    )


def validate_complete_results(results):
    expected = set(expected_runs())

    actual = set(
        results[RUN_KEYS].itertuples(
            index=False,
            name=None,
        )
    )

    if (
        len(results) != len(expected)
        or actual != expected
    ):
        missing = expected - actual
        unexpected = actual - expected

        raise ValueError(
            f"Incomplete experiment set. "
            f"Missing={len(missing)}, "
            f"unexpected={len(unexpected)}"
        )

    if results.run_id.duplicated().any():
        raise ValueError("Duplicate run IDs")

    if results.duplicated(RUN_KEYS).any():
        raise ValueError(
            "Duplicate experiment configurations"
        )

    if not np.isfinite(
        results[
            METRICS + NORMALIZED_METRICS
        ].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite metric values"
        )

    counts = results.groupby(KEYS).seed.nunique()

    if not (counts == len(SEEDS)).all():
        raise ValueError(
            "Incomplete seed coverage"
        )

    sample_counts = (
        results.groupby("seed")
        .num_validation_samples.nunique()
    )

    if not (sample_counts == 1).all():
        raise ValueError(
            "Inconsistent validation sample counts"
        )


def summarize_results(results):
    metrics = METRICS + NORMALIZED_METRICS

    summary = (
        results.groupby(KEYS)[metrics]
        .agg(
            [
                "mean",
                "std",
                "median",
                "min",
                "max",
            ]
        )
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()

    summary["n_seeds"] = len(SEEDS)

    summary["low_rul_threshold"] = (
        summary.low_rul_threshold.astype(int)
    )

    summary["low_rul_weight"] = (
        summary.low_rul_weight.astype(int)
    )

    summary = summary.sort_values(
        KEYS
    ).reset_index(drop=True)

    write_csv(summary, SUMMARY_PATH)

    return summary


def rank_configurations(summary):
    ranked_models = []

    for model in MODELS:
        ranked = summary[
            summary.model_type == model
        ].copy()

        ranked["rmse_rank"] = ranked[
            "rmse_mean"
        ].rank(
            method="min",
            ascending=True,
        )

        ranked["f1_rank"] = ranked[
            "f1_mean"
        ].rank(
            method="min",
            ascending=False,
        )

        ranked["cost_rank"] = ranked[
            "ua_cost_per_100_mean"
        ].rank(
            method="min",
            ascending=True,
        )

        ranked["balanced_rank"] = (
            ranked.rmse_rank
            + ranked.f1_rank
            + ranked.cost_rank
        )

        ranked = ranked.sort_values(
            [
                "balanced_rank",
                "ua_cost_per_100_mean",
                "f1_mean",
                "rmse_mean",
                "low_rul_threshold",
                "low_rul_weight",
            ],
            ascending=[
                True,
                True,
                False,
                True,
                True,
                True,
            ],
        ).reset_index(drop=True)

        ranked["selection_order"] = (
            np.arange(len(ranked)) + 1
        )

        ranked_models.append(ranked)

    rankings = pd.concat(
        ranked_models,
        ignore_index=True,
    )

    write_csv(rankings, RANKINGS_PATH)

    return rankings


def find_pareto_frontier(summary):
    fronts = []

    for model in MODELS:
        rows = summary[
            summary.model_type == model
        ].copy().reset_index(drop=True)

        objectives = np.column_stack(
            [
                rows.rmse_mean,
                -rows.f1_mean,
                rows.ua_cost_per_100_mean,
            ]
        )

        efficient = np.ones(
            len(rows),
            dtype=bool,
        )

        for i in range(len(rows)):
            no_worse = np.all(
                objectives <= objectives[i],
                axis=1,
            )

            strictly_better = np.any(
                objectives < objectives[i],
                axis=1,
            )

            dominated = np.any(
                no_worse & strictly_better
            )

            efficient[i] = not dominated

        rows["pareto_optimal"] = efficient

        fronts.append(
            rows[rows.pareto_optimal]
        )

    frontier = pd.concat(
        fronts,
        ignore_index=True,
    )

    write_csv(frontier, PARETO_PATH)

    return frontier


def select_best_by_metric(summary):
    criteria = [
        ("Best RMSE", "rmse_mean", True),
        ("Best MAE", "mae_mean", True),
        ("Best NASA", "nasa_score_mean", True),
        ("Best F1", "f1_mean", False),
        ("Best Recall", "recall_mean", False),
        (
            "Best UA Cost",
            "ua_cost_per_100_mean",
            True,
        ),
        (
            "Best Expected Cost",
            "expected_cost_per_100_mean",
            True,
        ),
    ]

    selected = []

    for model in MODELS:
        rows = summary[
            summary.model_type == model
        ]

        for label, metric, ascending in criteria:
            best = rows.sort_values(
                [
                    metric,
                    "low_rul_threshold",
                    "low_rul_weight",
                ],
                ascending=[
                    ascending,
                    True,
                    True,
                ],
            ).iloc[0].copy()

            best["selection"] = label

            selected.append(best)

    best_by_metric = pd.DataFrame(
        selected
    ).reset_index(drop=True)

    write_csv(
        best_by_metric,
        TABLE_DIR / "best_by_metric.csv",
    )

    return best_by_metric


def select_final_configurations(
    rankings,
    frontier,
):
    best = rankings[
        rankings.selection_order == 1
    ].copy().reset_index(drop=True)

    if len(best) != len(MODELS):
        raise ValueError(
            "Invalid number of selected configurations"
        )

    pareto_keys = set(
        frontier[KEYS].itertuples(
            index=False,
            name=None,
        )
    )

    for key in best[KEYS].itertuples(
        index=False,
        name=None,
    ):
        if key not in pareto_keys:
            raise ValueError(
                f"Selected configuration is dominated: {key}"
            )

    best["selection"] = "Balanced"

    write_csv(best, BEST_PATH)

    return best


def build_baseline_comparison(
    results,
    baseline,
):
    comparisons = []

    for loss in ["mse", "huber"]:
        reference = baseline[
            baseline.loss_type == loss
        ][
            [
                "model_type",
                "seed",
                "num_validation_samples",
            ] + COMPARISON_METRICS
        ].copy()

        reference = reference.rename(
            columns={
                metric: f"{metric}_baseline"
                for metric in COMPARISON_METRICS
            }
        )

        merged = results[
            RUN_KEYS
            + ["num_validation_samples"]
            + COMPARISON_METRICS
        ].merge(
            reference,
            on=[
                "model_type",
                "seed",
                "num_validation_samples",
            ],
            how="left",
            validate="many_to_one",
        )

        if len(merged) != len(results):
            raise ValueError(
                "Baseline comparison length mismatch"
            )

        baseline_columns = [
            f"{metric}_baseline"
            for metric in COMPARISON_METRICS
        ]

        if merged[baseline_columns].isna().any().any():
            raise ValueError(
                "Missing paired baseline results"
            )

        merged["baseline_loss"] = loss

        for metric in COMPARISON_METRICS:
            merged[f"{metric}_delta"] = (
                merged[metric]
                - merged[f"{metric}_baseline"]
            )

        for metric in [
            "rmse",
            "mae",
            "nasa_score",
            "ua_cost_per_100",
            "expected_cost_per_100",
        ]:
            base = merged[
                f"{metric}_baseline"
            ].to_numpy(dtype=float)

            current = merged[
                metric
            ].to_numpy(dtype=float)

            reduction = np.full(
                len(merged),
                np.nan,
            )

            np.divide(
                100.0 * (base - current),
                base,
                out=reduction,
                where=base != 0,
            )

            merged[
                f"{metric}_reduction_pct"
            ] = reduction

        for metric in [
            "precision",
            "recall",
            "f1",
            "coverage_95",
        ]:
            merged[
                f"{metric}_change_pp"
            ] = (
                100.0
                * merged[f"{metric}_delta"]
            )

        comparisons.append(merged)

    comparison = pd.concat(
        comparisons,
        ignore_index=True,
    )

    write_csv(
        comparison,
        RESULTS_DIR / "baseline_comparison.csv",
    )

    delta_columns = [
        column
        for column in comparison.columns
        if (
            column.endswith("_delta")
            or column.endswith("_reduction_pct")
            or column.endswith("_change_pp")
        )
    ]

    summary = comparison.groupby(
        KEYS + ["baseline_loss"]
    )[delta_columns].agg(
        ["mean", "std", "median"]
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()

    write_csv(
        summary,
        RESULTS_DIR
        / "baseline_comparison_summary.csv",
    )

    return comparison, summary


def export_selected_comparisons(
    comparison,
    comparison_summary,
    best,
):
    selected_keys = best[KEYS]

    selected = comparison.merge(
        selected_keys,
        on=KEYS,
        how="inner",
        validate="many_to_one",
    )

    selected_summary = comparison_summary.merge(
        selected_keys,
        on=KEYS,
        how="inner",
        validate="many_to_one",
    )

    expected = (
        len(MODELS)
        * 2
        * len(SEEDS)
    )

    if len(selected) != expected:
        raise ValueError(
            "Incomplete selected baseline comparison"
        )

    write_csv(
        selected,
        RESULTS_DIR
        / "selected_baseline_comparison.csv",
    )

    write_csv(
        selected_summary,
        TABLE_DIR
        / "selected_baseline_comparison_summary.csv",
    )


def export_seed_results(results, best):
    selected = results.merge(
        best[KEYS],
        on=KEYS,
        how="inner",
        validate="many_to_one",
    )

    if len(selected) != len(MODELS) * len(SEEDS):
        raise ValueError(
            "Incomplete selected seed results"
        )

    write_csv(
        selected,
        RESULTS_DIR / "selected_seed_results.csv",
    )

    for metric in METRICS + NORMALIZED_METRICS:
        pivot = results.pivot(
            index=KEYS,
            columns="seed",
            values=metric,
        ).reindex(columns=SEEDS)

        pivot.to_csv(
            TABLE_DIR / f"by_seed_{metric}.csv"
        )

    counts = results[
        [
            "seed",
            "num_validation_samples",
        ]
    ].drop_duplicates().sort_values("seed")

    write_csv(
        counts,
        RESULTS_DIR / "validation_sample_counts.csv",
    )


def build_paper_table(
    best,
    best_by_metric,
):
    gru_rmse = best_by_metric[
        (
            best_by_metric.model_type == "gru"
        )
        & (
            best_by_metric.selection == "Best RMSE"
        )
    ].copy()

    selected = [
        gru_rmse,
        best[best.model_type == "gru"],
        best[best.model_type == "cnn_lstm"],
        best[best.model_type == "lstm"],
    ]

    table = pd.concat(
        selected,
        ignore_index=True,
    )

    table["Model"] = table.apply(
        lambda row: (
            f"{MODEL_LABELS[row['model_type']]} "
            f"({row['selection']})"
        ),
        axis=1,
    )

    metrics = [
        "rmse",
        "mae",
        "nasa_score",
        "precision",
        "recall",
        "f1",
        "ua_cost_per_100",
        "expected_cost_per_100",
    ]

    columns = [
        "Model",
        "model_type",
        "selection",
        "low_rul_threshold",
        "low_rul_weight",
        "n_seeds",
    ]

    for metric in metrics:
        columns.extend(
            [
                f"{metric}_mean",
                f"{metric}_std",
            ]
        )

    table = table[columns].copy()

    write_csv(
        table,
        TABLE_DIR / "weighted_mse_table.csv",
    )

    return table


def format_latex_value(
    mean,
    std,
    decimals,
    bold=False,
    scientific=False,
):
    if scientific:
        scale = max(abs(mean), abs(std))

        exponent = (
            int(np.floor(np.log10(scale)))
            if scale > 0
            else 0
        )

        factor = 10.0 ** exponent

        value = (
            f"({mean / factor:.2f}"
            f"\\pm{std / factor:.2f})"
            f"\\times10^{{{exponent}}}"
        )

    else:
        value = (
            f"{mean:.{decimals}f}"
            f"\\pm{std:.{decimals}f}"
        )

    if bold:
        value = (
            r"\mathbf{" + value + "}"
        )

    return r"\revcell $" + value + "$"


def write_latex_table(table):
    metrics = [
        ("rmse", 2),
        ("mae", 2),
        ("nasa_score", 2),
        ("precision", 3),
        ("recall", 3),
        ("f1", 3),
        ("ua_cost_per_100", 0),
        ("expected_cost_per_100", 0),
    ]

    best_values = {
        "rmse": table.rmse_mean.min(),
        "f1": table.f1_mean.max(),
        "ua_cost_per_100": (
            table.ua_cost_per_100_mean.min()
        ),
    }

    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        (
            r"\caption{Performance of the proposed "
            r"decision-aware weighted loss.}"
        ),
        r"\label{tab:weighted_mse_results}",
        r"\small",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        (
            r"\textbf{Model} & "
            r"\textbf{$(T_w,\lambda)$} & "
            r"\textbf{RMSE} & "
            r"\textbf{MAE} & "
            r"\textbf{NASA Score} & "
            r"\textbf{Precision} & "
            r"\textbf{Recall} & "
            r"\textbf{F1-score} & "
            r"\textbf{Op. Cost} & "
            r"\textbf{Exp. Cost} \\"
        ),
        r"\midrule",
    ]

    for _, row in table.iterrows():
        threshold = int(
            row["low_rul_threshold"]
        )

        weight = int(
            row["low_rul_weight"]
        )

        values = [
            r"\revcell " + row["Model"],
            (
                r"\revcell "
                f"$({threshold},{weight})$"
            ),
        ]

        for metric, decimals in metrics:
            mean = float(
                row[f"{metric}_mean"]
            )

            std = float(
                row[f"{metric}_std"]
            )

            bold = (
                metric in best_values
                and mean == best_values[metric]
            )

            values.append(
                format_latex_value(
                    mean=mean,
                    std=std,
                    decimals=decimals,
                    bold=bold,
                    scientific=(
                        metric == "nasa_score"
                    ),
                )
            )

        lines.append(
            " & ".join(values) + r" \\"
        )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            "}",
            r"\end{table}",
        ]
    )

    (TABLE_DIR / "weighted_mse_table.tex").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    note = (
        "Results are reported as mean ± standard "
        "deviation over ten random seeds. "
        "Op. Cost and Exp. Cost denote realized "
        "maintenance costs under the uncertainty-aware "
        "and expected-cost-optimal policies, "
        "respectively, normalized to 100 validation "
        "samples. All configurations were selected "
        "using validation results only."
    )

    (TABLE_DIR / "weighted_mse_table_note.txt").write_text(
        note,
        encoding="utf-8",
    )


def build_heatmap_matrix(
    summary,
    model,
    metric,
):
    rows = summary[
        summary.model_type == model
    ]

    matrix = rows.pivot(
        index="low_rul_weight",
        columns="low_rul_threshold",
        values=f"{metric}_mean",
    )

    matrix = matrix.reindex(
        index=WEIGHTS,
        columns=THRESHOLDS,
    )

    if matrix.isna().any().any():
        raise ValueError(
            f"Incomplete heatmap: {model}, {metric}"
        )

    return matrix


def export_heatmap_data(summary):
    output = FIGURE_DIR / "heatmap_data"

    for model in MODELS:
        for metric in HEATMAP_METRICS:
            matrix = build_heatmap_matrix(
                summary,
                model,
                metric,
            )

            matrix.to_csv(
                output / f"{model}_{metric}_mean.csv"
            )

            std_matrix = summary[
                summary.model_type == model
            ].pivot(
                index="low_rul_weight",
                columns="low_rul_threshold",
                values=f"{metric}_std",
            ).reindex(
                index=WEIGHTS,
                columns=THRESHOLDS,
            )

            std_matrix.to_csv(
                output / f"{model}_{metric}_std.csv"
            )


def annotate_heatmap(
    axis,
    image,
    matrix,
    value_format,
):
    values = matrix.to_numpy()

    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            value = values[r, c]

            red, green, blue, _ = image.cmap(
                image.norm(value)
            )

            luminance = (
                0.2126 * red
                + 0.7152 * green
                + 0.0722 * blue
            )

            color = (
                "black"
                if luminance > 0.52
                else "white"
            )

            axis.text(
                c,
                r,
                value_format.format(value),
                ha="center",
                va="center",
                color=color,
                fontsize=8,
            )


def mark_selected_configuration(
    axis,
    selected,
):
    threshold = int(
        selected["low_rul_threshold"]
    )

    weight = int(
        selected["low_rul_weight"]
    )

    x = THRESHOLDS.index(threshold)
    y = WEIGHTS.index(weight)

    rectangle = plt.Rectangle(
        (x - 0.5, y - 0.5),
        1,
        1,
        fill=False,
        edgecolor="black",
        linewidth=2.0,
    )

    axis.add_patch(rectangle)


def plot_weighted_mse_heatmaps(
    summary,
    best,
    model,
):
    f1_matrix = build_heatmap_matrix(
        summary,
        model,
        "f1",
    )

    cost_matrix = build_heatmap_matrix(
        summary,
        model,
        "ua_cost_per_100",
    )

    selected = best[
        best.model_type == model
    ].iloc[0]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
    )

    panels = [
        (
            axes[0],
            f1_matrix,
            "YlGnBu",
            "(a) F1-score",
            "{:.3f}",
        ),
        (
            axes[1],
            cost_matrix,
            "YlOrRd_r",
            "(b) Op. Cost",
            "{:.0f}",
        ),
    ]

    for axis, matrix, cmap, title, fmt in panels:
        image = axis.imshow(
            matrix.to_numpy(),
            cmap=cmap,
            aspect="auto",
        )

        axis.set_title(title)

        axis.set_xlabel(
            r"Threshold $T_w$"
        )

        axis.set_ylabel(
            r"Weight $\lambda$"
        )

        axis.set_xticks(
            np.arange(len(THRESHOLDS))
        )

        axis.set_xticklabels(
            THRESHOLDS
        )

        axis.set_yticks(
            np.arange(len(WEIGHTS))
        )

        axis.set_yticklabels(
            WEIGHTS
        )

        annotate_heatmap(
            axis,
            image,
            matrix,
            fmt,
        )

        mark_selected_configuration(
            axis,
            selected,
        )

        figure.colorbar(
            image,
            ax=axis,
            fraction=0.046,
            pad=0.04,
        )

    figure.tight_layout(w_pad=3)

    filename = (
        "figure_3"
        if model == "lstm"
        else f"weighted_mse_heatmaps_{model}"
    )

    for extension in [
        "png",
        "pdf",
        "svg",
        "tiff",
    ]:
        figure.savefig(
            FIGURE_DIR
            / f"{filename}.{extension}",
            dpi=600,
            bbox_inches="tight",
        )

    plt.close(figure)


def plot_pareto_frontier(
    summary,
    frontier,
    best,
):
    for model in MODELS:
        rows = summary[
            summary.model_type == model
        ]

        pareto = frontier[
            frontier.model_type == model
        ]

        selected = best[
            best.model_type == model
        ].iloc[0]

        figure, axis = plt.subplots(
            figsize=(6.5, 4.5)
        )

        axis.scatter(
            rows.rmse_mean,
            rows.ua_cost_per_100_mean,
            color="lightgray",
            edgecolor="gray",
            s=40,
            alpha=0.7,
            label="All configurations",
        )

        scatter = axis.scatter(
            pareto.rmse_mean,
            pareto.ua_cost_per_100_mean,
            c=pareto.f1_mean,
            cmap="viridis",
            edgecolor="black",
            s=65,
            label="Pareto-optimal",
        )

        axis.scatter(
            selected.rmse_mean,
            selected.ua_cost_per_100_mean,
            marker="*",
            color="red",
            edgecolor="black",
            s=180,
            label="Selected configuration",
            zorder=5,
        )

        figure.colorbar(
            scatter,
            ax=axis,
            label="F1-score",
        )

        axis.set_xlabel("RMSE")

        axis.set_ylabel(
            "Op. Cost per 100 samples"
        )

        axis.set_title(
            MODEL_LABELS[model]
        )

        axis.grid(
            alpha=0.2,
        )

        axis.legend(
            fontsize=8,
        )

        figure.tight_layout()

        for extension in ["png", "pdf"]:
            figure.savefig(
                FIGURE_DIR
                / f"pareto_{model}.{extension}",
                dpi=600,
                bbox_inches="tight",
            )

        plt.close(figure)


def export_final_configurations(best):
    configurations = {}

    for _, row in best.iterrows():
        model = row["model_type"]

        configurations[model] = {
            "model_type": model,
            "loss_type": "weighted_mse",
            "low_rul_threshold": int(
                row["low_rul_threshold"]
            ),
            "low_rul_weight": int(
                row["low_rul_weight"]
            ),
            "selection": "balanced_rank",
            "balanced_rank": float(
                row["balanced_rank"]
            ),
            "validation_rmse_mean": float(
                row["rmse_mean"]
            ),
            "validation_f1_mean": float(
                row["f1_mean"]
            ),
            "validation_ua_cost_per_100_mean": float(
                row["ua_cost_per_100_mean"]
            ),
            "validation_expected_cost_per_100_mean": float(
                row["expected_cost_per_100_mean"]
            ),
        }

    final = {
        "source_stage": STAGE,
        "dataset": DATASET,
        "target_col": TARGET_COL,
        "max_rul": MAX_RUL,
        "evaluation_split": "validation",
        "official_test_used_for_selection": False,
        "selection_seeds": SEEDS,
        "threshold_grid": THRESHOLDS,
        "weight_grid": WEIGHTS,
        "selection_method": "balanced_rank",
        "primary_probability_method": "gaussian",
        "decision_threshold": DECISION_THRESHOLD,
        "decision_alpha": DECISION_ALPHA,
        "mc_dropout_iterations": MC_ITERATIONS,
        "preventive_cost": SETTINGS[
            "PREVENTIVE_COST"
        ],
        "failure_cost": SETTINGS[
            "FAILURE_COST"
        ],
        "inspection_cost": SETTINGS[
            "INSPECTION_COST"
        ],
        "lost_life_cost": SETTINGS[
            "LOST_LIFE_COST"
        ],
        "cost_normalization_samples": 100,
        "configurations": configurations,
        "experiment_plan_sha256": file_hash(
            PLAN_PATH
        ),
        "summary_sha256": file_hash(
            SUMMARY_PATH
        ),
        "rankings_sha256": file_hash(
            RANKINGS_PATH
        ),
        "best_configurations_sha256": file_hash(
            BEST_PATH
        ),
    }

    write_json(final, FINAL_PATH)


def clear_derived_outputs():
    COMPLETE_PATH.unlink(missing_ok=True)
    FINAL_PATH.unlink(missing_ok=True)

    for path in [
        SUMMARY_PATH,
        RANKINGS_PATH,
        PARETO_PATH,
        BEST_PATH,
        RESULTS_DIR / "baseline_comparison.csv",
        RESULTS_DIR / "baseline_comparison_summary.csv",
        RESULTS_DIR / "selected_baseline_comparison.csv",
        RESULTS_DIR / "selected_seed_results.csv",
        RESULTS_DIR / "validation_sample_counts.csv",
        TABLE_DIR / "weighted_mse_table.csv",
        TABLE_DIR / "weighted_mse_table.tex",
        TABLE_DIR / "weighted_mse_table_note.txt",
        TABLE_DIR / "best_by_metric.csv",
        TABLE_DIR / "selected_baseline_comparison_summary.csv",
    ]:
        path.unlink(missing_ok=True)

    for path in TABLE_DIR.glob("by_seed_*.csv"):
        path.unlink()

    for path in (
        FIGURE_DIR / "heatmap_data"
    ).glob("*.csv"):
        path.unlink()

    for pattern in [
        "figure_3.*",
        "weighted_mse_heatmaps_*",
        "pareto_*",
    ]:
        for path in FIGURE_DIR.glob(pattern):
            if path.is_file():
                path.unlink()


def print_final_summary(best):
    columns = [
        "model_type",
        "low_rul_threshold",
        "low_rul_weight",
        "rmse_mean",
        "rmse_std",
        "f1_mean",
        "f1_std",
        "ua_cost_per_100_mean",
        "ua_cost_per_100_std",
        "expected_cost_per_100_mean",
        "expected_cost_per_100_std",
        "balanced_rank",
    ]

    print("\n" + "=" * 100)
    print("SELECTED WMSE CONFIGURATIONS")
    print("=" * 100)

    print(
        best[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


def main():
    ensure_output_dirs()

    start_time = time.perf_counter()

    original = patch_config()

    try:
        baseline, references = load_baseline()

        plan = initialize_plan()

        clear_derived_outputs()

        if not RESUME:
            RESULTS_PATH.unlink(missing_ok=True)

            (
                LOG_DIR / "errors.csv"
            ).unlink(missing_ok=True)

            (
                LOG_DIR / "resume_rejected.csv"
            ).unlink(missing_ok=True)

        results = run_weighted_mse_search(
            references
        )

        validate_complete_results(results)

        results = results.sort_values(
            RUN_KEYS
        ).reset_index(drop=True)

        write_csv(results, RESULTS_PATH)

        write_csv(
            results.drop(
                columns=[
                    "num_validation_samples",
                    "ua_cost_per_100",
                    "expected_cost_per_100",
                    "runtime_seconds",
                ],
                errors="ignore",
            ),
            RESULTS_DIR / "all_results.csv",
        )

        summary = summarize_results(results)

        rankings = rank_configurations(summary)

        frontier = find_pareto_frontier(summary)

        best_by_metric = select_best_by_metric(
            summary
        )

        best = select_final_configurations(
            rankings,
            frontier,
        )

        comparison, comparison_summary = (
            build_baseline_comparison(
                results,
                baseline,
            )
        )

        export_selected_comparisons(
            comparison,
            comparison_summary,
            best,
        )

        export_seed_results(
            results,
            best,
        )

        table = build_paper_table(
            best,
            best_by_metric,
        )

        write_latex_table(table)

        export_heatmap_data(summary)

        for model in MODELS:
            plot_weighted_mse_heatmaps(
                summary,
                best,
                model,
            )

        plot_pareto_frontier(
            summary,
            frontier,
            best,
        )

        export_final_configurations(best)

        elapsed = (
            time.perf_counter() - start_time
        )

        completion = {
            "stage": STAGE,
            "status": "completed",
            "dataset": DATASET,
            "evaluation_split": "validation",
            "max_rul": MAX_RUL,
            "expected_runs": plan["total_runs"],
            "completed_runs": len(results),
            "total_configurations": len(summary),
            "selected_configurations": len(best),
            "seeds": SEEDS,
            "thresholds": THRESHOLDS,
            "weights": WEIGHTS,
            "baseline_reference_runs": len(baseline),
            "baseline_reference_verified": True,
            "artifact_validation_passed": True,
            "validation_endpoint_alignment_passed": True,
            "pareto_configurations": len(frontier),
            "elapsed_seconds_current_execution": elapsed,
            "results_sha256": file_hash(RESULTS_PATH),
            "summary_sha256": file_hash(SUMMARY_PATH),
            "final_configurations_sha256": file_hash(
                FINAL_PATH
            ),
        }

        write_json(
            completion,
            COMPLETE_PATH,
        )

        print_final_summary(best)

        print("\n=== STAGE 03 COMPLETED ===")

        print(
            f"Completed runs: "
            f"{len(results)}/{len(expected_runs())}"
        )

        print(
            f"Configurations: {len(summary)}"
        )

        print(
            f"Pareto-optimal configurations: "
            f"{len(frontier)}"
        )

        print(
            f"Elapsed time: "
            f"{elapsed / 3600:.2f} hours"
        )

        print(f"Results: {RESULTS_DIR}")
        print(f"Tables: {TABLE_DIR}")
        print(f"Figures: {FIGURE_DIR}")
        print(f"Final configurations: {FINAL_PATH}")

    finally:
        restore_config(original)


if __name__ == "__main__":
    main()