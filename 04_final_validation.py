import json
import time
import traceback
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

import src.config as config

from src.experiment_runner import (
    run_single_experiment,
    file_hash,
    fingerprint,
    build_config_snapshot,
)
from src.data_loader import load_rul_data, load_test_data


STAGE = "04_final_validation"
DATASET = "FD001"
TARGET_COL = "piecewise_rul"

PRIMARY_CAP = 150
ROBUSTNESS_CAPS = [125, 160]

MODELS = ["cnn_lstm", "gru", "lstm"]
LOSSES = ["mse", "huber", "weighted_mse"]

MODEL_LABELS = {
    "cnn_lstm": "CNN-LSTM",
    "gru": "GRU",
    "lstm": "LSTM",
}

LOSS_LABELS = {
    "mse": "MSE",
    "huber": "Huber",
    "weighted_mse": "Weighted MSE",
}

ROBUSTNESS_SEEDS = [1, 7, 13, 21, 42, 55, 67, 77, 88, 99]
NEW_SEEDS = [3, 11, 19, 29, 37, 47, 59, 71, 83, 97]
PRIMARY_SEEDS = ROBUSTNESS_SEEDS + NEW_SEEDS

DECISION_THRESHOLD = 30
DECISION_ALPHA = 0.8
MC_ITERATIONS = 50

PROBABILITY_METHODS = ("gaussian", "empirical")

FORCE_RETRAIN = True
RESUME = True

PRIMARY_RUNS = len(MODELS) * len(LOSSES) * len(PRIMARY_SEEDS)

ROBUSTNESS_RUNS = (
    len(ROBUSTNESS_CAPS)
    * len(MODELS)
    * len(LOSSES)
    * len(ROBUSTNESS_SEEDS)
)

TOTAL_RUNS = PRIMARY_RUNS + ROBUSTNESS_RUNS

RESULTS_DIR = config.RESULTS_DIR / STAGE
TABLE_DIR = config.TABLE_DIR / STAGE
LOG_DIR = config.LOG_DIR / STAGE

SOURCE = config.RESULTS_DIR / "03_weighted_mse_search"

PLAN_PATH = RESULTS_DIR / "experiment_plan.json"
RESULTS_PATH = RESULTS_DIR / "final_validation_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "final_summary.csv"
COMPLETE_PATH = RESULTS_DIR / "stage_complete.json"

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

SUMMARY_METRICS = METRICS + [
    "ua_cost_per_100",
    "expected_cost_per_100",
]

PAPER_COLUMNS = [
    ("rmse", "RMSE", 2),
    ("mae", "MAE", 2),
    ("nasa_score", "NASA Score", 2),
    ("precision", "Precision", 3),
    ("recall", "Recall", 3),
    ("f1", "F1-score", 3),
    ("ua_cost_per_100", "Op. Cost", 2),
    ("expected_cost_per_100", "Exp. Cost", 2),
]

SETTINGS = dict(
    DATASET=DATASET,
    TARGET_COL=TARGET_COL,
    MAX_RUL=PRIMARY_CAP,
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
    SAVE_METRICS=False,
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


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def write_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def validate_fields(data, expected, name):
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(
                f"{name}: {key} mismatch "
                f"({data.get(key)} != {value})"
            )


def load_selection():
    done = read_json(SOURCE / "stage_complete.json")
    selected = read_json(SOURCE / "final_configurations.json")

    expected_completion = dict(
        stage="03_weighted_mse_search",
        status="completed",
        dataset=DATASET,
        evaluation_split="validation",
        max_rul=PRIMARY_CAP,
        expected_runs=1920,
        completed_runs=1920,
        selected_configurations=3,
        artifact_validation_passed=True,
        validation_endpoint_alignment_passed=True,
    )

    validate_fields(done, expected_completion, "Stage 03 completion")

    if done["final_configurations_sha256"] != file_hash(
        SOURCE / "final_configurations.json"
    ):
        raise ValueError("Selection hash mismatch")

    reference_files = [
        ("experiment_plan_sha256", "experiment_plan.json"),
        ("summary_sha256", "weighted_mse_summary.csv"),
        ("rankings_sha256", "configuration_rankings.csv"),
        ("best_configurations_sha256", "best_configurations.csv"),
    ]

    for key, filename in reference_files:
        if selected[key] != file_hash(SOURCE / filename):
            raise ValueError(f"Stage 03 hash mismatch: {filename}")

    if done["results_sha256"] != file_hash(
        SOURCE / "weighted_mse_metrics.csv"
    ):
        raise ValueError("Stage 03 results hash mismatch")

    expected_protocol = dict(
        source_stage="03_weighted_mse_search",
        dataset=DATASET,
        target_col=TARGET_COL,
        max_rul=PRIMARY_CAP,
        evaluation_split="validation",
        official_test_used_for_selection=False,
        selection_method="balanced_rank",
        selection_seeds=ROBUSTNESS_SEEDS,
        decision_threshold=DECISION_THRESHOLD,
        decision_alpha=DECISION_ALPHA,
        mc_dropout_iterations=MC_ITERATIONS,
        primary_probability_method="gaussian",
        preventive_cost=SETTINGS["PREVENTIVE_COST"],
        failure_cost=SETTINGS["FAILURE_COST"],
        inspection_cost=SETTINGS["INSPECTION_COST"],
        lost_life_cost=SETTINGS["LOST_LIFE_COST"],
        cost_normalization_samples=100,
    )

    validate_fields(selected, expected_protocol, "Stage 03 selection")

    configs = selected["configurations"]

    if set(configs) != set(MODELS):
        raise ValueError("Missing model selection")

    for model, row in configs.items():
        validate_fields(
            row,
            dict(
                model_type=model,
                loss_type="weighted_mse",
                selection="balanced_rank",
            ),
            "Selected configuration",
        )

        if row["low_rul_threshold"] not in selected["threshold_grid"]:
            raise ValueError(f"Invalid threshold: {model}")

        if row["low_rul_weight"] not in selected["weight_grid"]:
            raise ValueError(f"Invalid weight: {model}")

    return configs


def get_loss_parameters(configs, model, loss):
    if loss != "weighted_mse":
        return None, None

    selected = configs[model]

    return (
        selected["low_rul_threshold"],
        selected["low_rul_weight"],
    )


def expected_runs():
    runs = [
        (cap, model, loss, seed)
        for cap in [PRIMARY_CAP, *ROBUSTNESS_CAPS]
        for model, loss, seed in product(
            MODELS,
            LOSSES,
            PRIMARY_SEEDS if cap == PRIMARY_CAP else ROBUSTNESS_SEEDS,
        )
    ]

    if len(runs) != TOTAL_RUNS or len(set(runs)) != TOTAL_RUNS:
        raise ValueError("Invalid experiment plan")

    return runs


def build_experiment_plan(configs):
    return dict(
        stage=STAGE,
        dataset=DATASET,
        evaluation_split="test",
        final_test=True,
        primary_rul_cap=PRIMARY_CAP,
        robustness_rul_caps=ROBUSTNESS_CAPS,
        primary_seeds=PRIMARY_SEEDS,
        robustness_seeds=ROBUSTNESS_SEEDS,
        additional_seeds=NEW_SEEDS,
        models=MODELS,
        losses=LOSSES,
        configurations=configs,
        settings=SETTINGS,
        probability_methods=list(PROBABILITY_METHODS),
        expected_runs=TOTAL_RUNS,
        primary_runs=PRIMARY_RUNS,
        robustness_runs=ROBUSTNESS_RUNS,
        source_selection_sha256=file_hash(
            SOURCE / "final_configurations.json"
        ),
        script_sha256=file_hash(Path(__file__)),
        source_hashes={
            path.name: file_hash(path)
            for path in sorted(
                Path(config.__file__).parent.glob("*.py")
            )
        },
    )


def print_experiment_plan(configs):
    print("\n" + "=" * 80)
    print("STAGE 04 - FINAL VALIDATION")
    print("=" * 80)

    print(f"Dataset: {DATASET}")
    print("Evaluation: Official test set")
    print(f"Target: {TARGET_COL}")
    print(f"Primary RUL cap: {PRIMARY_CAP}")
    print(f"Robustness caps: {ROBUSTNESS_CAPS}")
    print(f"Primary seeds: {len(PRIMARY_SEEDS)}")
    print(f"Robustness seeds: {len(ROBUSTNESS_SEEDS)}")
    print(f"MC Dropout iterations: {MC_ITERATIONS}")
    print(f"Decision threshold: {DECISION_THRESHOLD}")
    print(f"Probability threshold: {DECISION_ALPHA}")
    print(f"Force retrain: {FORCE_RETRAIN}")
    print(f"Resume: {RESUME}")

    print(f"\nPrimary seeds: {PRIMARY_SEEDS}")
    print(f"Robustness seeds: {ROBUSTNESS_SEEDS}")

    print("\nStage 03 reference")
    print("-" * 80)
    print("Completed runs: 1920/1920")
    print("Reference verification: PASSED")
    print("Selection method: Balanced Rank")
    print("Selection split: Validation")

    print("\nSelected WMSE configurations")
    print("-" * 80)
    print(f"{'Model':<20}{'Threshold':>15}{'Weight':>15}")
    print("-" * 80)

    for model in MODELS:
        threshold, weight = get_loss_parameters(
            configs, model, "weighted_mse"
        )

        print(
            f"{MODEL_LABELS[model]:<20}"
            f"{threshold:>15}"
            f"{weight:>15.1f}"
        )

    print("\nPrimary experiment configurations")
    print("-" * 80)

    print(
        f"{'Model':<15}"
        f"{'Loss':<20}"
        f"{'Threshold':>12}"
        f"{'Weight':>12}"
        f"{'Seeds':>10}"
    )

    print("-" * 80)

    for model, loss in product(MODELS, LOSSES):
        threshold, weight = get_loss_parameters(configs, model, loss)

        threshold = "-" if threshold is None else str(threshold)
        weight = "-" if weight is None else f"{weight:.1f}"

        print(
            f"{MODEL_LABELS[model]:<15}"
            f"{LOSS_LABELS[loss]:<20}"
            f"{threshold:>12}"
            f"{weight:>12}"
            f"{len(PRIMARY_SEEDS):>10}"
        )

    print("-" * 80)
    print(f"Primary runs: {PRIMARY_RUNS}")
    print(f"Robustness runs: {ROBUSTNESS_RUNS}")
    print(f"Total runs: {TOTAL_RUNS}")
    print("=" * 80)


def check_run(row, cap, model, loss, seed, threshold, weight):
    expected = dict(
        dataset=DATASET,
        stage=STAGE,
        evaluation_split="test",
        model_type=model,
        loss_type=loss,
        seed=seed,
        target_col=TARGET_COL,
        max_rul=cap,
    )

    if loss == "weighted_mse":
        expected.update(
            low_rul_threshold=threshold,
            low_rul_weight=weight,
        )

    validate_fields(row, expected, "Experiment")

    name = row["experiment_name"]

    folder = config.EXPERIMENTS_DIR / STAGE / model / name
    checkpoint = config.MODELS_DIR / STAGE / model / f"{name}.pt"

    manifest = read_json(folder / "artifact_manifest.json")

    if manifest["run_id"] != row["run_id"]:
        raise ValueError("Run ID mismatch")

    if file_hash(checkpoint) != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")

    missing = REQUIRED_ARTIFACTS - set(manifest["files"])

    if missing:
        raise ValueError(f"Missing artifacts: {missing}")

    for filename, digest in manifest["files"].items():
        if file_hash(folder / filename) != digest:
            raise ValueError(f"Artifact hash mismatch: {filename}")

    snapshot = read_json(folder / "config_snapshot.json")
    split = read_json(folder / "split_info.json")

    train = set(split["train_units"])
    val = set(split["validation_units"])

    if (
        train & val
        or len(train) != 80
        or len(val) != 20
        or train | val != set(range(1, 101))
    ):
        raise ValueError("Invalid engine split")

    predictions = pd.read_csv(folder / "predictions.csv")
    metadata = read_json(folder / "prediction_metadata.json")

    if (
        len(predictions) != 100
        or predictions.sample_id.duplicated().any()
        or predictions.unit_id.duplicated().any()
        or predictions.duplicated(["unit_id", "cycle"]).any()
        or set(predictions.unit_id) != set(range(1, 101))
    ):
        raise ValueError("Invalid official test samples")

    validate_fields(
        metadata,
        dict(
            run_id=row["run_id"],
            n_samples=len(predictions),
            evaluation_split="test",
            n_iter=MC_ITERATIONS,
        ),
        "Prediction metadata",
    )

    columns = [
        "y_true",
        "y_pred_det",
        "y_pred_mean",
        "y_pred_std",
    ]

    values = predictions[columns].to_numpy(dtype=float)

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid RUL values")

    with np.load(folder / "mc_predictions.npz") as data:
        draws = data["all_predictions"]

        if (
            draws.shape != (MC_ITERATIONS, len(predictions))
            or not np.isfinite(draws).all()
            or (draws < 0).any()
        ):
            raise ValueError("Invalid MC predictions")

        alignment_columns = [
            "sample_id",
            "unit_id",
            "cycle",
            "history_length",
            "padding_length",
        ] + columns

        for column in alignment_columns:
            np.testing.assert_allclose(
                data[column],
                predictions[column],
                rtol=1e-7,
                atol=1e-8,
            )

        np.testing.assert_allclose(
            draws.mean(axis=0),
            predictions.y_pred_mean,
            rtol=1e-7,
            atol=1e-8,
        )

        np.testing.assert_allclose(
            draws.std(axis=0),
            predictions.y_pred_std,
            rtol=1e-7,
            atol=1e-8,
        )

        empirical = (draws <= DECISION_THRESHOLD).mean(axis=0)

        np.testing.assert_allclose(
            empirical,
            predictions.prob_failure_empirical,
            rtol=1e-7,
            atol=1e-8,
        )

    for method in PROBABILITY_METHODS:
        probability = predictions[
            f"prob_failure_{method}"
        ].to_numpy(dtype=float)

        if (
            not np.isfinite(probability).all()
            or (probability < 0).any()
            or (probability > 1).any()
        ):
            raise ValueError(f"Invalid probability: {method}")

        decision = (probability >= DECISION_ALPHA).astype(int)

        np.testing.assert_array_equal(
            decision,
            predictions[f"decision_{method}"],
        )

    cost_columns = [
        ("ua_total_cost", "ua_avg_cost_per_sample"),
        (
            "expected_cost_total",
            "expected_cost_avg_cost_per_sample",
        ),
    ]

    for total, average in cost_columns:
        if not np.isclose(
            float(row[total]) / len(predictions),
            float(row[average]),
            rtol=1e-7,
            atol=1e-8,
        ):
            raise ValueError("Cost normalization mismatch")

    numeric = np.asarray(
        [row[metric] for metric in METRICS],
        dtype=float,
    )

    if not np.isfinite(numeric).all():
        raise ValueError("Invalid metric values")

    row["num_test_samples"] = len(predictions)

    row["ua_cost_per_100"] = (
        100.0 * float(row["ua_avg_cost_per_sample"])
    )

    row["expected_cost_per_100"] = (
        100.0 * float(row["expected_cost_avg_cost_per_sample"])
    )

    endpoints = predictions[
        [
            "unit_id",
            "cycle",
            "history_length",
            "padding_length",
            "y_true",
        ]
    ].sort_values(["unit_id", "cycle"]).reset_index(drop=True)

    return dict(
        endpoints=endpoints,
        train_units=train,
        validation_units=val,
        snapshot=snapshot,
    )


def verify_run(row, cap, model, loss, seed, threshold, weight):
    reference = check_run(
        row, cap, model, loss, seed, threshold, weight
    )

    snapshot = reference["snapshot"]

    expected = build_config_snapshot(
        model,
        loss,
        seed,
        config.LOW_RUL_THRESHOLD if threshold is None else threshold,
        config.LOW_RUL_WEIGHT if weight is None else weight,
    )

    expected.update(
        stage=STAGE,
        evaluation_split="test",
        deterministic=True,
        mc_seed=seed + 1000,
        probability_methods=list(PROBABILITY_METHODS),
    )

    validate_fields(snapshot, expected, "Configuration snapshot")

    if fingerprint(snapshot) != row["run_id"]:
        raise ValueError("Configuration fingerprint mismatch")

    for name, digest in snapshot["source_hashes"].items():
        source_path = Path(config.__file__).parent / name

        if file_hash(source_path) != digest:
            raise ValueError(f"Source changed: {name}")

    folder = (
        config.EXPERIMENTS_DIR
        / STAGE
        / model
        / row["experiment_name"]
    )

    stored = pd.read_csv(folder / "metrics.csv").iloc[0]

    for metric in METRICS:
        if not np.isclose(
            float(stored[metric]),
            float(row[metric]),
            rtol=1e-9,
            atol=1e-9,
        ):
            raise ValueError(f"Metric mismatch: {metric}")

    return reference


def verify_alignment(
    reference,
    official_rul,
    official_cycles,
    endpoint_reference,
    split_references,
    preprocessing_references,
    seed,
):
    endpoints = reference["endpoints"]

    np.testing.assert_array_equal(
        endpoints.y_true.to_numpy(),
        official_rul,
    )

    np.testing.assert_array_equal(
        endpoints.cycle.to_numpy(),
        official_cycles,
    )

    if endpoint_reference is None:
        endpoint_reference = endpoints.copy()
    else:
        pd.testing.assert_frame_equal(
            endpoint_reference,
            endpoints,
            check_exact=True,
        )

    split = (
        reference["train_units"],
        reference["validation_units"],
    )

    if seed in split_references and split_references[seed] != split:
        raise ValueError("Paired engine split mismatch")

    split_references[seed] = split

    preprocessing = {
        key: reference["snapshot"][key]
        for key in (
            "feature_columns",
            "scaler_mean",
            "scaler_scale",
            "train_data_hash",
        )
    }

    if (
        seed in preprocessing_references
        and preprocessing_references[seed] != preprocessing
    ):
        raise ValueError("Paired preprocessing mismatch")

    preprocessing_references[seed] = preprocessing

    return endpoint_reference


def load_existing_results(runs):
    existing = {}

    if not RESUME or not RESULTS_PATH.exists():
        return existing

    for row in pd.read_csv(RESULTS_PATH).to_dict("records"):
        key = (
            int(row["max_rul"]),
            row["model_type"],
            row["loss_type"],
            int(row["seed"]),
        )

        if key not in runs or key in existing:
            raise ValueError("Unexpected or duplicate progress row")

        existing[key] = row

    return existing


def print_run_header(index, cap, model, loss, seed, threshold, weight):
    group = "PRIMARY" if cap == PRIMARY_CAP else "ROBUSTNESS"

    print("\n" + "=" * 80)

    print(
        f"[{index}/{TOTAL_RUNS}] {group} | "
        f"{MODEL_LABELS[model]} | {LOSS_LABELS[loss]} | "
        f"Cap={cap} | Seed={seed}"
    )

    if loss == "weighted_mse":
        print(f"WMSE threshold: {threshold} | Weight: {weight}")

    print("-" * 80)


def print_run_result(
    row,
    completed,
    elapsed,
    trained_runs,
    training_seconds,
    resumed,
):
    remaining = TOTAL_RUNS - completed
    progress = 100.0 * completed / TOTAL_RUNS

    eta = (
        format_duration(training_seconds / trained_runs * remaining)
        if trained_runs
        else "N/A"
    )

    status = "RESUMED" if resumed else "COMPLETED"

    print(f"\nStatus: {status}")
    print(f"RMSE: {row['rmse']:.4f}")
    print(f"MAE: {row['mae']:.4f}")
    print(f"NASA Score: {row['nasa_score']:.4f}")
    print(f"Precision: {row['precision']:.4f}")
    print(f"Recall: {row['recall']:.4f}")
    print(f"F1-score: {row['f1']:.4f}")

    print(
        f"Coverage (80/90/95): "
        f"{row['coverage_80']:.4f} / "
        f"{row['coverage_90']:.4f} / "
        f"{row['coverage_95']:.4f}"
    )

    print(f"Operational cost: {row['ua_cost_per_100']:.2f}")
    print(f"Expected cost: {row['expected_cost_per_100']:.2f}")

    print(
        f"Reactive cost reduction (UA): "
        f"{row['reactive_cost_reduction_pct_ua']:.2f}%"
    )

    print(
        f"Reactive cost reduction (EC): "
        f"{row['reactive_cost_reduction_pct_expected']:.2f}%"
    )

    print(f"Best epoch: {int(row['best_epoch'])}")
    print("Artifact validation: PASSED")
    print("Endpoint alignment: PASSED")

    print("-" * 80)
    print(f"Progress: {completed}/{TOTAL_RUNS} ({progress:.2f}%)")
    print(f"Remaining runs: {remaining}")
    print(f"Elapsed: {format_duration(elapsed)}")
    print(f"ETA: {eta}")


def summarize_results(data):
    columns = [
        "max_rul",
        "model_type",
        "loss_type",
        "low_rul_threshold",
        "low_rul_weight",
    ]

    grouped = data.groupby(
        columns,
        dropna=False,
        sort=False,
    )

    summary = grouped[SUMMARY_METRICS].agg(["mean", "std"])

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary["n_seeds"] = grouped.size()

    return summary.reset_index()


def validate_summary(summary, expected_groups, expected_seeds):
    if len(summary) != expected_groups:
        raise ValueError("Invalid summary configuration count")

    if not (summary.n_seeds == expected_seeds).all():
        raise ValueError("Incomplete seed groups")

    numeric = summary.select_dtypes(include=[np.number]).drop(
        columns=["low_rul_threshold", "low_rul_weight"],
        errors="ignore",
    )

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Invalid summary values")


def build_paired_comparison(frame):
    rows = []

    for (cap, model, seed), group in frame.groupby(
        ["max_rul", "model_type", "seed"]
    ):
        indexed = group.set_index("loss_type")

        if len(indexed) != 3 or set(indexed.index) != set(LOSSES):
            raise ValueError("Incomplete paired comparison")

        weighted = indexed.loc["weighted_mse"]

        for baseline in ("mse", "huber"):
            reference = indexed.loc[baseline]

            rows.append(
                dict(
                    max_rul=cap,
                    model_type=model,
                    seed=seed,
                    baseline=baseline,
                    delta_rmse=weighted.rmse - reference.rmse,
                    delta_rmse_pct=(
                        100.0
                        * (weighted.rmse - reference.rmse)
                        / reference.rmse
                    ),
                    delta_mae=weighted.mae - reference.mae,
                    delta_precision=(
                        weighted.precision - reference.precision
                    ),
                    delta_recall=weighted.recall - reference.recall,
                    delta_f1=weighted.f1 - reference.f1,
                    delta_ua_cost=(
                        weighted.ua_cost_per_100
                        - reference.ua_cost_per_100
                    ),
                    delta_expected_cost=(
                        weighted.expected_cost_per_100
                        - reference.expected_cost_per_100
                    ),
                    ua_cost_reduction_pct=(
                        100.0
                        * (
                            reference.ua_cost_per_100
                            - weighted.ua_cost_per_100
                        )
                        / reference.ua_cost_per_100
                    ),
                    expected_cost_reduction_pct=(
                        100.0
                        * (
                            reference.expected_cost_per_100
                            - weighted.expected_cost_per_100
                        )
                        / reference.expected_cost_per_100
                    ),
                )
            )

    return pd.DataFrame(rows)


def get_loss_label(row):
    label = LOSS_LABELS[row.loss_type]

    if row.loss_type == "weighted_mse":
        label += (
            f" ({int(row.low_rul_threshold)},"
            f"{row.low_rul_weight:g})"
        )

    return label


def build_paper_table(summary):
    rows = []

    for _, row in summary.iterrows():
        record = {
            "Model": MODEL_LABELS[row.model_type],
            "Loss": get_loss_label(row),
        }

        for metric, label, decimals in PAPER_COLUMNS:
            mean = row[f"{metric}_mean"]
            std = row[f"{metric}_std"]

            record[label] = (
                f"{mean:.{decimals}f} ± {std:.{decimals}f}"
            )

        rows.append(record)

    return pd.DataFrame(rows)


def write_latex_table(summary):
    lines = [
        r"\begin{table*}[!ht]",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        "Model & Loss & "
        + " & ".join(column[1] for column in PAPER_COLUMNS)
        + r" \\",
        r"\midrule",
    ]

    for _, row in summary.iterrows():
        model = MODEL_LABELS[row.model_type]
        model = model.replace("CNN-LSTM", "CNN--LSTM")
        loss = get_loss_label(row)

        values = [
            (
                f"${row[f'{metric}_mean']:.{decimals}f}"
                f" \\pm "
                f"{row[f'{metric}_std']:.{decimals}f}$"
            )
            for metric, _, decimals in PAPER_COLUMNS
        ]

        lines.append(
            model + " & " + loss + " & "
            + " & ".join(values) + r" \\"
        )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}}",
            (
                r"\caption{Comparison of final model configurations "
                r"on the official FD001 test set over twenty runs "
                r"with distinct random seeds. Results are reported "
                r"as mean and standard deviation. Costs are "
                r"normalized per 100 samples.}"
            ),
            r"\label{tab:final_comparison}",
            r"\end{table*}",
        ]
    )

    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    (TABLE_DIR / "final_table.tex").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def export_results(frame):
    if len(frame) != TOTAL_RUNS or frame.run_id.nunique() != TOTAL_RUNS:
        raise ValueError("Incomplete or duplicate experiments")

    primary = frame[frame.max_rul == PRIMARY_CAP].copy()

    new_seeds = primary[
        primary.seed.isin(NEW_SEEDS)
    ].copy()

    matched = frame[
        frame.seed.isin(ROBUSTNESS_SEEDS)
    ].copy()

    primary_summary = summarize_results(primary)
    new_seed_summary = summarize_results(new_seeds)
    robustness_summary = summarize_results(matched)

    validate_summary(primary_summary, 9, 20)
    validate_summary(new_seed_summary, 9, 10)
    validate_summary(robustness_summary, 27, 10)

    primary_paired = build_paired_comparison(primary)
    robustness_paired = build_paired_comparison(matched)

    if len(primary_paired) != 120:
        raise ValueError("Invalid primary comparison count")

    if len(robustness_paired) != 180:
        raise ValueError("Invalid robustness comparison count")

    comparison_metrics = [
        "delta_rmse_pct",
        "delta_f1",
        "ua_cost_reduction_pct",
        "expected_cost_reduction_pct",
    ]

    robustness_table = robustness_paired.groupby(
        ["max_rul", "model_type", "baseline"],
        as_index=False,
    )[comparison_metrics].mean()

    write_csv(frame, RESULTS_PATH)
    write_csv(primary, RESULTS_DIR / "primary_seed_results.csv")
    write_csv(primary_summary, SUMMARY_PATH)

    write_csv(
        new_seeds,
        RESULTS_DIR / "new_seed_results.csv",
    )

    write_csv(
        new_seed_summary,
        RESULTS_DIR / "new_seed_summary.csv",
    )

    write_csv(
        primary_paired,
        RESULTS_DIR / "primary_paired.csv",
    )

    write_csv(
        robustness_summary,
        RESULTS_DIR / "robustness_summary.csv",
    )

    write_csv(
        robustness_paired,
        RESULTS_DIR / "robustness_paired.csv",
    )

    write_csv(
        robustness_table,
        TABLE_DIR / "robustness_table.csv",
    )

    write_csv(
        build_paper_table(primary_summary),
        TABLE_DIR / "final_table.csv",
    )

    write_latex_table(primary_summary)

    return primary_summary, robustness_summary


def print_final_summary(primary, robustness):
    print("\n" + "=" * 100)
    print("PRIMARY RESULTS")
    print(f"RUL cap: {PRIMARY_CAP} | Seeds: {len(PRIMARY_SEEDS)}")
    print("=" * 100)

    print(build_paper_table(primary).to_string(index=False))

    print("\n" + "=" * 100)
    print("RUL CAP ROBUSTNESS")
    print(f"Matched seeds: {len(ROBUSTNESS_SEEDS)}")
    print("=" * 100)

    columns = [
        "max_rul",
        "model_type",
        "loss_type",
        "rmse_mean",
        "f1_mean",
        "ua_cost_per_100_mean",
        "expected_cost_per_100_mean",
    ]

    print(
        robustness[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )


def main():
    start_time = time.perf_counter()

    configs = load_selection()
    print_experiment_plan(configs)

    original_settings = {
        key: getattr(config, key)
        for key in SETTINGS
    }

    try:
        for key, value in SETTINGS.items():
            setattr(config, key, value)

        runs = expected_runs()
        plan = build_experiment_plan(configs)

        if PLAN_PATH.exists() and read_json(PLAN_PATH) != plan:
            raise ValueError(
                "Existing experiment plan differs. "
                "Preserve previous outputs before changing the protocol."
            )

        write_json(plan, PLAN_PATH)
        COMPLETE_PATH.unlink(missing_ok=True)

        existing = load_existing_results(runs)

        print("\nResume status")
        print("-" * 80)
        print(f"Existing records: {len(existing)}/{TOTAL_RUNS}")
        print("Existing artifacts will be verified before reuse.")

        official_test = load_test_data(DATASET)

        official_rul = np.asarray(
            load_rul_data(DATASET)
        ).reshape(-1)

        official_cycles = (
            official_test.groupby("unit_id")
            .cycle.max()
            .sort_index()
            .to_numpy()
        )

        if len(official_rul) != 100 or len(official_cycles) != 100:
            raise ValueError("Invalid official FD001 test data")

        results = []
        endpoint_reference = None
        split_references = {}
        preprocessing_references = {}

        resumed_runs = 0
        trained_runs = 0
        rejected_runs = 0
        training_seconds = 0.0

        for index, (cap, model, loss, seed) in enumerate(runs, 1):
            config.MAX_RUL = cap

            threshold, weight = get_loss_parameters(
                configs, model, loss
            )

            key = (cap, model, loss, seed)
            row = existing.get(key)
            resumed = False

            print_run_header(
                index, cap, model, loss, seed, threshold, weight
            )

            try:
                if row is not None:
                    try:
                        reference = verify_run(
                            row,
                            cap,
                            model,
                            loss,
                            seed,
                            threshold,
                            weight,
                        )

                        resumed = True
                        resumed_runs += 1

                    except Exception as error:
                        print(f"Rejected resume artifact: {error}")

                        rejected_runs += 1
                        existing.pop(key, None)
                        row = None

                        write_csv(
                            pd.DataFrame(list(existing.values())),
                            RESULTS_PATH,
                        )

                if row is None:
                    run_start = time.perf_counter()

                    row = run_single_experiment(
                        model_type=model,
                        loss_type=loss,
                        seed=seed,
                        low_rul_threshold=threshold,
                        low_rul_weight=weight,
                        stage=STAGE,
                        evaluation_split="test",
                        final_test=True,
                        probability_methods=PROBABILITY_METHODS,
                    )

                    reference = verify_run(
                        row,
                        cap,
                        model,
                        loss,
                        seed,
                        threshold,
                        weight,
                    )

                    training_seconds += (
                        time.perf_counter() - run_start
                    )

                    trained_runs += 1

                endpoint_reference = verify_alignment(
                    reference,
                    official_rul,
                    official_cycles,
                    endpoint_reference,
                    split_references,
                    preprocessing_references,
                    seed,
                )

                row["experiment_group"] = (
                    "primary" if cap == PRIMARY_CAP else "robustness"
                )

                row["seed_group"] = (
                    "selection_seed"
                    if seed in ROBUSTNESS_SEEDS
                    else "new_seed"
                )

                existing[key] = row
                results.append(row)

                write_csv(
                    pd.DataFrame(list(existing.values())),
                    RESULTS_PATH,
                )

                print_run_result(
                    row=row,
                    completed=len(results),
                    elapsed=time.perf_counter() - start_time,
                    trained_runs=trained_runs,
                    training_seconds=training_seconds,
                    resumed=resumed,
                )

            except Exception:
                LOG_DIR.mkdir(parents=True, exist_ok=True)

                error = (
                    f"Run: {index}/{TOTAL_RUNS}\n"
                    f"Model: {model}\n"
                    f"Loss: {loss}\n"
                    f"Cap: {cap}\n"
                    f"Seed: {seed}\n\n"
                    + traceback.format_exc()
                )

                (LOG_DIR / "last_error.txt").write_text(
                    error,
                    encoding="utf-8",
                )

                raise

        frame = pd.DataFrame(results)

        primary_summary, robustness_summary = export_results(frame)

        elapsed = time.perf_counter() - start_time

        completion = dict(
            stage=STAGE,
            status="completed",
            dataset=DATASET,
            evaluation_split="test",
            final_test=True,
            primary_rul_cap=PRIMARY_CAP,
            robustness_rul_caps=ROBUSTNESS_CAPS,
            expected_runs=TOTAL_RUNS,
            completed_runs=len(frame),
            primary_runs=PRIMARY_RUNS,
            robustness_runs=ROBUSTNESS_RUNS,
            primary_seeds=PRIMARY_SEEDS,
            robustness_seeds=ROBUSTNESS_SEEDS,
            additional_seeds=NEW_SEEDS,
            resumed_runs=resumed_runs,
            trained_runs=trained_runs,
            rejected_resume_runs=rejected_runs,
            artifact_validation_passed=True,
            test_endpoint_alignment_passed=True,
            paired_split_validation_passed=True,
            paired_preprocessing_validation_passed=True,
            official_test_used_for_selection=False,
            elapsed_seconds_current_execution=elapsed,
            results_sha256=file_hash(RESULTS_PATH),
            summary_sha256=file_hash(SUMMARY_PATH),
            plan_sha256=file_hash(PLAN_PATH),
            source_selection_sha256=file_hash(
                SOURCE / "final_configurations.json"
            ),
        )

        write_json(completion, COMPLETE_PATH)

        print_final_summary(primary_summary, robustness_summary)

        print("\n" + "=" * 80)
        print("STAGE 04 COMPLETED")
        print("=" * 80)

        print(f"Completed runs: {len(frame)}/{TOTAL_RUNS}")
        print(f"Primary runs: {PRIMARY_RUNS}")
        print(f"Robustness runs: {ROBUSTNESS_RUNS}")
        print(f"Newly trained runs: {trained_runs}")
        print(f"Resumed runs: {resumed_runs}")
        print(f"Rejected resume artifacts: {rejected_runs}")
        print(f"Elapsed: {format_duration(elapsed)}")

        print("Artifact validation: PASSED")
        print("Test endpoint alignment: PASSED")
        print("Paired engine splits: PASSED")
        print("Paired preprocessing: PASSED")

        print(f"\nResults: {RESULTS_DIR}")
        print(f"Tables: {TABLE_DIR}")
        print(f"Logs: {LOG_DIR}")
        print("=" * 80)

    finally:
        for key, value in original_settings.items():
            setattr(config, key, value)


if __name__ == "__main__":
    main()