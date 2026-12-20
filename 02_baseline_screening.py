import json
import traceback
from itertools import product

import numpy as np
import pandas as pd

import src.config as config
from src.experiment_runner import run_single_experiment, file_hash


STAGE = "02_baseline_screening"

MODELS = ["gru", "lstm", "cnn_lstm"]
LOSSES = ["mse", "huber"]
SEEDS = [1, 7, 13, 21, 42, 55, 67, 77, 88, 99]

MAX_RUL = 150
FORCE_RETRAIN = True

RESULTS_DIR = config.RESULTS_DIR / STAGE
TABLE_DIR = config.TABLE_DIR / STAGE
LOG_DIR = config.LOG_DIR / STAGE

TABLE_METRICS = {
    "RMSE": ("rmse", ".2f"),
    "MAE": ("mae", ".2f"),
    "NASA Score": ("nasa_score", ".2e"),
    "Precision": ("precision", ".3f"),
    "Recall": ("recall", ".3f"),
    "F1-score": ("f1", ".3f"),
    "Op. Cost": ("ua_avg_cost_per_sample", ".2f"),
}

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


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_run(row, model, loss, seed):
    expected = dict(
        dataset="FD001",
        stage=STAGE,
        evaluation_split="validation",
        model_type=model,
        loss_type=loss,
        seed=seed,
        target_col="piecewise_rul",
        max_rul=MAX_RUL,
    )

    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"Invalid {key}: {row[key]}")

    name = row["experiment_name"]

    folder = (
        config.EXPERIMENTS_DIR
        / STAGE
        / model
        / name
    )

    checkpoint = (
        config.MODELS_DIR
        / STAGE
        / model
        / f"{name}.pt"
    )

    manifest = read_json(
        folder / "artifact_manifest.json"
    )

    if manifest["run_id"] != row["run_id"]:
        raise ValueError("Run ID mismatch")

    if file_hash(checkpoint) != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint mismatch")

    for filename, digest in manifest["files"].items():
        if file_hash(folder / filename) != digest:
            raise ValueError(f"Artifact mismatch: {filename}")

    split = read_json(folder / "split_info.json")

    train = set(split["train_units"])
    val = set(split["validation_units"])

    if train & val or len(train) != 80 or len(val) != 20:
        raise ValueError("Invalid engine split")

    p = pd.read_csv(folder / "predictions.csv")
    meta = read_json(folder / "prediction_metadata.json")

    if (
        p.empty
        or p.sample_id.duplicated().any()
        or p.duplicated(["unit_id", "cycle"]).any()
        or not set(p.unit_id).issubset(val)
        or (p.padding_length != 0).any()
    ):
        raise ValueError("Invalid validation samples")

    if (
        meta["run_id"] != row["run_id"]
        or meta["n_samples"] != len(p)
        or meta["evaluation_split"] != "validation"
        or meta["n_iter"] != config.MC_DROPOUT_ITERATIONS
    ):
        raise ValueError("Invalid prediction metadata")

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

    with np.load(folder / "mc_predictions.npz") as data:
        draws = data["all_predictions"]

        if (
            draws.shape != (meta["n_iter"], len(p))
            or not np.isfinite(draws).all()
            or (draws < 0).any()
        ):
            raise ValueError("Invalid MC draws")

        metadata_columns = [
            "sample_id",
            "unit_id",
            "cycle",
            "history_length",
            "padding_length",
        ]

        for col in metadata_columns + columns:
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

    for prefix in ["ua", "expected_cost"]:
        total = (
            "ua_total_cost"
            if prefix == "ua"
            else "expected_cost_total"
        )

        average = f"{prefix}_avg_cost_per_sample"

        if not np.isclose(
            row[total] / len(p),
            row[average],
        ):
            raise ValueError("Cost normalization mismatch")

    row["num_validation_samples"] = len(p)

    endpoints = p[
        [
            "unit_id",
            "cycle",
            "history_length",
            "padding_length",
            "y_true",
        ]
    ]

    endpoints = (
        endpoints
        .sort_values(["unit_id", "cycle"])
        .reset_index(drop=True)
    )

    return endpoints, train, val


def run_screening():
    settings = dict(
        DATASET="FD001",
        TARGET_COL="piecewise_rul",
        MAX_RUL=MAX_RUL,
        FORCE_RETRAIN=FORCE_RETRAIN,
        DETERMINISTIC=True,
        WINDOW_SIZE=30,
        DECISION_THRESHOLD=30,
        DECISION_ALPHA=0.8,
        MC_DROPOUT_ITERATIONS=50,
        PREVENTIVE_COST=25.0,
        FAILURE_COST=100.0,
        INSPECTION_COST=1.0,
        LOST_LIFE_COST=0.5,
    )

    original = {
        key: getattr(config, key)
        for key in settings
    }

    results = []
    errors = []
    references = {}

    runs = list(product(MODELS, LOSSES, SEEDS))

    print("\n=== BASELINE MODEL SCREENING ===")
    print(f"Models: {MODELS}")
    print(f"Losses: {LOSSES}")
    print(f"Seeds: {SEEDS}")
    print(f"RUL cap: {MAX_RUL}")
    print(f"Total runs: {len(runs)}")

    try:
        for key, value in settings.items():
            setattr(config, key, value)

        for i, (model, loss, seed) in enumerate(runs, 1):

            print(
                f"\nRun {i}/{len(runs)}: "
                f"{model}, {loss}, seed={seed}"
            )

            try:
                row = run_single_experiment(
                    model_type=model,
                    loss_type=loss,
                    seed=seed,
                    stage=STAGE,
                    evaluation_split="validation",
                    final_test=False,
                )

                endpoints, train, val = check_run(
                    row,
                    model,
                    loss,
                    seed,
                )

                if seed in references:
                    ref, ref_train, ref_val = references[seed]

                    pd.testing.assert_frame_equal(
                        endpoints,
                        ref,
                    )

                    if train != ref_train or val != ref_val:
                        raise ValueError("Engine split mismatch")

                else:
                    references[seed] = endpoints, train, val

                results.append(row)

            except Exception:
                errors.append(
                    dict(
                        model_type=model,
                        loss_type=loss,
                        seed=seed,
                        error=traceback.format_exc(),
                    )
                )

                print(errors[-1]["error"])

                pd.DataFrame(errors).to_csv(
                    LOG_DIR / "errors.csv",
                    index=False,
                )

                raise

            finally:
                pd.DataFrame(results).to_csv(
                    RESULTS_DIR / "baseline_screening_metrics.csv",
                    index=False,
                )

    finally:
        for key, value in original.items():
            setattr(config, key, value)

    return pd.DataFrame(results)


def summarize(results):
    keys = [
        "model_type",
        "loss_type",
        "seed",
    ]

    expected = set(product(MODELS, LOSSES, SEEDS))

    actual = set(
        results[keys].itertuples(
            index=False,
            name=None,
        )
    )

    if len(results) != len(expected) or actual != expected:
        raise ValueError("Incomplete experiment set")

    if (
        results.run_id.duplicated().any()
        or not np.isfinite(
            results[METRICS].to_numpy(dtype=float)
        ).all()
    ):
        raise ValueError("Invalid results")

    order = pd.MultiIndex.from_product(
        [MODELS, LOSSES],
        names=keys[:2],
    )

    summary = (
        results
        .groupby(keys[:2])[METRICS]
        .agg(["mean", "std", "median", "min", "max"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reindex(order).reset_index()
    summary["n_seeds"] = len(SEEDS)

    summary.to_csv(
        RESULTS_DIR / "baseline_summary.csv",
        index=False,
    )

    model_labels = {
        "gru": "GRU",
        "lstm": "LSTM",
        "cnn_lstm": "CNN-LSTM",
    }

    loss_labels = {
        "mse": "MSE",
        "huber": "Huber",
    }

    table = pd.DataFrame(
        {
            "Model": summary.model_type.map(model_labels),
            "Loss": summary.loss_type.map(loss_labels),
        }
    )

    for label, (metric, fmt) in TABLE_METRICS.items():
        table[label] = [
            f"{a:{fmt}} ± {b:{fmt}}"
            for a, b in zip(
                summary[f"{metric}_mean"],
                summary[f"{metric}_std"],
            )
        ]

    table.to_csv(
        TABLE_DIR / "baseline_table.csv",
        index=False,
        encoding="utf-8-sig",
    )

    latex = table.copy()

    for col in TABLE_METRICS:
        latex[col] = table[col].str.replace(
            " ± ",
            r" $\pm$ ",
            regex=False,
        )

    lines = [
        r"\begin{table*}[!ht]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Comparison of baseline models trained with MSE and Huber losses.}",
        r"\label{tab:baseline_comparison}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        " & ".join(latex.columns) + r" \\",
        r"\midrule",
    ]

    for i, row in enumerate(
        latex.itertuples(index=False, name=None)
    ):
        if i and i % 2 == 0:
            lines.append(r"\midrule")

        lines.append(" & ".join(row) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\par\smallskip",
        r"\footnotesize Mean $\pm$ SD over ten seeds. Op. Cost: realized UA policy cost per validation sample.",
        r"\end{table*}",
    ]

    (TABLE_DIR / "baseline_table.tex").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    for metric in METRICS:
        pivot = results.pivot(
            index=keys[:2],
            columns="seed",
            values=metric,
        )

        pivot = pivot.reindex(
            index=order,
            columns=SEEDS,
        )

        pivot.to_csv(
            TABLE_DIR / f"by_seed_{metric}.csv"
        )

    counts = (
        results[
            ["seed", "num_validation_samples"]
        ]
        .drop_duplicates()
        .sort_values("seed")
    )

    counts.to_csv(
        RESULTS_DIR / "validation_sample_counts.csv",
        index=False,
    )

    figure_data = summary[
        [
            "model_type",
            "loss_type",
            "rmse_mean",
            "rmse_std",
            "f1_mean",
            "f1_std",
        ]
    ]

    figure_data.to_csv(
        TABLE_DIR / "figure_2_data.csv",
        index=False,
    )

    print("\n=== BASELINE TABLE ===")
    print(table.to_string(index=False))


def compare_stage_one(results):
    path = (
        config.RESULTS_DIR
        / "01_target_formulation"
        / "target_formulation_metrics.csv"
    )

    if not path.exists():
        return "reference_not_found"

    old = pd.read_csv(path)

    old = old[
        (old.dataset == "FD001")
        & (old.model_type == "lstm")
        & (old.loss_type == "mse")
        & (old.target_col == "piecewise_rul")
        & (old.max_rul == MAX_RUL)
        & (old.evaluation_split == "validation")
        & old.seed.isin(SEEDS)
    ]

    if (
        len(old) != len(SEEDS)
        or set(old.seed) != set(SEEDS)
    ):
        return "incomplete_reference"

    new = results[
        (results.model_type == "lstm")
        & (results.loss_type == "mse")
    ]

    old = old.set_index("seed")
    new = new.set_index("seed")

    rows = []

    for seed in SEEDS:
        for metric in METRICS + ["num_validation_samples"]:
            a = float(old.loc[seed, metric])
            b = float(new.loc[seed, metric])

            rows.append(
                dict(
                    seed=seed,
                    metric=metric,
                    stage_01=a,
                    stage_02=b,
                    difference=b - a,
                    match=bool(
                        np.isclose(
                            a,
                            b,
                            rtol=1e-6,
                            atol=1e-8,
                        )
                    ),
                )
            )

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        RESULTS_DIR / "stage_01_comparison.csv",
        index=False,
    )

    print("\n=== STAGE 01 COMPARISON ===")

    print(
        f"Matched values: "
        f"{comparison.match.sum()}/{len(comparison)}"
    )

    return (
        "matched"
        if comparison.match.all()
        else "differences_found"
    )


def main():
    for folder in [
        RESULTS_DIR,
        TABLE_DIR,
        LOG_DIR,
    ]:
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    complete = RESULTS_DIR / "stage_complete.json"

    complete.unlink(missing_ok=True)

    (LOG_DIR / "errors.csv").unlink(
        missing_ok=True
    )

    for name in [
        "baseline_summary.csv",
        "stage_01_comparison.csv",
        "validation_sample_counts.csv",
    ]:
        (RESULTS_DIR / name).unlink(
            missing_ok=True
        )

    for path in [
        TABLE_DIR / "baseline_table.csv",
        TABLE_DIR / "baseline_table.tex",
        TABLE_DIR / "figure_2_data.csv",
        *TABLE_DIR.glob("by_seed_*.csv"),
    ]:
        path.unlink(missing_ok=True)

    results = run_screening()

    status = compare_stage_one(results)

    print(f"Stage 01 comparison: {status}")

    if status == "differences_found":
        raise RuntimeError(
            "Check stage_01_comparison.csv before continuing"
        )

    summarize(results)

    completion = dict(
        stage=STAGE,
        dataset="FD001",
        target_col="piecewise_rul",
        max_rul=MAX_RUL,
        evaluation_split="validation",
        seeds=SEEDS,
        models=MODELS,
        losses=LOSSES,
        expected_runs=len(MODELS) * len(LOSSES) * len(SEEDS),
        completed_runs=len(results),
        stage_01_comparison=status,
        status="complete",
    )

    complete.write_text(
        json.dumps(completion, indent=2),
        encoding="utf-8",
    )

    print("\n=== STAGE COMPLETE ===")
    print(f"Completed: {len(results)} runs")
    print(f"Results: {RESULTS_DIR}")
    print(f"Tables: {TABLE_DIR}")
    print(f"Logs: {LOG_DIR}")


if __name__ == "__main__":
    main()