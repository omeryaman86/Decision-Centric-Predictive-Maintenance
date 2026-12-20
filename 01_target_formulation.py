import json

import numpy as np
import pandas as pd

import src.config as config
from src.experiment_runner import (
    run_single_experiment,
    save_csv,
    save_json,
    file_hash,
)

STAGE = "01_target_formulation"

RESULTS_DIR = config.RESULTS_DIR / STAGE
TABLE_DIR = config.TABLE_DIR / STAGE

DATASET = "FD001"
MODEL_TYPE = "lstm"
LOSS_TYPE = "mse"

SEEDS = [1, 7, 13, 21, 42, 55, 67, 77, 88, 99]

RUL_CAPS = [60, 80, 100, 125, 150, 160, 180]

TARGET_CONFIGS = [
    ("raw_rul", None, "Raw RUL"),
] + [
    ("piecewise_rul", cap, f"Piecewise RUL ({cap})")
    for cap in RUL_CAPS
]

TARGET_NAMES = [
    target_name
    for _, _, target_name in TARGET_CONFIGS
]

METRICS = {
    "rmse": "RMSE",
    "mae": "MAE",
    "nasa_score": "NASA Score",
    "f1": "F1",
    "ua_total_cost": "Op. Cost",
    "expected_cost_total": "Exp. Cost",
}

ADDITIONAL_METRICS = {
    "precision": "Precision",
    "recall": "Recall",
    "coverage_80": "PICP 80",
    "coverage_90": "PICP 90",
    "coverage_95": "PICP 95",
    "avg_interval_width": "Interval Width",
    "corr_error_uncertainty": "Error-Uncertainty Correlation",
    "ua_avg_cost_per_sample": "UA Cost per Sample",
    "expected_cost_avg_cost_per_sample": "EC Cost per Sample",
    "reactive_cost_reduction_pct_ua": "UA Cost Reduction",
    "reactive_cost_reduction_pct_expected": "EC Cost Reduction",
}


def patch_config(seed, target_col, max_rul):

    settings = {
        "DATASET": DATASET,
        "MODEL_TYPE": MODEL_TYPE,
        "LOSS_TYPE": LOSS_TYPE,
        "RANDOM_SEED": seed,
        "TARGET_COL": target_col,
        "MAX_RUL": max_rul,
        "SAVE_METRICS": True,
        "SAVE_SENSOR_STATS": False,
        "SAVE_SENSITIVITY_RESULTS": False,
        "FORCE_RETRAIN": True,
    }

    original = {
        key: getattr(config, key)
        for key in settings
    }

    for key, value in settings.items():
        setattr(config, key, value)

    return original


def restore_config(original):

    for key, value in original.items():
        setattr(config, key, value)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def check_experiment(result, seed, stage):

    name = result["experiment_name"]

    experiment_dir = (
        config.EXPERIMENTS_DIR
        / stage
        / MODEL_TYPE
        / name
    )

    model_path = (
        config.MODELS_DIR
        / stage
        / MODEL_TYPE
        / f"{name}.pt"
    )

    manifest = read_json(
        experiment_dir / "artifact_manifest.json"
    )

    if manifest["run_id"] != result["run_id"]:
        raise ValueError("Run ID mismatch.")

    if file_hash(model_path) != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch.")

    for filename, digest in manifest["files"].items():

        if file_hash(experiment_dir / filename) != digest:
            raise ValueError(
                f"Invalid artifact: {filename}"
            )

    snapshot = read_json(
        experiment_dir / "config_snapshot.json"
    )

    if snapshot["evaluation_split"] != "validation":
        raise ValueError("Expected validation results.")

    if snapshot["random_seed"] != seed:
        raise ValueError("Seed mismatch.")

    if snapshot["stage"] != stage:
        raise ValueError("Stage mismatch.")

    snapshot.pop("target_col")
    snapshot.pop("max_rul")

    split = read_json(
        experiment_dir / "split_info.json"
    )

    train_units = set(split["train_units"])
    val_units = set(split["validation_units"])

    if train_units & val_units:
        raise ValueError("Engine overlap.")

    predictions = pd.read_csv(
        experiment_dir / "predictions.csv"
    )

    endpoints = predictions[
        [
            "unit_id",
            "cycle",
            "y_true",
            "padding_length",
        ]
    ].copy()

    if endpoints.empty:
        raise ValueError("No validation samples.")

    if endpoints.duplicated(
        ["unit_id", "cycle"]
    ).any():
        raise ValueError("Duplicate validation samples.")

    if not set(endpoints["unit_id"]).issubset(val_units):
        raise ValueError("Invalid validation engines.")

    if (endpoints["padding_length"] != 0).any():
        raise ValueError("Unexpected validation padding.")

    if not np.isfinite(endpoints["y_true"]).all():
        raise ValueError("Non-finite validation RUL.")

    if (endpoints["y_true"] <= 0).any():
        raise ValueError("Invalid validation RUL.")

    values = predictions[
        [
            "y_pred_det",
            "y_pred_mean",
            "y_pred_std",
        ]
    ].to_numpy()

    if not np.isfinite(values).all():
        raise ValueError("Non-finite predictions.")

    if (values < 0).any():
        raise ValueError("Negative predictions.")

    return snapshot, endpoints


def run_target_comparison():

    results = []
    seed_completion = []

    seed_completion_path = RESULTS_DIR / "seed_completion.json"
    seed_completion_path.unlink(missing_ok=True)

    total_runs = len(SEEDS) * len(TARGET_CONFIGS)
    run_number = 0

    print("\n=== TARGET FORMULATION COMPARISON ===")
    print("Dataset:", DATASET)
    print("Model:", MODEL_TYPE)
    print("Loss:", LOSS_TYPE)
    print("Seeds:", SEEDS)
    print("RUL caps:", RUL_CAPS)
    print("Total experiments:", total_runs)

    for seed in SEEDS:

        seed_results = []
        reference = None

        print("\n" + "=" * 70)
        print("Seed:", seed)
        print("=" * 70)

        for target_col, max_rul, target_name in TARGET_CONFIGS:

            run_number += 1

            print("\n" + "-" * 70)
            print(f"Experiment: {run_number}/{total_runs}")
            print("Seed:", seed)
            print("Target:", target_name)
            print("-" * 70)

            original = patch_config(
                seed,
                target_col,
                max_rul,
            )

            try:

                result = run_single_experiment(
                    model_type=MODEL_TYPE,
                    loss_type=LOSS_TYPE,
                    seed=seed,
                    stage=STAGE,
                    evaluation_split="validation",
                    final_test=False,
                )

            finally:

                restore_config(original)

            if result["seed"] != seed:
                raise ValueError("Result seed mismatch.")

            if (
                result["target_col"] != target_col
                or result["max_rul"] != max_rul
            ):
                raise ValueError(
                    "Target configuration mismatch."
                )

            if result["evaluation_split"] != "validation":
                raise ValueError(
                    "Invalid evaluation split."
                )

            for metric in METRICS:

                if (
                    not np.isfinite(result[metric])
                    or result[metric] < 0
                ):
                    raise ValueError(
                        f"Invalid metric: {metric}"
                    )

            if result["f1"] > 1:
                raise ValueError("Invalid F1-score.")

            snapshot, endpoints = check_experiment(
                result,
                seed,
                STAGE,
            )

            if reference is None:

                reference = snapshot, endpoints

            else:

                if snapshot != reference[0]:
                    raise ValueError(
                        f"Configuration mismatch for seed {seed}."
                    )

                pd.testing.assert_frame_equal(
                    endpoints,
                    reference[1],
                    check_exact=True,
                )

            result["target_name"] = target_name
            result["num_validation_samples"] = len(endpoints)

            seed_results.append(result)
            results.append(result)

            save_csv(
                pd.DataFrame(results),
                RESULTS_DIR
                / "target_formulation_metrics.csv",
            )

            print(f"RMSE: {result['rmse']:.4f}")
            print(f"MAE: {result['mae']:.4f}")
            print(f"NASA Score: {result['nasa_score']:.4f}")
            print(f"F1: {result['f1']:.4f}")
            print(f"UA Cost: {result['ua_total_cost']:.4f}")
            print(f"EC Cost: {result['expected_cost_total']:.4f}")

        seed_results = pd.DataFrame(seed_results)

        validate_results(
            seed_results,
            [seed],
        )

        seed_table = build_result_table(seed_results)

        seed_completion.append({
            "stage": STAGE,
            "seed": seed,
            "status": "completed",
            "evaluation_split": "validation",
            "num_configurations": len(seed_results),
            "run_ids": seed_results["run_id"].tolist(),
        })

        save_json(seed_completion, seed_completion_path)

        print(f"\nSeed {seed} completed.")
        print(seed_table.to_string(index=False))

    results = pd.DataFrame(results)

    validate_results(
        results,
        SEEDS,
    )

    return results


def validate_results(results, seeds):

    expected_runs = len(seeds) * len(TARGET_CONFIGS)

    if len(results) != expected_runs:
        raise ValueError(
            f"Expected {expected_runs} experiments, "
            f"found {len(results)}."
        )

    if results["run_id"].duplicated().any():
        raise ValueError("Duplicate experiments.")

    if results.duplicated(
        ["seed", "target_name"]
    ).any():
        raise ValueError("Duplicate seed-target pairs.")

    if set(results["seed"]) != set(seeds):
        raise ValueError("Missing or unexpected seeds.")

    for seed in seeds:

        subset = results.loc[
            results["seed"] == seed
        ]

        if set(subset["target_name"]) != set(TARGET_NAMES):
            raise ValueError(
                f"Missing target formulations for seed {seed}."
            )

        if subset["num_validation_samples"].nunique() != 1:
            raise ValueError(
                f"Inconsistent sample counts for seed {seed}."
            )

        if (subset["target_col"] == "raw_rul").sum() != 1:
            raise ValueError(
                f"Invalid Raw RUL baseline for seed {seed}."
            )

    if not results["evaluation_split"].eq("validation").all():
        raise ValueError("Invalid evaluation split.")

    if not results["dataset"].eq(DATASET).all():
        raise ValueError("Dataset mismatch.")

    if not results["model_type"].eq(MODEL_TYPE).all():
        raise ValueError("Model mismatch.")

    if not results["loss_type"].eq(LOSS_TYPE).all():
        raise ValueError("Loss mismatch.")


def build_result_table(results):

    columns = {
        "target_name": "Target Formulation",
        **METRICS,
    }

    return results[list(columns)].rename(
        columns=columns
    )


def build_relative_comparison(results):

    comparisons = []

    for seed, subset in results.groupby(
        "seed",
        sort=False,
    ):

        subset = subset.reset_index(drop=True)

        raw = subset.loc[
            subset["target_col"] == "raw_rul"
        ]

        if len(raw) != 1:
            raise ValueError(
                f"Invalid Raw RUL baseline for seed {seed}."
            )

        raw = raw.iloc[0]

        comparison = subset[
            [
                "seed",
                "target_name",
                "num_validation_samples",
            ]
        ].copy()

        for metric in METRICS:

            if metric == "f1":

                comparison["f1_change"] = (
                    subset["f1"] - raw["f1"]
                )

            elif raw[metric] > 0:

                comparison[f"{metric}_reduction_pct"] = (
                    (raw[metric] - subset[metric])
                    / raw[metric]
                    * 100
                )

            else:

                comparison[f"{metric}_reduction_pct"] = np.nan

        comparisons.append(comparison)

    return pd.concat(
        comparisons,
        ignore_index=True,
    )


def build_mean_std(results):

    metrics = [
        *METRICS,
        *ADDITIONAL_METRICS,
    ]

    metrics = [
        metric
        for metric in metrics
        if metric in results.columns
    ]

    summary = (
        results.groupby(
            "target_name",
            sort=False,
        )[metrics]
        .agg(["mean", "std", "min", "max"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reindex(TARGET_NAMES)

    summary.insert(
        0,
        "num_seeds",
        results.groupby("target_name")["seed"]
        .nunique()
        .reindex(TARGET_NAMES),
    )

    summary = summary.reset_index()

    return summary


def build_mean_std_table(summary):

    table = pd.DataFrame({
        "Target Formulation": summary["target_name"]
    })

    for metric, label in METRICS.items():

        decimals = 4 if metric == "f1" else 2

        table[label] = [
            f"{mean:.{decimals}f} ± {std:.{decimals}f}"
            for mean, std in zip(
                summary[f"{metric}_mean"],
                summary[f"{metric}_std"],
            )
        ]

    return table


def build_normalized_cost_table(summary):

    table = pd.DataFrame({
        "Target Formulation": summary["target_name"]
    })

    cost_metrics = {
        "ua_avg_cost_per_sample": "UA Cost per Sample",
        "expected_cost_avg_cost_per_sample": "EC Cost per Sample",
    }

    for metric, label in cost_metrics.items():

        table[label] = [
            f"{mean:.4f} ± {std:.4f}"
            for mean, std in zip(
                summary[f"{metric}_mean"],
                summary[f"{metric}_std"],
            )
        ]

    return table


def build_seed_tables(results):

    metrics = {
        **METRICS,
        **ADDITIONAL_METRICS,
    }

    for metric in metrics:

        if metric not in results.columns:
            continue

        table = results.pivot(
            index="target_name",
            columns="seed",
            values=metric,
        )

        table = table.reindex(
            index=TARGET_NAMES,
            columns=SEEDS,
        )

        seed_values = table[SEEDS]

        table["Mean"] = seed_values.mean(axis=1)

        table["Std"] = seed_values.std(
            axis=1,
            ddof=1,
        )

        table["Min"] = seed_values.min(axis=1)
        table["Max"] = seed_values.max(axis=1)

        table = table.reset_index()

        table = table.rename(
            columns={
                "target_name": "Target Formulation",
                **{
                    seed: f"Seed {seed}"
                    for seed in SEEDS
                },
            }
        )

        save_csv(
            table,
            TABLE_DIR / f"by_seed_{metric}.csv",
        )


def build_seed_rankings(results):

    rankings = []

    for seed, subset in results.groupby(
        "seed",
        sort=False,
    ):

        ranking = subset[
            [
                "seed",
                "target_name",
                "max_rul",
                "num_validation_samples",
                *METRICS,
                "ua_avg_cost_per_sample",
                "expected_cost_avg_cost_per_sample",
            ]
        ].copy()

        for metric in METRICS:

            ranking[f"{metric}_rank"] = (
                ranking[metric].rank(
                    ascending=(metric != "f1"),
                    method="min",
                )
            )

        ranking["ec_cost_per_sample_rank"] = (
            ranking["expected_cost_avg_cost_per_sample"]
            .rank(method="min")
        )

        rankings.append(ranking)

    return pd.concat(
        rankings,
        ignore_index=True,
    )


def build_target_rankings(summary):

    rankings = summary[
        [
            "target_name",
            "num_seeds",
        ]
    ].copy()

    for metric in METRICS:

        rankings[f"{metric}_mean"] = (
            summary[f"{metric}_mean"]
        )

        rankings[f"{metric}_std"] = (
            summary[f"{metric}_std"]
        )

        rankings[f"{metric}_rank"] = (
            summary[f"{metric}_mean"].rank(
                ascending=(metric != "f1"),
                method="min",
            )
        )

    metric = "expected_cost_avg_cost_per_sample"

    rankings[f"{metric}_mean"] = (
        summary[f"{metric}_mean"]
    )

    rankings[f"{metric}_std"] = (
        summary[f"{metric}_std"]
    )

    rankings["ec_cost_per_sample_rank"] = (
        summary[f"{metric}_mean"]
        .rank(method="min")
    )

    return rankings


def build_best_targets_by_seed(results):

    rows = []

    for seed, subset in results.groupby(
        "seed",
        sort=False,
    ):

        row = {
            "seed": seed,
            "num_validation_samples": int(
                subset["num_validation_samples"].iloc[0]
            ),
        }

        for metric in METRICS:

            best_value = (
                subset[metric].max()
                if metric == "f1"
                else subset[metric].min()
            )

            best = subset.loc[
                np.isclose(
                    subset[metric],
                    best_value,
                    rtol=0,
                    atol=1e-10,
                )
            ]

            row[f"best_{metric}_target"] = " | ".join(
                best["target_name"].tolist()
            )

            row[f"best_{metric}_value"] = best_value

        rows.append(row)

    return pd.DataFrame(rows)


def build_pareto_table(summary):

    table = summary[
        [
            "target_name",
            "rmse_mean",
            "rmse_std",
            "expected_cost_total_mean",
            "expected_cost_total_std",
            "expected_cost_avg_cost_per_sample_mean",
            "expected_cost_avg_cost_per_sample_std",
            "f1_mean",
            "coverage_95_mean",
        ]
    ].copy()

    values = table[
        [
            "rmse_mean",
            "expected_cost_avg_cost_per_sample_mean",
        ]
    ].to_numpy()

    pareto = []

    for i, current in enumerate(values):

        dominated = False

        for j, other in enumerate(values):

            if i == j:
                continue

            if (
                np.all(other <= current)
                and np.any(other < current)
            ):
                dominated = True
                break

        pareto.append(not dominated)

    table["pareto_optimal"] = pareto

    return table.sort_values(
        [
            "pareto_optimal",
            "rmse_mean",
        ],
        ascending=[False, True],
    ).reset_index(drop=True)


def write_latex_table(
    table,
    output_path,
    seed=None,
    aggregated=False,
):

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write("\\begin{table}[!ht]\n")
        file.write("\\centering\n")
        file.write("\\scriptsize\n")
        file.write("\\resizebox{\\columnwidth}{!}{%\n")
        file.write("\\begin{tabular}{lcccccc}\n")
        file.write("\\toprule\n")

        header = " & ".join(
            f"\\textbf{{{column}}}"
            for column in table.columns
        )

        file.write(header + " \\\\\n")
        file.write("\\midrule\n")

        for _, row in table.iterrows():

            if aggregated:

                values = [
                    str(row["Target Formulation"])
                ]

                for column in table.columns[1:]:

                    value = str(row[column]).replace(
                        "±",
                        "$\\pm$",
                    )

                    values.append(value)

                file.write(
                    " & ".join(values) + " \\\\\n"
                )

            else:

                file.write(
                    "{} & {:.2f} & {:.2f} & {:.2f} & "
                    "{:.4f} & {:.2f} & {:.2f} \\\\\n".format(
                        row["Target Formulation"],
                        row["RMSE"],
                        row["MAE"],
                        row["NASA Score"],
                        row["F1"],
                        row["Op. Cost"],
                        row["Exp. Cost"],
                    )
                )

        file.write("\\bottomrule\n")
        file.write("\\end{tabular}%\n")
        file.write("}\n")

        if aggregated:

            file.write(
                "\\caption{Effect of RUL target formulation "
                "on prediction and maintenance performance "
                "on the FD001 validation set. Results are "
                "reported as mean $\\pm$ standard deviation "
                f"across {len(SEEDS)} random seeds."
                "}\n"
            )

            file.write(
                "\\label{tab:rul_target_formulation_multiseed}\n"
            )

        else:

            file.write(
                "\\caption{Effect of RUL target formulation "
                "on prediction and maintenance performance "
                f"on the FD001 validation set for seed {seed}."
                "}\n"
            )

            file.write(
                f"\\label{{tab:rul_target_formulation_seed{seed}}}\n"
            )

        file.write("\\end{table}\n")


def save_results(results, summary, table):

    save_csv(
        results,
        RESULTS_DIR / "target_formulation_metrics.csv",
    )

    seed_table = build_result_table(results)
    seed_table.insert(0, "Seed", results["seed"].to_numpy())

    save_csv(
        seed_table,
        TABLE_DIR / "target_formulation_by_seed.csv",
    )

    save_csv(
        build_relative_comparison(results),
        RESULTS_DIR / "relative_comparison.csv",
    )

    save_csv(
        summary,
        RESULTS_DIR / "mean_std_numeric.csv",
    )

    save_csv(
        table,
        TABLE_DIR / "target_formulation_mean_std.csv",
    )

    save_csv(
        build_normalized_cost_table(summary),
        TABLE_DIR / "normalized_cost_mean_std.csv",
    )

    save_csv(
        build_seed_rankings(results),
        RESULTS_DIR / "seed_rankings.csv",
    )

    save_csv(
        build_target_rankings(summary),
        RESULTS_DIR / "target_rankings.csv",
    )

    save_csv(
        build_best_targets_by_seed(results),
        TABLE_DIR / "best_targets_by_seed.csv",
    )

    save_csv(
        build_pareto_table(summary),
        TABLE_DIR / "pareto_frontier.csv",
    )

    sample_counts = (
        results[
            [
                "seed",
                "num_validation_samples",
            ]
        ]
        .drop_duplicates()
        .sort_values("seed")
        .reset_index(drop=True)
    )

    save_csv(
        sample_counts,
        RESULTS_DIR / "validation_sample_counts.csv",
    )

    build_seed_tables(results)

    write_latex_table(
        table,
        TABLE_DIR / "target_formulation_mean_std.tex",
        aggregated=True,
    )


def print_best_targets(summary):

    print("\n=== BEST TARGET BY MEAN METRIC ===")

    for metric, label in METRICS.items():

        mean_col = f"{metric}_mean"
        std_col = f"{metric}_std"

        best_value = (
            summary[mean_col].max()
            if metric == "f1"
            else summary[mean_col].min()
        )

        best = summary.loc[
            np.isclose(
                summary[mean_col],
                best_value,
                rtol=0,
                atol=1e-10,
            )
        ]

        for _, row in best.iterrows():

            print(
                f"{label}: "
                f"{row['target_name']} "
                f"({row[mean_col]:.4f} "
                f"+/- {row[std_col]:.4f})"
            )

    print("\n=== TARGET SELECTION ===")

    accuracy = summary.loc[
        np.isclose(
            summary["rmse_mean"],
            summary["rmse_mean"].min(),
            rtol=0,
            atol=1e-10,
        )
    ]

    decision_metric = (
        "expected_cost_avg_cost_per_sample_mean"
    )

    decision = summary.loc[
        np.isclose(
            summary[decision_metric],
            summary[decision_metric].min(),
            rtol=0,
            atol=1e-10,
        )
    ]

    for _, row in accuracy.iterrows():

        print(
            "Accuracy-oriented:",
            row["target_name"],
        )

        print(
            f"Mean RMSE: {row['rmse_mean']:.4f}"
        )

        print(
            f"Mean EC Cost: "
            f"{row['expected_cost_total_mean']:.4f}"
        )

    for _, row in decision.iterrows():

        print(
            "Decision-oriented:",
            row["target_name"],
        )

        print(
            f"Mean RMSE: {row['rmse_mean']:.4f}"
        )

        print(
            f"Mean EC Cost: "
            f"{row['expected_cost_total_mean']:.4f}"
        )

        print(
            f"Mean EC Cost per Sample: "
            f"{row[decision_metric]:.4f}"
        )

    print("\n=== PARETO-OPTIMAL TARGETS ===")

    pareto = build_pareto_table(summary)

    pareto = pareto.loc[
        pareto["pareto_optimal"]
    ]

    print(
        pareto[
            [
                "target_name",
                "rmse_mean",
                "expected_cost_avg_cost_per_sample_mean",
            ]
        ].to_string(index=False)
    )


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    completion_path = (
        RESULTS_DIR / "stage_complete.json"
    )

    completion_path.unlink(missing_ok=True)

    results = run_target_comparison()

    summary = build_mean_std(results)

    table = build_mean_std_table(summary)

    save_results(
        results,
        summary,
        table,
    )

    print("\n=== TARGET FORMULATION RESULTS ===")
    print(table.to_string(index=False))

    print("\n=== VALIDATION SAMPLE COUNTS ===")

    print(
        results[
            [
                "seed",
                "num_validation_samples",
            ]
        ]
        .drop_duplicates()
        .sort_values("seed")
        .to_string(index=False)
    )

    print("\n=== BEST TARGETS BY SEED ===")

    print(
        build_best_targets_by_seed(results)
        .to_string(index=False)
    )

    print_best_targets(summary)

    save_json(
        {
            "stage": STAGE,
            "status": "completed",
            "dataset": DATASET,
            "model_type": MODEL_TYPE,
            "loss_type": LOSS_TYPE,
            "evaluation_split": "validation",
            "force_retrain": True,
            "seeds": SEEDS,
            "rul_caps": RUL_CAPS,
            "num_seeds": len(SEEDS),
            "num_target_formulations": len(TARGET_CONFIGS),
            "num_configurations": len(results),
            "run_ids": results["run_id"].tolist(),
        },
        completion_path,
    )

    print("\nCompleted.")
    print("Total experiments:", len(results))
    print("Results:", RESULTS_DIR)
    print("Tables:", TABLE_DIR)


if __name__ == "__main__":
    main()