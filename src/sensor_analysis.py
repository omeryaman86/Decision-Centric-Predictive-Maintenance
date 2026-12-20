from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import src.config as config


def compute_sensor_statistics(df):
    sensor_columns = [
        column
        for column in df.columns
        if column.startswith("sensor_")
    ]

    statistics = []

    for sensor in sensor_columns:
        values = df[sensor].values

        variance = np.var(values)
        correlation, _ = spearmanr(df["cycle"], values)

        if np.isnan(correlation):
            correlation = 0.0

        statistics.append(
            {
                "sensor": sensor,
                "variance": variance,
                "monotonicity": abs(correlation),
            }
        )

    statistics_df = pd.DataFrame(statistics)
    statistics_df = statistics_df.sort_values(
        by=["monotonicity", "variance"],
        ascending=[False, False],
    ).reset_index(drop=True)

    return statistics_df


def add_selection_flag(
    stats_df,
    var_threshold=1e-4,
    mono_threshold=0.2,
):
    result = stats_df.copy()

    result["selected"] = (
        (result["variance"] > var_threshold)
        & (result["monotonicity"] > mono_threshold)
    )

    return result


def select_sensors(
    stats_df,
    var_threshold=1e-4,
    mono_threshold=0.2,
):
    flagged_df = add_selection_flag(
        stats_df,
        var_threshold=var_threshold,
        mono_threshold=mono_threshold,
    )

    return flagged_df.loc[
        flagged_df["selected"],
        "sensor",
    ].tolist()


def export_sensor_statistics(
    stats_df,
    filename="sensor_statistics.csv",
    output_dir=None,
):
    output_dir = config.TABLE_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_path = output_dir / filename
    stats_df.to_csv(save_path, index=False)

    print(f"Sensor statistics saved to: {save_path}")


def get_sensor_ranking_table(stats_df, top_k=None):
    ranking_df = stats_df.copy()

    if top_k is not None:
        ranking_df = ranking_df.head(top_k)

    return ranking_df.reset_index(drop=True)


def plot_sensor_variance(
    stats_df,
    filename="sensor_variance.png",
    output_dir=None,
):
    output_dir = config.FIGURE_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sorted_df = stats_df.sort_values("variance")

    plt.figure(figsize=(10, 5))
    plt.bar(sorted_df["sensor"], sorted_df["variance"])
    plt.xticks(rotation=90)
    plt.title("Sensor Variance")
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=600)
    plt.close()


def plot_monotonicity(
    stats_df,
    filename="sensor_monotonicity.png",
    output_dir=None,
):
    output_dir = config.FIGURE_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sorted_df = stats_df.sort_values("monotonicity")

    plt.figure(figsize=(10, 5))
    plt.bar(sorted_df["sensor"], sorted_df["monotonicity"])
    plt.xticks(rotation=90)
    plt.title("Sensor Monotonicity")
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=600)
    plt.close()