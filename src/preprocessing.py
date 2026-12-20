import pandas as pd
from sklearn.preprocessing import StandardScaler

import src.config as config


def add_raw_rul(df):
    data = df.copy()

    max_cycles = (
        data.groupby("unit_id")["cycle"]
        .max()
        .reset_index(name="max_cycle")
    )

    data = data.merge(max_cycles, on="unit_id", how="left")
    data["raw_rul"] = data["max_cycle"] - data["cycle"]

    return data.drop(columns=["max_cycle"])


def add_piecewise_rul(df, max_rul=None):
    data = df.copy()

    if max_rul is None:
        max_rul = config.MAX_RUL

    if max_rul <= 0:
        raise ValueError("max_rul must be positive.")

    if "raw_rul" not in data.columns:
        raise ValueError(
            "raw_rul column not found. Call add_raw_rul(df) before add_piecewise_rul(df)."
        )

    data["piecewise_rul"] = data["raw_rul"].clip(upper=max_rul)
    return data


def filter_selected_sensors(
    df,
    selected_sensors,
    include_op_settings=False,
):
    columns = ["unit_id", "cycle"]

    if include_op_settings:
        columns += [f"op_setting_{i}" for i in range(1, 4)]

    columns += selected_sensors
    columns += [
        column
        for column in ["raw_rul", "piecewise_rul"]
        if column in df.columns
    ]

    return df[columns].copy()


def fit_scaler(train_df, feature_cols):
    missing_columns = [
        column
        for column in feature_cols
        if column not in train_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns in train_df: {missing_columns}"
        )

    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols])

    return scaler


def apply_scaler(df, scaler, feature_cols):
    data = df.copy()

    missing_columns = [
        column
        for column in feature_cols
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns in df: {missing_columns}"
        )

    if list(feature_cols) != list(scaler.feature_names_in_):
        raise ValueError("Feature columns do not match the fitted scaler.")

    data[feature_cols] = scaler.transform(data[feature_cols])

    return data