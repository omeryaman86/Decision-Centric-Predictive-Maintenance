import numpy as np
from numbers import Integral

import src.config as config
from src.preprocessing import apply_scaler


def create_windows(
    df,
    feature_cols,
    target_col="piecewise_rul",
    window_size=None,
    stride=None,
):
    if window_size is None:
        window_size = config.WINDOW_SIZE

    if stride is None:
        stride = config.STRIDE

    if (not isinstance(window_size, Integral) or window_size <= 0
            or not isinstance(stride, Integral) or stride <= 0):
        raise ValueError("window_size and stride must be positive.")

    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found in dataframe."
        )

    if not len(feature_cols):
        raise ValueError("feature_cols must not be empty.")

    missing_columns = [
        column
        for column in feature_cols
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns in dataframe: {missing_columns}"
        )

    sequences = []
    targets = []
    skipped_units = 0

    for unit_id in df["unit_id"].unique():
        unit_df = (
            df[df["unit_id"] == unit_id]
            .sort_values("cycle")
        )

        features = unit_df[feature_cols].values
        unit_targets = unit_df[target_col].values
        num_rows = len(unit_df)

        if num_rows < window_size:
            skipped_units += 1
            continue

        for start in range(
            0,
            num_rows - window_size + 1,
            stride,
        ):
            end = start + window_size

            sequences.append(features[start:end])
            targets.append(unit_targets[end - 1])

    sequences = np.array(sequences).reshape(
        -1, window_size, len(feature_cols)
    )
    targets = np.array(targets)

    if skipped_units > 0:
        print(
            f"Skipped {skipped_units} training units shorter than "
            f"window_size={window_size}"
        )

    return sequences, targets


def create_test_windows(
    df,
    rul_df,
    feature_cols,
    scaler=None,
    window_size=None,
    return_metadata=False,
):
    if window_size is None:
        window_size = config.WINDOW_SIZE

    if not isinstance(window_size, Integral) or window_size <= 0:
        raise ValueError("window_size must be positive.")

    if not len(feature_cols):
        raise ValueError("feature_cols must not be empty.")

    missing_columns = [
        column
        for column in feature_cols
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns in dataframe: {missing_columns}"
        )

    if "true_rul" not in rul_df.columns:
        raise ValueError("Column 'true_rul' not found in rul_df.")

    sequences = []
    targets = []
    metadata = []

    unit_ids = sorted(df["unit_id"].unique())

    if len(unit_ids) != len(rul_df):
        raise ValueError(
            f"Mismatch between number of test units ({len(unit_ids)}) "
            f"and number of RUL entries ({len(rul_df)})."
        )

    if unit_ids != list(range(1, len(unit_ids) + 1)):
        raise ValueError(
            "Test unit IDs must match the official RUL file order."
        )

    for index, unit_id in enumerate(unit_ids):
        unit_df = (
            df[df["unit_id"] == unit_id]
            .sort_values("cycle")
            .copy()
        )

        if scaler is not None:
            unit_df = apply_scaler(unit_df, scaler, feature_cols)

        features = unit_df[feature_cols].values
        history_length = len(features)

        if len(features) < window_size:
            padding_length = window_size - len(features)

            padding = np.repeat(
                features[[0]],
                padding_length,
                axis=0,
            )

            features = np.vstack([padding, features])
        else:
            features = features[-window_size:]

        sequences.append(features)
        targets.append(rul_df.iloc[index]["true_rul"])

        metadata.append({
            "unit_id": int(unit_id),
            "cycle": int(unit_df.iloc[-1]["cycle"]),
            "history_length": history_length,
            "padding_length": max(0, window_size - history_length),
        })

    sequences = np.array(sequences).reshape(
        -1, window_size, len(feature_cols)
    )
    targets = np.array(targets)

    if return_metadata:
        return sequences, targets, metadata

    return sequences, targets


def create_validation_windows(
    df,
    feature_cols,
    window_size=None,
    random_seed=None,
    return_metadata=False,
    rul_ranges=None,
):
    if window_size is None:
        window_size = config.WINDOW_SIZE

    if random_seed is None:
        random_seed = config.RANDOM_SEED

    if rul_ranges is None:
        rul_ranges = [
            (1, 15),
            (16, 30),
            (31, 60),
            (61, 100),
            (101, np.inf),
        ]

    if not isinstance(window_size, Integral) or window_size <= 0:
        raise ValueError("window_size must be positive.")

    if not len(feature_cols):
        raise ValueError("feature_cols must not be empty.")

    missing_columns = [
        column
        for column in ["raw_rul", *feature_cols]
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in dataframe: {missing_columns}"
        )

    rng = np.random.default_rng(random_seed)

    sequences = []
    targets = []
    endpoints = []
    metadata = []

    for unit_id in sorted(df["unit_id"].unique()):
        unit_df = (
            df[df["unit_id"] == unit_id]
            .sort_values("cycle")
        )

        features = unit_df[feature_cols].values
        raw_rul = unit_df["raw_rul"].values

        valid_indices = np.arange(
            window_size - 1,
            len(unit_df),
        )

        selected_indices = []

        for lower, upper in rul_ranges:
            candidates = valid_indices[
                (raw_rul[valid_indices] >= lower)
                & (raw_rul[valid_indices] <= upper)
                & (raw_rul[valid_indices] > 0)
            ]

            if len(candidates) == 0:
                continue

            index = int(rng.choice(candidates))

            if index not in selected_indices:
                selected_indices.append(index)

        for index in sorted(selected_indices):
            end = index + 1
            start = end - window_size

            cycle = int(unit_df.iloc[index]["cycle"])

            sequences.append(features[start:end])
            targets.append(raw_rul[index])
            endpoints.append((int(unit_id), cycle))

            metadata.append({
                "unit_id": int(unit_id),
                "cycle": cycle,
                "history_length": end,
                "padding_length": 0,
            })

    if not sequences:
        raise ValueError("No validation windows could be created.")

    sequences = np.array(sequences).reshape(
        -1, window_size, len(feature_cols)
    )
    targets = np.array(targets)

    if return_metadata:
        return sequences, targets, endpoints, metadata

    return sequences, targets, endpoints