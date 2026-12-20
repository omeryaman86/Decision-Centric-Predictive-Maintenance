import pandas as pd

import src.config as config


def get_column_names():
    columns = ["unit_id", "cycle"]
    columns += [f"op_setting_{i}" for i in range(1, 4)]
    columns += [f"sensor_{i}" for i in range(1, 22)]
    return columns


def _load_fd_file(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    data = pd.read_csv(file_path, sep=r"\s+", header=None)
    data = data.iloc[:, :26]
    data.columns = get_column_names()

    return data


def load_train_data(dataset=None):
    if dataset is None:
        dataset = config.DATASET

    file_path = config.RAW_DATA_DIR / f"train_{dataset}.txt"
    return _load_fd_file(file_path)


def load_test_data(dataset=None):
    if dataset is None:
        dataset = config.DATASET

    file_path = config.RAW_DATA_DIR / f"test_{dataset}.txt"
    return _load_fd_file(file_path)


def load_rul_data(dataset=None):
    if dataset is None:
        dataset = config.DATASET

    file_path = config.RAW_DATA_DIR / f"RUL_{dataset}.txt"

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    rul = pd.read_csv(file_path, sep=r"\s+", header=None)
    rul.columns = ["true_rul"]

    return rul