import random

import src.config as config


def split_by_engine(df, val_split=None, random_seed=None):
    if val_split is None:
        val_split = config.VALIDATION_SPLIT

    if random_seed is None:
        random_seed = config.RANDOM_SEED

    unit_ids = sorted(df["unit_id"].unique())

    random_generator = random.Random(random_seed)
    random_generator.shuffle(unit_ids)

    print(f"Split seed: {random_seed}")

    num_validation = int(len(unit_ids) * val_split)

    validation_units = unit_ids[:num_validation]
    training_units = unit_ids[num_validation:]

    train_df = df[df["unit_id"].isin(training_units)].copy()
    validation_df = df[df["unit_id"].isin(validation_units)].copy()

    return (
        train_df,
        validation_df,
        training_units,
        validation_units,
    )


def print_split_summary(
    train_df,
    validation_df,
    training_units,
    validation_units,
):
    print("\nSplit summary:")
    print(f"Train units: {len(training_units)}")
    print(f"Validation units: {len(validation_units)}")
    print(f"Train rows: {train_df.shape}")
    print(f"Validation rows: {validation_df.shape}")