import json
import hashlib
import pickle
import os
import tempfile
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import src.config as config

from src.data_loader import (
    load_rul_data,
    load_test_data,
    load_train_data,
)
from src.sensor_analysis import (
    add_selection_flag,
    compute_sensor_statistics,
    plot_monotonicity,
    plot_sensor_variance,
    select_sensors,
)
from src.preprocessing import (
    add_piecewise_rul,
    add_raw_rul,
    apply_scaler,
    filter_selected_sensors,
    fit_scaler,
)
from src.split import print_split_summary, split_by_engine
from src.windowing import create_test_windows, create_windows, create_validation_windows
from src.dataset import SequenceDataset
from src.model import get_model
from src.train import get_device, train_model
from src.utils import EarlyStopping
from src.evaluate import (
    analyze_uncertainty,
    evaluate_regression,
    predict,
    predict_with_uncertainty,
)
from src.decision import (
    decision_summary,
    sensitivity_analysis,
)
from src.cost_simulation import (
    compare_maintenance_policies,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = bool(config.DETERMINISTIC)
    torch.backends.cudnn.benchmark = False


def ensure_output_dirs():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)


def build_experiment_name(
    dataset,
    model_type,
    window_size,
    target_col,
    max_rul,
    loss_type,
    seed,
    low_rul_threshold=None,
    low_rul_weight=None,
):
    if loss_type == "weighted_mse":
        return (
            "{}_{}_ws{}_{}_maxrul{}_{}_thr{}_w{}_seed{}"
            .format(
                dataset,
                model_type,
                window_size,
                target_col,
                max_rul,
                loss_type,
                low_rul_threshold,
                low_rul_weight,
                seed,
            )
        )

    return "{}_{}_ws{}_{}_maxrul{}_{}_seed{}".format(
        dataset,
        model_type,
        window_size,
        target_col,
        max_rul,
        loss_type,
        seed,
    )


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    try:
        writer(Path(name))
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_csv(frame, path):
    atomic_write(path, lambda p: frame.to_csv(p, index=False))


def append_row_to_csv(row, csv_path):
    csv_path = Path(csv_path)
    frame = pd.DataFrame([row])
    if csv_path.exists():
        previous = pd.read_csv(csv_path)
        if set(previous.columns) != set(frame.columns):
            raise ValueError("Results schema mismatch.")
        if "run_id" in row:
            previous = previous.loc[previous["run_id"] != row["run_id"]]
        frame = pd.concat([previous, frame[previous.columns]], ignore_index=True)
    save_csv(frame, csv_path)


def save_json(data, path):
    atomic_write(path, lambda p: p.write_text(
        json.dumps(data, indent=2, allow_nan=False), encoding="utf-8"))


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True,
        allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frame_hash(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(
        frame, index=True).values.tobytes()).hexdigest()


def build_config_snapshot(
    model_type,
    loss_type,
    seed,
    low_rul_threshold,
    low_rul_weight,
):
    return {
        "dataset": config.DATASET,
        "window_size": config.WINDOW_SIZE,
        "stride": config.STRIDE,
        "validation_split": config.VALIDATION_SPLIT,
        "random_seed": seed,
        "target_col": config.TARGET_COL,
        "max_rul": config.MAX_RUL,
        "var_threshold": config.VAR_THRESHOLD,
        "mono_threshold": config.MONO_THRESHOLD,
        "batch_size": config.BATCH_SIZE,
        "learning_rate": config.LEARNING_RATE,
        "num_epochs": config.NUM_EPOCHS,
        "model_type": model_type,
        "hidden_size": config.HIDDEN_SIZE,
        "num_layers": config.NUM_LAYERS,
        "dropout": config.DROPOUT,
        "conv_channels": config.CONV_CHANNELS,
        "kernel_size": config.KERNEL_SIZE,
        "loss_type": loss_type,
        "huber_delta": config.HUBER_DELTA,
        "low_rul_threshold": low_rul_threshold,
        "low_rul_weight": low_rul_weight,
        "decision_threshold": config.DECISION_THRESHOLD,
        "decision_alpha": config.DECISION_ALPHA,
        "preventive_cost": config.PREVENTIVE_COST,
        "failure_cost": config.FAILURE_COST,
        "inspection_cost": config.INSPECTION_COST,
        "lost_life_cost": config.LOST_LIFE_COST,
        "mc_dropout_iterations": (
            config.MC_DROPOUT_ITERATIONS
        ),
    }


def run_single_experiment(
    model_type=None, loss_type=None, seed=None,
    low_rul_threshold=None, low_rul_weight=None, *,
    stage="development", evaluation_split="validation",
    final_test=False, probability_methods=("gaussian", "empirical"),
    fd004_top_k=14, include_op_settings=None,
):
    if evaluation_split not in ("validation", "test"):
        raise ValueError("Invalid evaluation split.")
    if evaluation_split == "test" and final_test is not True:
        raise ValueError("Official test requires explicit final_test=True.")
    if not stage or Path(stage).name != stage or stage in (".", ".."):
        raise ValueError("Invalid stage name.")
    if tuple(probability_methods) != ("gaussian", "empirical"):
        raise ValueError("Both probability methods are required in this revision.")
    model_type = config.MODEL_TYPE if model_type is None else model_type
    loss_type = config.LOSS_TYPE if loss_type is None else loss_type
    seed = int(config.RANDOM_SEED if seed is None else seed)
    low_rul_threshold = config.LOW_RUL_THRESHOLD if low_rul_threshold is None else low_rul_threshold
    low_rul_weight = config.LOW_RUL_WEIGHT if low_rul_weight is None else low_rul_weight
    dataset = config.DATASET
    include_ops = dataset == "FD004" if include_op_settings is None else bool(include_op_settings)
    set_seed(seed)
    snapshot = build_config_snapshot(model_type, loss_type, seed,
                                     low_rul_threshold, low_rul_weight)
    snapshot.update(stage=stage, evaluation_split=evaluation_split,
        patience=config.PATIENCE, min_delta=config.MIN_DELTA,
        deterministic=bool(config.DETERMINISTIC), mc_seed=seed+1000,
        include_op_settings=include_ops, fd004_top_k=fd004_top_k,
        probability_methods=list(probability_methods),
        decision_thresholds=list(config.DECISION_THRESHOLDS),
        decision_alphas=list(config.DECISION_ALPHAS),
        torch_version=str(torch.__version__), numpy_version=np.__version__,
        pandas_version=pd.__version__, device=str(get_device()))

    raw = load_train_data(dataset)
    train, val, train_units, val_units = split_by_engine(
        raw, val_split=config.VALIDATION_SPLIT, random_seed=seed)
    if set(train_units) & set(val_units):
        raise RuntimeError("Engine overlap.")
    stats = add_selection_flag(compute_sensor_statistics(train),
        var_threshold=config.VAR_THRESHOLD, mono_threshold=config.MONO_THRESHOLD)
    if dataset == "FD004":
        if not 1 <= fd004_top_k <= len(stats):
            raise ValueError("Invalid FD004 sensor count.")
        selected = stats["sensor"].head(fd004_top_k).tolist()
    else:
        selected = select_sensors(stats, var_threshold=config.VAR_THRESHOLD,
                                  mono_threshold=config.MONO_THRESHOLD)
    if not selected:
        raise RuntimeError("No sensors selected.")
    stats["selected"] = stats["sensor"].isin(selected)

    def prepare(frame):
        frame = add_raw_rul(frame)
        if config.TARGET_COL == "piecewise_rul":
            frame = add_piecewise_rul(frame, max_rul=config.MAX_RUL)
        return filter_selected_sensors(frame, selected, include_op_settings=include_ops)

    train, val = prepare(train), prepare(val)
    features = [c for c in train.columns if c.startswith("op_setting_")] + selected if include_ops else selected
    scaler = fit_scaler(train, features)
    split_info = {"train_units": list(map(int, train_units)),
                  "validation_units": list(map(int, val_units))}
    snapshot.update(feature_columns=features, split_info=split_info,
        train_data_hash=frame_hash(raw), scaler_mean=scaler.mean_.tolist(),
        scaler_scale=scaler.scale_.tolist())

    # Track source changes.
    snapshot["source_hashes"] = {p.name: file_hash(p) for p in
        sorted(Path(__file__).parent.glob("*.py")) if p.name != "config.py"}
    run_id = fingerprint(snapshot)
    name = build_experiment_name(dataset, model_type, config.WINDOW_SIZE,
        config.TARGET_COL, config.MAX_RUL, loss_type, seed,
        low_rul_threshold, low_rul_weight) + "_" + run_id[:16]
    experiment_dir = config.EXPERIMENTS_DIR / stage / model_type / name
    model_path = config.MODELS_DIR / stage / model_type / (name + ".pt")
    manifest_path = experiment_dir / "artifact_manifest.json"
    history_path = experiment_dir / "training_history.csv"
    snapshot_path = experiment_dir / "config_snapshot.json"
    reuse = model_path.exists() and not config.FORCE_RETRAIN
    if reuse:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["run_id"] != run_id or manifest["checkpoint_sha256"] != file_hash(model_path):
            raise ValueError("Checkpoint provenance mismatch.")
        for filename, digest in manifest["files"].items():
            if file_hash(experiment_dir / filename) != digest:
                raise ValueError("Artifact integrity mismatch: " + filename)
        if json.loads(snapshot_path.read_text(encoding="utf-8")) != snapshot:
            raise ValueError("Configuration mismatch.")
        history = pd.read_csv(history_path).to_dict(orient="list")
    elif not config.FORCE_RETRAIN and manifest_path.exists():
        raise ValueError("Checkpoint missing for existing experiment.")
    experiment_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.unlink(missing_ok=True)
    train, val = apply_scaler(train, scaler, features), apply_scaler(val, scaler, features)
    X_train, y_train = create_windows(train, features, target_col=config.TARGET_COL,
        window_size=config.WINDOW_SIZE, stride=config.STRIDE)
    X_val, y_val = create_windows(val, features, target_col=config.TARGET_COL,
        window_size=config.WINDOW_SIZE, stride=config.STRIDE)

    def loader(X, y, shuffle=False):
        return DataLoader(SequenceDataset(X, y), batch_size=config.BATCH_SIZE, shuffle=shuffle)

    def new_model():
        return get_model(model_type=model_type, input_size=len(features),
            hidden_size=config.HIDDEN_SIZE, num_layers=config.NUM_LAYERS,
            dropout=config.DROPOUT, conv_channels=config.CONV_CHANNELS,
            kernel_size=config.KERNEL_SIZE)

    if not reuse:
        model, history = train_model(new_model(), loader(X_train, y_train, True),
            loader(X_val, y_val), early_stopping=EarlyStopping(
                patience=config.PATIENCE, min_delta=config.MIN_DELTA,
                save_path=model_path, verbose=True), learning_rate=config.LEARNING_RATE,
            num_epochs=config.NUM_EPOCHS, loss_type=loss_type, huber_delta=config.HUBER_DELTA,
            low_rul_threshold=low_rul_threshold, low_rul_weight=low_rul_weight)
    device = get_device()
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or not {"model_state_dict", "best_loss", "epoch"} <= checkpoint.keys():
        raise ValueError("Checkpoint metadata missing.")
    best_model = new_model().to(device)
    best_model.load_state_dict(checkpoint["model_state_dict"])
    if evaluation_split == "validation":
        X, y, _, metadata = create_validation_windows(val, features,
            window_size=config.WINDOW_SIZE, random_seed=seed, return_metadata=True)
    else:
        test = filter_selected_sensors(load_test_data(dataset), selected,
                                       include_op_settings=include_ops)
        X, y, metadata = create_test_windows(test, load_rul_data(dataset), features,
            scaler=scaler, window_size=config.WINDOW_SIZE, return_metadata=True)
    eval_loader = loader(X, y)
    y_pred = predict(best_model, eval_loader)
    set_seed(seed + 1000)
    mean, std, draws = predict_with_uncertainty(best_model, eval_loader,
                                               n_iter=config.MC_DROPOUT_ITERATIONS)
    draws = np.ascontiguousarray(draws)
    y = np.asarray(y)
    metrics = evaluate_regression(y, y_pred)
    uncertainty_metrics = evaluate_regression(y, mean)
    analysis = analyze_uncertainty(y, mean, std)
    predictions = pd.DataFrame(metadata)
    predictions.insert(0, "sample_id", np.arange(len(y)))
    predictions = predictions.assign(y_true=y, y_pred_det=y_pred,
                                     y_pred_mean=mean, y_pred_std=std)
    costs = dict(preventive_cost=config.PREVENTIVE_COST, failure_cost=config.FAILURE_COST,
                 inspection_cost=config.INSPECTION_COST, lost_life_cost=config.LOST_LIFE_COST)
    decisions, tables, decision_rows = {}, [], []
    for method in probability_methods:
        d = decision_summary(y, mean, std, threshold=config.DECISION_THRESHOLD,
            alpha=config.DECISION_ALPHA, all_predictions=draws, probability_method=method)
        decisions[method] = d
        predictions["prob_failure_" + method] = d["prob_failure"]
        predictions["decision_" + method] = d["decisions"]
        table = compare_maintenance_policies(y, mean, std, d["decisions"],
            threshold=config.DECISION_THRESHOLD, all_predictions=draws,
            probability_method=method, **costs)
        tables.append(table.assign(probability_method=method))
        decision_rows.append(dict(probability_method=method, **{k:d[k] for k in
            ("precision", "recall", "f1", "tp", "fp", "fn", "tn")},
            brier_score=float(np.mean((np.asarray(d["prob_failure"])-np.asarray(d["actual_risk"]))**2))))
    d = decisions["gaussian"]
    predictions = predictions.assign(
        prob_failure=d["prob_failure"],
        decision=d["decisions"],
        actual_risk=d["actual_risk"]
    )
    cost_df = tables[0].drop(columns="probability_method")
    ua = cost_df.set_index("policy").loc["predictive_uncertainty_aware"]
    ec = cost_df.set_index("policy").loc["expected_cost_optimal"]
    row = dict(experiment_name=name, run_id=run_id, stage=stage, evaluation_split=evaluation_split,
        dataset=dataset, seed=seed, model_type=model_type, loss_type=loss_type,
        target_col=config.TARGET_COL, max_rul=config.MAX_RUL,
        low_rul_threshold=low_rul_threshold if loss_type=="weighted_mse" else None,
        low_rul_weight=low_rul_weight if loss_type=="weighted_mse" else None,
        **metrics, **{"unc_"+k:v for k,v in uncertainty_metrics.items()},
        precision=d["precision"], recall=d["recall"], f1=d["f1"],
        **{k:analysis[k] for k in ("coverage_80","coverage_90","coverage_95","avg_interval_width")},
        corr_error_uncertainty=analysis["correlation_error_uncertainty"],
        ua_total_cost=float(ua.total_cost), ua_avg_cost_per_sample=float(ua.avg_cost_per_sample),
        ua_num_actions=int(ua.num_actions), expected_cost_total=float(ec.total_cost),
        expected_cost_avg_cost_per_sample=float(ec.avg_cost_per_sample), expected_cost_num_actions=int(ec.num_actions),
        reactive_cost_reduction_pct_ua=float(ua.cost_reduction_vs_reactive_pct),
        reactive_cost_reduction_pct_expected=float(ec.cost_reduction_vs_reactive_pct),
        best_val_loss=float(checkpoint["best_loss"]), best_epoch=int(checkpoint["epoch"]))
    save_json(snapshot, snapshot_path)
    save_json(split_info, experiment_dir / "split_info.json")
    save_csv(pd.DataFrame({"feature":features}), experiment_dir / "feature_columns.csv")
    save_csv(stats, experiment_dir / "sensor_statistics.csv")
    atomic_write(experiment_dir / "scaler.pkl", lambda p:p.write_bytes(pickle.dumps(scaler)))
    save_csv(pd.DataFrame(history), history_path)
    save_csv(predictions, experiment_dir / "predictions.csv")
    save_csv(pd.DataFrame([row]), experiment_dir / "metrics.csv")
    save_csv(pd.DataFrame(decision_rows), experiment_dir / "decision_metrics.csv")
    save_csv(cost_df, experiment_dir / "cost_comparison.csv")
    save_csv(pd.concat(tables, ignore_index=True), experiment_dir / "cost_comparison_methods.csv")
    atomic_write(experiment_dir / "mc_predictions.npz", lambda p:np.savez_compressed(p,
        **{c:predictions[c].to_numpy() for c in ("sample_id","unit_id","cycle","history_length","padding_length","y_true","y_pred_det","y_pred_mean","y_pred_std")}, all_predictions=draws))
    save_json(dict(run_id=run_id, dataset=dataset, model_type=model_type, seed=seed,
        mc_seed=seed+1000, evaluation_split=evaluation_split, layout="K_by_N", std_ddof=0,
        n_samples=len(y), n_iter=len(draws), feature_columns=features, threshold=config.DECISION_THRESHOLD,
        alpha=config.DECISION_ALPHA, costs=costs), experiment_dir / "prediction_metadata.json")
    if evaluation_split == "validation" and config.SAVE_SENSITIVITY_RESULTS:
        sensitivity = sensitivity_analysis(y, mean, std, thresholds=config.DECISION_THRESHOLDS,
            alphas=config.DECISION_ALPHAS, all_predictions=draws, probability_method="gaussian")
        save_csv(sensitivity, experiment_dir / "decision_sensitivity.csv")
    if config.SAVE_SENSOR_STATS:
        figure_dir = config.FIGURE_DIR / stage / model_type / name
        plot_sensor_variance(stats, output_dir=figure_dir)
        plot_monotonicity(stats, output_dir=figure_dir)
    save_json(dict(run_id=run_id, checkpoint_sha256=file_hash(model_path),
        files={p.name:file_hash(p) for p in experiment_dir.iterdir() if p.is_file() and p != manifest_path}), manifest_path)
    if config.SAVE_METRICS:
        append_row_to_csv(row, config.RESULTS_DIR / stage / "all_results.csv")
    print("Experiment:", name, "RMSE:", row["rmse"], "Expected cost:", row["expected_cost_total"])
    return row
