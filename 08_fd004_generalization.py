import argparse
import hashlib
import inspect
import itertools
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import rankdata

STAGE = "08_fd004_generalization"
VALIDATION_STAGE = "08_fd004_validation"
DATASET = "FD004"
MODELS = ("cnn_lstm", "gru", "lstm")
LOSSES = ("mse", "huber", "weighted_mse")
METHODS = ("gaussian", "empirical")
SELECTION_SEEDS = [1, 7, 13, 21, 42, 55, 67, 77, 88, 99]
NEW_SEEDS = [3, 11, 19, 29, 37, 47, 59, 71, 83, 97]
SEEDS = SELECTION_SEEDS + NEW_SEEDS
WMSE_CONFIGURATIONS = {
    "cnn_lstm": (30, 7),
    "gru": (25, 10),
    "lstm": (25, 8),
}
T, ALPHA = 30, 0.8
CP, CF, CI, CL = 25.0, 100.0, 1.0, 0.5
MC_ITERATIONS = 50
GRID = np.arange(1, 101) / 100
TOP_K = 14
N_TRAIN, N_VAL, N_TEST = 200, 49, 248
BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20261216
KEYS = list(itertools.product(MODELS, LOSSES, SEEDS))
PRIMARY = ("f1", "ua_cost_per_100", "expected_cost_per_100")
METRICS = PRIMARY + ("recall", "precision", "rmse", "mae", "nasa_score")
HIGH = {"f1", "recall", "precision"}
REFERENCE = ("reactive", "preventive_oracle", "predictive_point_estimate")
UA, CR, EC = "predictive_uncertainty_aware", "cost_ratio_threshold", "expected_cost_optimal"
P10, TRANSFER = "validation_threshold", "validation_threshold_transfer"
RISK = {"risk_0.5": 0.5, "risk_1.5": 1.5, "risk_2": 2.0}
LABELS = {"cnn_lstm": "CNN-LSTM", "gru": "GRU", "lstm": "LSTM"}
LOSS_LABELS = {"mse": "MSE", "huber": "Huber", "weighted_mse": "Weighted MSE"}
COSTS = dict(preventive_cost=CP, failure_cost=CF, inspection_cost=CI, lost_life_cost=CL)
SETTINGS = dict(
    DATASET=DATASET, TARGET_COL="piecewise_rul", MAX_RUL=150,
    WINDOW_SIZE=30, STRIDE=1, VALIDATION_SPLIT=0.2,
    DETERMINISTIC=True, FORCE_RETRAIN=True,
    VAR_THRESHOLD=1e-4, MONO_THRESHOLD=0.2,
    BATCH_SIZE=64, LEARNING_RATE=1e-3, NUM_EPOCHS=50,
    HIDDEN_SIZE=64, NUM_LAYERS=2, DROPOUT=0.3,
    CONV_CHANNELS=32, KERNEL_SIZE=3, HUBER_DELTA=5.0,
    PATIENCE=5, MIN_DELTA=1e-4, USE_SCHEDULER=False,
    DECISION_THRESHOLD=T, DECISION_ALPHA=ALPHA,
    MC_DROPOUT_ITERATIONS=MC_ITERATIONS,
    PREVENTIVE_COST=CP, FAILURE_COST=CF, INSPECTION_COST=CI,
    LOST_LIFE_COST=CL, SAVE_METRICS=False, SAVE_SENSOR_STATS=True,
    SAVE_CONFIG_SNAPSHOT=True, SAVE_PREDICTIONS=True,
    SAVE_SENSITIVITY_RESULTS=False, SAVE_COST_RESULTS=True,
)
ARTIFACTS = {
    "config_snapshot.json", "split_info.json", "feature_columns.csv",
    "sensor_statistics.csv", "scaler.pkl", "training_history.csv",
    "predictions.csv", "metrics.csv", "decision_metrics.csv",
    "cost_comparison.csv", "cost_comparison_methods.csv",
    "mc_predictions.npz", "prediction_metadata.json",
}
ENDPOINTS = ["unit_id", "cycle", "history_length", "padding_length", "y_true"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def read_predictions(path):
    cols = ("y_true", "y_pred_det", "y_pred_mean", "y_pred_std",
            "prob_failure", "prob_failure_gaussian", "prob_failure_empirical")
    return pd.read_csv(path, converters={c: float for c in cols})


def source_protocol(root):
    s3 = root / "results" / "03_weighted_mse_search"
    s4 = root / "results" / "04_final_validation"
    s6 = root / "results" / "06_policy_comparison"
    s7 = root / "results" / "07_cost_sensitivity"
    m3, m4, m6, m7 = [read(p / "stage_complete.json") for p in (s3, s4, s6, s7)]
    selected, plan4 = read(s3 / "final_configurations.json"), read(s4 / "experiment_plan.json")
    require(m3["status"] == "completed" and m3["completed_runs"] == m3["expected_runs"] == 1920,
            "Stage 03 incomplete")
    require(selected["dataset"] == "FD001" and selected["evaluation_split"] == "validation"
            and selected["official_test_used_for_selection"] is False
            and selected["selection_method"] == "balanced_rank"
            and selected["selection_seeds"] == SELECTION_SEEDS and selected["max_rul"] == 150,
            "Invalid WMSE selection protocol")
    h = sha(s3 / "final_configurations.json")
    require(h == m3["final_configurations_sha256"] == plan4["source_selection_sha256"]
            == m4["source_selection_sha256"], "Stage 03/04 selection mismatch")
    require(m4["status"] == "completed" and m4["completed_runs"] == 360
            and m4["primary_seeds"] == SEEDS and m4["official_test_used_for_selection"] is False
            and sha(s4 / "experiment_plan.json") == m4["plan_sha256"]
            and sha(s4 / "final_validation_metrics.csv") == m4["results_sha256"],
            "Stage 04 incomplete or incompatible")
    require(m6["status"] == m7["status"] == "completed" and m6["seeds"] == SEEDS
            and m6["validation_runs"] == 90
            and sha(s4 / "stage_complete.json") == m6["stage04_sha256"]
            and sha(s6 / "stage_complete.json") == m7["source_sha256"],
            "Stage 06/07 provenance mismatch")
    for m, (t, w) in WMSE_CONFIGURATIONS.items():
        for obj in (selected, plan4):
            c = obj["configurations"][m]
            require((c["low_rul_threshold"], c["low_rul_weight"]) == (t, w),
                    f"WMSE configuration mismatch: {m}")
    path = s6 / "selected_thresholds.csv"
    require(sha(path) == m6["files"][path.relative_to(root).as_posix()],
            "Transferred P10 threshold hash mismatch")
    table = pd.read_csv(path)
    expected = set(itertools.product(MODELS, LOSSES, METHODS))
    require(len(table) == 18 and table.selected.eq(True).all()
            and set(table[["model", "loss", "method"]].itertuples(index=False, name=None)) == expected
            and table.alpha.between(0.01, 1).all(), "Invalid transferred P10 thresholds")
    cuts = {(r.model, r.loss, r.method): float(r.alpha) for r in table.itertuples()}
    provenance = {"selection_sha256": h, "fd001_p10_sha256": sha(path)}
    provenance.update({p.name + "_sha256": sha(p / "stage_complete.json")
                       for p in (s3, s4, s6, s7)})
    return cuts, provenance


def preflight(config, runner):
    required = {"stage", "evaluation_split", "final_test", "fd004_top_k", "include_op_settings"}
    require(required <= set(inspect.signature(runner.run_single_experiment).parameters),
            "Install the revised experiment_runner.py used in Stage 04")
    train = runner.load_train_data(DATASET)
    test = runner.load_test_data(DATASET)
    rul = runner.load_rul_data(DATASET)
    for name, frame, n in (("train", train, N_TRAIN + N_VAL), ("test", test, N_TEST)):
        require(frame.shape[1] == 26 and np.isfinite(frame.to_numpy(float)).all()
                and set(frame.unit_id) == set(range(1, n + 1))
                and not frame.duplicated(["unit_id", "cycle"]).any(), f"Invalid FD004 {name} data")
        for _, g in frame.groupby("unit_id"):
            cycles = np.sort(g.cycle.to_numpy())
            require(np.array_equal(cycles, np.arange(1, len(g) + 1)), f"Invalid {name} cycles")
    y = rul.true_rul.to_numpy(float)
    require(len(y) == N_TEST and np.isfinite(y).all() and (y >= 0).all(), "Invalid official RUL")
    lengths = test.groupby("unit_id").size().sort_index()
    require(train.groupby("unit_id").size().min() >= SETTINGS["WINDOW_SIZE"],
            "Training engine below window size")
    split_refs = {}
    for seed in SEEDS:
        _, _, a, b = runner.split_by_engine(train, val_split=0.2, random_seed=seed)
        require(len(a) == N_TRAIN and len(b) == N_VAL and not set(a) & set(b)
                and set(a) | set(b) == set(train.unit_id), "Invalid engine split")
        split_refs[seed] = {"train_units": list(map(int, a)), "validation_units": list(map(int, b))}
    audit = dict(training_engines=N_TRAIN, validation_engines=N_VAL, test_engines=N_TEST,
                 min_test_history=int(lengths.min()), max_test_history=int(lengths.max()),
                 padded_engines=int((lengths < 30).sum()),
                 max_padding=int(np.maximum(30 - lengths, 0).max()),
                 raw_hashes={f: sha(config.RAW_DATA_DIR / f)
                             for f in ("train_FD004.txt", "test_FD004.txt", "RUL_FD004.txt")})
    return test, rul, split_refs, audit


def distribution(mu, sd, draws, method):
    z = (mu - T) / np.where(sd > 0, sd, 1.0)
    p = np.where(sd > 0, ndtr(-z), (mu <= T).astype(float))
    excess = np.where(sd > 0, sd * np.exp(-z*z/2) / np.sqrt(2*np.pi)
                      + (mu - T) * ndtr(z), np.maximum(mu - T, 0))
    if method == "empirical":
        p = (draws <= T).mean(axis=0)
        excess = np.maximum(draws - T, 0).mean(axis=0)
    return p, np.maximum(excess, 0)


def realized(y, action):
    return CI + np.where(action, CP + CL * np.maximum(y - T, 0), CF * (y <= T))


def policy_actions(y, mu, sd, draws, local, transfer):
    actual = y <= T
    out = dict(zip(REFERENCE, (np.zeros(len(y), dtype=bool), actual, mu <= T)))
    probs = {}
    for method in METHODS:
        p, excess = distribution(mu, sd, draws, method)
        probs[method] = p
        suffix = "" if method == "gaussian" else "_empirical"
        actions = {UA: p >= ALPHA, CR: CP <= CF*p,
                   EC: CP + CL*excess <= CF*p,
                   P10: p >= local[method], TRANSFER: p >= transfer[method]}
        actions.update({name: CP <= rho*CF*p for name, rho in RISK.items()})
        require(np.array_equal(actions[CR], CP <= 1.0*CF*p), "Cost ratio equivalence")
        out.update({name + suffix: a for name, a in actions.items()})
    require(len(out) == 19, "Policy count mismatch")
    return out, probs


def audit_run(folder, checkpoint, runner, key, split_refs, evaluation, source_hashes):
    m, loss, seed = key
    manifest = read(folder / "artifact_manifest.json")
    cfg = read(folder / "config_snapshot.json")
    expected = dict(dataset=DATASET, model_type=m, loss_type=loss, random_seed=seed,
                    window_size=30, max_rul=150, target_col="piecewise_rul",
                    evaluation_split=evaluation, stage=VALIDATION_STAGE if evaluation == "validation" else STAGE,
                    include_op_settings=True, fd004_top_k=TOP_K, decision_threshold=T,
                    decision_alpha=ALPHA, mc_dropout_iterations=MC_ITERATIONS,
                    preventive_cost=CP, failure_cost=CF, inspection_cost=CI, lost_life_cost=CL)
    if loss == "weighted_mse":
        expected.update(zip(("low_rul_threshold", "low_rul_weight"), WMSE_CONFIGURATIONS[m]))
    require(all(cfg.get(k) == v for k, v in expected.items()), f"Configuration mismatch: {folder}")
    snapshot_settings = {
        "stride": 1, "validation_split": 0.2, "batch_size": 64,
        "learning_rate": 1e-3, "num_epochs": 50, "hidden_size": 64,
        "num_layers": 2, "dropout": 0.3, "conv_channels": 32, "kernel_size": 3,
        "huber_delta": 5.0, "patience": 5, "min_delta": 1e-4,
        "deterministic": True, "mc_seed": seed + 1000,
        "probability_methods": list(METHODS), "var_threshold": 1e-4, "mono_threshold": 0.2,
    }
    require(all(cfg.get(k) == v for k, v in snapshot_settings.items()), "Training settings mismatch")
    require(cfg["source_hashes"] == {k: v for k, v in source_hashes.items() if k != "config.py"},
            "Source hashes changed")
    require(runner.fingerprint(cfg) == manifest["run_id"] and ARTIFACTS <= set(manifest["files"])
            and sha(checkpoint) == manifest["checkpoint_sha256"], f"Invalid manifest: {folder}")
    for name, h in manifest["files"].items():
        require(Path(name).name == name and sha(folder / name) == h, f"Artifact mismatch: {name}")
    split = read(folder / "split_info.json")
    require(split == cfg["split_info"] == split_refs[seed], "Paired split mismatch")
    features = cfg["feature_columns"]
    require(len(features) == len(set(features)) == 17
            and set(features[:3]) == {"op_setting_1", "op_setting_2", "op_setting_3"}
            and all(f.startswith("sensor_") for f in features[3:])
            and pd.read_csv(folder / "feature_columns.csv").feature.tolist() == features,
            "Feature mismatch")
    require(len(cfg["scaler_mean"]) == len(cfg["scaler_scale"]) == 17
            and np.isfinite(cfg["scaler_mean"]).all()
            and np.isfinite(cfg["scaler_scale"]).all() and np.min(cfg["scaler_scale"]) > 0,
            "Scaler mismatch")
    p = read_predictions(folder / "predictions.csv").sort_values("sample_id").reset_index(drop=True)
    meta = read(folder / "prediction_metadata.json")
    require(not p.sample_id.duplicated().any() and not p.duplicated(["unit_id", "cycle"]).any()
            and meta["run_id"] == manifest["run_id"] and meta["evaluation_split"] == evaluation
            and meta["n_iter"] == 50 and meta["n_samples"] == len(p)
            and meta["feature_columns"] == features and meta["costs"] == COSTS,
            "Prediction metadata mismatch")
    if evaluation == "validation":
        require(set(p.unit_id) == set(split["validation_units"]) and not set(p.unit_id) & set(split["train_units"]),
                "Validation leakage")
    else:
        require(len(p) == N_TEST and set(p.unit_id) == set(range(1, N_TEST + 1)), "Invalid test endpoints")
    with np.load(folder / "mc_predictions.npz", allow_pickle=False) as z:
        draws = z["all_predictions"]
        for c in ["sample_id"] + ENDPOINTS + ["y_pred_det", "y_pred_mean", "y_pred_std"]:
            np.testing.assert_allclose(z[c], p[c], rtol=1e-7, atol=1e-8)
    require(draws.shape == (50, len(p)) and np.isfinite(draws).all() and (draws >= 0).all()
            and np.isfinite(p[["y_true", "y_pred_det", "y_pred_mean", "y_pred_std"]]).all().all()
            and (p[["y_true", "y_pred_det", "y_pred_mean", "y_pred_std"]] >= 0).all().all(), "Invalid predictions")
    np.testing.assert_allclose(draws.mean(0), p.y_pred_mean, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(draws.std(0), p.y_pred_std, rtol=1e-7, atol=1e-8)
    for method in METHODS:
        prob, _ = distribution(p.y_pred_mean.to_numpy(), p.y_pred_std.to_numpy(), draws, method)
        np.testing.assert_allclose(prob, p["prob_failure_" + method], rtol=1e-7, atol=1e-8)
        np.testing.assert_array_equal(prob >= ALPHA, p["decision_" + method])
    return cfg, p, draws, manifest


def fit_thresholds(validation):
    curves, rows, cuts = {}, [], {}
    for m, loss, method in itertools.product(MODELS, LOSSES, METHODS):
        values = []
        for seed in SELECTION_SEEDS:
            p, draws = validation[m, loss, seed]
            y = p.y_true.to_numpy()
            prob, _ = distribution(p.y_pred_mean.to_numpy(), p.y_pred_std.to_numpy(), draws, method)
            values.append(100 * realized(y, prob[None, :] >= GRID[:, None]).mean(axis=1))
        cost = np.mean(values, axis=0)
        idx = min(range(len(GRID)), key=lambda j: (round(float(cost[j]), 10), round(abs(GRID[j] - ALPHA), 8), j))
        cuts[m, loss, method] = float(GRID[idx])
        rows.extend(dict(model=m, loss=loss, method=method, alpha=a, validation_cost=c, selected=j == idx)
                    for j, (a, c) in enumerate(zip(GRID, cost)))
    require(len(cuts) == 18 and len(rows) == 1800, "Incomplete threshold selection")
    return cuts, pd.DataFrame(rows)


def evaluate_test(config, runner, key, source, checkpoint, dest, dest_checkpoint,
                  test, rul, cfg, manifest, local, transfer):
    import pickle
    import torch
    from torch.utils.data import DataLoader

    m, loss, seed = key
    features = cfg["feature_columns"]
    with (source / "scaler.pkl").open("rb") as f:
        scaler = pickle.load(f)
    np.testing.assert_allclose(scaler.mean_, cfg["scaler_mean"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(scaler.scale_, cfg["scaler_scale"], rtol=0, atol=1e-12)
    selected = [f for f in features if f.startswith("sensor_")]
    filtered = runner.filter_selected_sensors(test, selected, include_op_settings=True)
    X, y, meta = runner.create_test_windows(filtered, rul, features, scaler=scaler,
                                          window_size=30, return_metadata=True)
    device = runner.get_device()
    model = runner.get_model(model_type=m, input_size=len(features), hidden_size=64,
                             num_layers=2, dropout=0.3, conv_channels=32, kernel_size=3).to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    loader = DataLoader(runner.SequenceDataset(X, y), batch_size=SETTINGS["BATCH_SIZE"], shuffle=False)
    runner.set_seed(seed)
    pred = runner.predict(model, loader)
    runner.set_seed(seed + 1000)
    mu, sd, draws = runner.predict_with_uncertainty(model, loader, n_iter=50)
    y, draws = np.asarray(y), np.ascontiguousarray(draws)
    p = pd.DataFrame(meta)
    p.insert(0, "sample_id", np.arange(len(y)))
    p = p.assign(y_true=y, y_pred_det=pred, y_pred_mean=mu, y_pred_std=sd)
    actions, probs = policy_actions(y, mu, sd, draws, local, transfer)
    decision_rows, tables = [], []
    for method in METHODS:
        suffix = "" if method == "gaussian" else "_empirical"
        a = actions[UA + suffix]
        p["prob_failure_" + method] = probs[method]
        p["decision_" + method] = a.astype(int)
        d = runner.decision_summary(y, mu, sd, threshold=T, alpha=ALPHA,
                                    all_predictions=draws, probability_method=method)
        np.testing.assert_array_equal(d["decisions"], a)
        decision_rows.append(dict(probability_method=method, **{k: d[k] for k in
                                  ("precision", "recall", "f1", "tp", "fp", "fn", "tn")},
                                  brier_score=float(np.mean((probs[method] - (y <= T))**2))))
        tables.append(runner.compare_maintenance_policies(y, mu, sd, a, threshold=T,
                      all_predictions=draws, probability_method=method, **COSTS).assign(probability_method=method))
    p = p.assign(prob_failure=p.prob_failure_gaussian, decision=p.decision_gaussian, actual_risk=y <= T)
    stats = runner.evaluate_regression(y, pred)
    mc_stats = runner.evaluate_regression(y, mu)
    unc = runner.analyze_uncertainty(y, mu, sd)
    cost_df = tables[0].drop(columns="probability_method")
    ua, ec = (cost_df.set_index("policy").loc[n] for n in (UA, EC))
    for key_name, a in ((UA, ua), (EC, ec)):
        np.testing.assert_allclose(realized(y, actions[key_name]).sum(), a.total_cost, rtol=0, atol=1e-8)
    snapshot = dict(cfg, stage=STAGE, evaluation_split="test",
                    validation_run_id=manifest["run_id"], validation_manifest_sha256=sha(source / "artifact_manifest.json"),
                    test_data_hash=runner.frame_hash(test), test_rul_hash=runner.frame_hash(rul))
    rid = runner.fingerprint(snapshot)
    require(dest.name.endswith(rid[:16]), "Test run ID mismatch")
    row = dict(experiment_name=dest.name, run_id=rid, stage=STAGE, dataset=DATASET,
               evaluation_split="test", model_type=m, loss_type=loss, seed=seed,
               target_col="piecewise_rul", max_rul=150,
               low_rul_threshold=WMSE_CONFIGURATIONS[m][0] if loss == LOSSES[-1] else None,
               low_rul_weight=WMSE_CONFIGURATIONS[m][1] if loss == LOSSES[-1] else None,
               **stats, **{"unc_" + k: v for k, v in mc_stats.items()},
               **{k: decision_rows[0][k] for k in ("precision", "recall", "f1")},
               **{k: unc[k] for k in ("coverage_80", "coverage_90", "coverage_95", "avg_interval_width")},
               corr_error_uncertainty=unc["correlation_error_uncertainty"],
               ua_total_cost=float(ua.total_cost), expected_cost_total=float(ec.total_cost),
               ua_avg_cost_per_sample=float(ua.avg_cost_per_sample),
               expected_cost_avg_cost_per_sample=float(ec.avg_cost_per_sample),
               ua_cost_per_100=100*float(ua.avg_cost_per_sample),
               expected_cost_per_100=100*float(ec.avg_cost_per_sample),
               ua_num_actions=int(ua.num_actions), expected_cost_num_actions=int(ec.num_actions),
               reactive_cost_reduction_pct_ua=float(ua.cost_reduction_vs_reactive_pct),
               reactive_cost_reduction_pct_expected=float(ec.cost_reduction_vs_reactive_pct),
               best_epoch=int(ckpt["epoch"]), best_val_loss=float(ckpt["best_loss"]),
               num_test_samples=len(y))
    dest.mkdir(parents=True, exist_ok=True)
    dest_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint, dest_checkpoint)
    for name in ("split_info.json", "feature_columns.csv", "sensor_statistics.csv", "scaler.pkl", "training_history.csv"):
        shutil.copy2(source / name, dest / name)
    write_json(dest / "config_snapshot.json", snapshot)
    write_csv(dest / "predictions.csv", p)
    write_csv(dest / "metrics.csv", pd.DataFrame([row]))
    write_csv(dest / "decision_metrics.csv", pd.DataFrame(decision_rows))
    write_csv(dest / "cost_comparison.csv", cost_df)
    write_csv(dest / "cost_comparison_methods.csv", pd.concat(tables, ignore_index=True))
    runner.atomic_write(dest / "mc_predictions.npz", lambda f: np.savez_compressed(f,
        **{c: p[c].to_numpy() for c in ["sample_id"] + ENDPOINTS + ["y_pred_det", "y_pred_mean", "y_pred_std"]},
        all_predictions=draws))
    write_json(dest / "prediction_metadata.json", dict(run_id=rid, dataset=DATASET, model_type=m,
        seed=seed, mc_seed=seed+1000, evaluation_split="test", layout="K_by_N", std_ddof=0,
        n_samples=len(y), n_iter=50, feature_columns=features, threshold=T, alpha=ALPHA, costs=COSTS))
    write_json(dest / "artifact_manifest.json", dict(run_id=rid, checkpoint_sha256=sha(dest_checkpoint),
        files={f.name: sha(f) for f in dest.iterdir() if f.is_file() and f.name != "artifact_manifest.json"}))


def contribution(p, actions):
    y, pred = p.y_true.to_numpy(), p.y_pred_det.to_numpy()
    err = pred - y
    actual, ua = y <= T, actions[UA]
    return np.stack((actual & ua, ua, actual, err**2, abs(err),
                     np.expm1(np.where(err < 0, -err/13, err/10)),
                     realized(y, ua), realized(y, actions[EC])), axis=-1)


def aggregate(sums, n):
    tp, flagged, actual, se, ae, nasa, ua, ec = np.moveaxis(sums, -1, 0)
    return dict(f1=2*tp/np.maximum(flagged+actual, 1), precision=tp/np.maximum(flagged, 1),
                recall=tp/np.maximum(actual, 1), rmse=np.sqrt(se/n), mae=ae/n,
                nasa_score=nasa, ua_cost_per_100=100*ua/n, expected_cost_per_100=100*ec/n)


def signed_rank(delta):
    d = np.round(np.asarray(delta, float), 10)
    x = d[d != 0]
    ranks = np.rint(2 * rankdata(abs(x), method="average")).astype(int)
    pos, neg = int(ranks[x > 0].sum()), int(ranks[x < 0].sum())
    ways = [1] + [0] * (pos + neg)
    for rank in ranks:
        for j in range(len(ways)-1, rank-1, -1):
            ways[j] += ways[j-rank]
    return dict(p_raw=min(1., 2*sum(ways[:min(pos, neg)+1]) / 2**len(x)),
                rank_biserial=(pos-neg)/(pos+neg) if len(x) else np.nan,
                n_nonzero=len(x), wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                losses=int((d < 0).sum()), win_rate=float((d > 0).mean()))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def resamples(cell, sw, ew):
    seeds, n, k = cell.shape
    obs = aggregate(cell.sum(1), n)
    pooled = (ew @ cell.transpose(1, 0, 2).reshape(n, -1)).reshape(len(ew), seeds, k)
    engine = aggregate(pooled, n)
    return obs, {metric: (sw @ obs[metric] / seeds, engine[metric].mean(1),
                          (sw*engine[metric]).sum(1)/seeds) for metric in METRICS}


def analyze(cells, b=BOOTSTRAP):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(SEEDS)
    engines = next(iter(cells.values())).shape[0]
    sw = rng.multinomial(n, np.full(n, 1/n), b).astype(float)
    ew = rng.multinomial(engines, np.full(engines, 1/engines), b).astype(float)
    tests, diffs = [], []
    for m in MODELS:
        observed, boot = {}, {}
        for loss in LOSSES:
            observed[loss], boot[loss] = resamples(np.stack([cells[m, loss, s] for s in SEEDS]), sw, ew)
        for loss, metric in itertools.product(LOSSES[:2], METRICS):
            base, alt = observed[loss][metric], observed[LOSSES[-1]][metric]
            sign = 1 if metric in HIGH else -1
            improvement = sign*(alt-base)
            info = dict(model=m, baseline=loss, metric=metric,
                        family="primary" if metric in PRIMARY else "secondary")
            row = dict(**info, n_pairs=n, baseline_mean=base.mean(), wmse_mean=alt.mean(),
                       delta=improvement.mean(), median_delta=np.median(improvement), **signed_rank(improvement))
            for j, method in enumerate(("seed", "engine", "crossed")):
                ref, wmse = boot[loss][metric][j], boot[LOSSES[-1]][metric][j]
                row[method+"_low"], row[method+"_high"] = np.percentile(sign*(wmse-ref), [2.5, 97.5])
                if metric.endswith("per_100"):
                    row["reduction_pct"] = 100*improvement.mean()/base.mean()
                    row[method+"_pct_low"], row[method+"_pct_high"] = np.percentile(100*(ref-wmse)/ref, [2.5, 97.5])
            tests.append(row)
            diffs.extend(dict(**info, seed=s, reference=a, wmse=w, improvement=d)
                         for s, a, w, d in zip(SEEDS, base, alt, improvement))
    frame = pd.DataFrame(tests)
    for _, g in frame.groupby("family"):
        frame.loc[g.index, "p_holm"] = holm(g.p_raw)
    frame["reject_holm_005"] = frame.p_holm < .05
    return frame, pd.DataFrame(diffs)


def policy_tests(engine, b=BOOTSTRAP):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n, engines = len(SEEDS), engine.unit_id.nunique()
    sw = rng.multinomial(n, np.full(n, 1/n), b).astype(float)
    ew = rng.multinomial(engines, np.full(engines, 1/engines), b).astype(float)
    index = pd.MultiIndex.from_product([SEEDS, range(1, engines+1)], names=["seed", "unit_id"])
    rows = []
    for m, loss in itertools.product(MODELS, LOSSES):
        data = engine[engine.model.eq(m) & engine.loss.eq(loss)].set_index(["seed", "unit_id"]).reindex(index)
        require(not data.isna().any().any(), "Unpaired policy costs")
        for method in METHODS:
            suffix = "" if method == "gaussian" else "_empirical"
            alt = data["cost_" + EC + suffix].to_numpy().reshape(n, engines)
            for reference in (REFERENCE[-1], UA, CR, *RISK, P10, TRANSFER):
                ref_name = reference if reference in REFERENCE else reference + suffix
                ref = data["cost_" + ref_name].to_numpy().reshape(n, engines)
                delta = (ref-alt)*100/engines
                seed_delta = delta.sum(1)
                row = dict(model=m, loss=loss, method=method, reference=ref_name,
                           alternative=EC+suffix, delta=seed_delta.mean(),
                           reduction_pct=100*(ref.mean()-alt.mean())/ref.mean(),
                           **signed_rank(seed_delta))
                estimates = {
                    "seed": sw @ seed_delta / n,
                    "engine": ew @ delta.mean(0),
                    "crossed": ((sw @ delta)*ew).sum(1)/n,
                }
                for kind, draw in estimates.items():
                    row[kind+"_low"], row[kind+"_high"] = np.percentile(draw, [2.5, 97.5])
                rows.append(row)
    result = pd.DataFrame(rows)
    for _, g in result.groupby("method"):
        result.loc[g.index, "p_holm"] = holm(g.p_raw)
    result["reject_holm_005"] = result.p_holm < .05
    return result


def summarize(frame):
    columns = ["rmse", "mae", "nasa_score", "unc_rmse", "unc_mae", "unc_nasa_score",
               "precision", "recall", "f1", "coverage_80", "coverage_90", "coverage_95",
               "avg_interval_width", "brier_gaussian", "brier_empirical",
               "ua_total_cost", "expected_cost_total", "ua_avg_cost_per_sample",
               "expected_cost_avg_cost_per_sample", "ua_cost_per_100", "expected_cost_per_100"]
    groups = frame.groupby(["model_type", "loss_type"], sort=False)
    summary = groups[columns].agg(["mean", "std", "median", lambda x: x.quantile(.25), lambda x: x.quantile(.75)])
    summary.columns = [a + "_" + {"<lambda_0>": "q1", "<lambda_1>": "q3"}.get(b, b)
                       for a, b in summary.columns]
    for metric in columns:
        summary[metric + "_iqr"] = summary[metric + "_q3"] - summary[metric + "_q1"]
    summary["n_seeds"] = groups.size()
    return summary.reset_index()


def table8(summary, folder):
    write_csv(folder / "table8.csv", summary)
    cols = [("rmse", "RMSE", 2), ("f1", "F1", 3), ("recall", "Recall", 3),
            ("ua_cost_per_100", "UA Cost/100", 2), ("expected_cost_per_100", "EC Cost/100", 2)]
    lines = [r"\begin{table}[!ht]", r"\centering", r"\scriptsize",
             r"\begin{tabular}{llccccc}", r"\toprule",
             "Model & Loss & " + " & ".join(c[1] for c in cols) + r" \\", r"\midrule"]
    for r in summary.itertuples():
        label = LOSS_LABELS[r.loss_type]
        if r.loss_type == LOSSES[-1]:
            t, w = WMSE_CONFIGURATIONS[r.model_type]
            label += f" ({t},{w})"
        lines.append(LABELS[r.model_type] + " & " + label + " & " +
                     " & ".join(f"${getattr(r,k+'_mean'):.{d}f} \\pm {getattr(r,k+'_std'):.{d}f}$"
                                for k, _, d in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{FD004 test performance with FD001-selected loss parameters (20 seeds). Realized costs per 100 engines.}",
              r"\label{tab:fd004_generalization}", r"\end{table}"]
    (folder / "table8.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()

    import src.config as config
    import src.experiment_runner as runner

    for name, value in SETTINGS.items():
        require(hasattr(config, name), f"Missing revised config field: {name}")
        setattr(config, name, value)
    root = config.OUTPUT_DIR.resolve()
    out, tables, figures = (root / sub / STAGE for sub in ("results", "tables", "figures"))
    for folder in (out, tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    transfer, provenance = source_protocol(root)
    test, rul, splits, audit = preflight(config, runner)
    source_hashes = {p.name: sha(p) for p in sorted(Path(config.__file__).parent.glob("*.py"))}
    plan = dict(stage=STAGE, dataset=DATASET, expected_runs=180, seeds=SEEDS,
                selection_seeds=SELECTION_SEEDS, configurations={m: list(v) for m, v in WMSE_CONFIGURATIONS.items()},
                settings=SETTINGS, top_k=TOP_K, include_op_settings=True, models=list(MODELS),
                losses=list(LOSSES), source_hashes=source_hashes, provenance=provenance, audit=audit,
                script_sha256=sha(Path(__file__)), bootstrap=BOOTSTRAP, bootstrap_seed=BOOTSTRAP_SEED,
                official_test_used_for_selection=False, fd004_wmse_retuning=False,
                train_once=True,
                bootstrap_estimand="Mean per-seed metric; paired seed, engine and crossed resampling; pointwise intervals.",
                multiplicity="Holm within primary and secondary loss families; policy comparisons exploratory, Holm per method.",
                p10_grid="0.01 to 1.00, tie nearest 0.80 then smaller")
    print("\n" + "="*78 + "\nSTAGE 08 - FD004 GENERALIZATION\n" + "="*78)
    print("WMSE parameters:", WMSE_CONFIGURATIONS)
    print(f"Training/validation/test engines: {N_TRAIN}/{N_VAL}/{N_TEST}")
    print("Seeds:", SEEDS)
    print(f"Training runs: {len(KEYS)} | MC draws: {MC_ITERATIONS} | No FD004 WMSE search")
    print("Padded test engines:", audit["padded_engines"])
    print("PASS | data and upstream protocol", flush=True)
    if args.preflight:
        return
    plan_path = out / "experiment_plan.json"
    if plan_path.exists():
        require(read(plan_path) == plan, "Existing plan differs; archive Stage 08 before changing it")
    else:
        for stage in (VALIDATION_STAGE, STAGE):
            require(not any((config.EXPERIMENTS_DIR / stage).glob("*/*/artifact_manifest.json")),
                    "Existing artifacts without experiment plan")
        write_json(plan_path, plan)
    if not args.smoke_test:
        (out / "stage_complete.json").unlink(missing_ok=True)
    start = time.monotonic()

    training, validation, pre_refs, val_ep, records = {}, {}, {}, {}, []
    todo = KEYS[:1] if args.smoke_test else KEYS
    for i, key in enumerate(todo, 1):
        m, loss, seed = key
        print(f"[{i}/{len(todo)}] VALIDATION | {LABELS[m]} | {LOSS_LABELS[loss]} | Seed={seed}", flush=True)
        candidates = []
        for f in (config.EXPERIMENTS_DIR / VALIDATION_STAGE / m).glob("*/config_snapshot.json"):
            c = read(f)
            if (c.get("model_type"), c.get("loss_type"), c.get("random_seed")) == key:
                if (f.parent / "artifact_manifest.json").is_file():
                    candidates.append(f.parent)
        require(len(candidates) <= 1, "Duplicate validation artifacts")
        if candidates:
            folder = candidates[0]
        else:
            require(not args.analysis_only, f"Missing validation run {key}")
            t, w = WMSE_CONFIGURATIONS[m] if loss == LOSSES[-1] else (None, None)
            row = runner.run_single_experiment(model_type=m, loss_type=loss, seed=seed,
                  low_rul_threshold=t, low_rul_weight=w, stage=VALIDATION_STAGE,
                  evaluation_split="validation", final_test=False, probability_methods=METHODS,
                  fd004_top_k=TOP_K, include_op_settings=True)
            folder = config.EXPERIMENTS_DIR / VALIDATION_STAGE / m / row["experiment_name"]
        checkpoint = config.MODELS_DIR / VALIDATION_STAGE / m / (folder.name + ".pt")
        cfg, p, draws, manifest = audit_run(folder, checkpoint, runner, key, splits, "validation", source_hashes)
        pre = {k: cfg[k] for k in ("feature_columns", "scaler_mean", "scaler_scale", "train_data_hash")}
        require(pre_refs.setdefault(seed, pre) == pre, "Unpaired preprocessing")
        endpoints = p[ENDPOINTS].to_numpy()
        require(np.array_equal(val_ep.setdefault(seed, endpoints), endpoints), "Unpaired validation endpoints")
        training[key] = (folder, checkpoint, cfg, manifest)
        validation[key] = (p, draws)
        records.append(dict(model=m, loss=loss, seed=seed, run_id=manifest["run_id"],
                            experiment_name=folder.name, validation_samples=len(p),
                            manifest_sha256=sha(folder / "artifact_manifest.json")))
        write_csv(out / ("smoke_validation.csv" if args.smoke_test else "validation_runs.csv"), pd.DataFrame(records))
    if args.smoke_test:
        print("PASS | smoke validation. Checkpoint retained; no official test evaluation.")
        return
    require(len(training) == 180 and len({v[3]["run_id"] for v in training.values()}) == 180,
            "Incomplete validation")
    cuts, grid = fit_thresholds(validation)
    write_csv(out / "validation_grid.csv", grid)
    selected = grid[grid.selected].copy()
    selected["alpha_fd001"] = [transfer[r.model, r.loss, r.method] for r in selected.itertuples()]
    write_csv(out / "selected_thresholds.csv", selected)
    print("PASS | 18 FD004 validation thresholds frozen; beginning official test", flush=True)

    results, cells, policy_rows, padding_rows, engine_rows = [], {}, [], [], []
    test_cycles = test.groupby("unit_id").cycle.max().sort_index().to_numpy()
    test_y = rul.true_rul.to_numpy(float)
    for i, key in enumerate(KEYS, 1):
        m, loss, seed = key
        source, checkpoint, cfg, manifest = training[key]
        local = {method: cuts[m, loss, method] for method in METHODS}
        frozen = {method: transfer[m, loss, method] for method in METHODS}
        snapshot = dict(cfg, stage=STAGE, evaluation_split="test", validation_run_id=manifest["run_id"],
                        validation_manifest_sha256=sha(source / "artifact_manifest.json"),
                        test_data_hash=runner.frame_hash(test), test_rul_hash=runner.frame_hash(rul))
        name = source.name.rsplit("_", 1)[0] + "_" + runner.fingerprint(snapshot)[:16]
        dest = config.EXPERIMENTS_DIR / STAGE / m / name
        dest_checkpoint = config.MODELS_DIR / STAGE / m / (name + ".pt")
        print(f"[{i}/180] TEST | {LABELS[m]} | {LOSS_LABELS[loss]} | Seed={seed}", flush=True)
        if not (dest / "artifact_manifest.json").is_file():
            require(not args.analysis_only, f"Missing test run {key}")
            evaluate_test(config, runner, key, source, checkpoint, dest, dest_checkpoint,
                          test, rul, cfg, manifest, local, frozen)
        test_cfg, p, draws, test_manifest = audit_run(dest, dest_checkpoint, runner, key, splits, "test", source_hashes)
        require(test_cfg == snapshot and test_manifest["checkpoint_sha256"] == manifest["checkpoint_sha256"],
                "Test not evaluated from the validation checkpoint")
        order = np.argsort(p.unit_id.to_numpy())
        p, draws = p.iloc[order].reset_index(drop=True), draws[:, order]
        np.testing.assert_array_equal(p.unit_id, np.arange(1, N_TEST + 1))
        np.testing.assert_array_equal(p.cycle, test_cycles)
        np.testing.assert_array_equal(p.y_true, test_y)
        y, pred, mu, sd = (p[c].to_numpy() for c in ("y_true", "y_pred_det", "y_pred_mean", "y_pred_std"))
        actions, probs = policy_actions(y, mu, sd, draws, local, frozen)
        cell = contribution(p, actions)
        cells[key] = cell
        row = pd.read_csv(dest / "metrics.csv").iloc[0].to_dict()
        require(row["run_id"] == test_manifest["run_id"], "Metric provenance mismatch")
        for metric, estimate in aggregate(cell.sum(0), len(y)).items():
            np.testing.assert_allclose(row[metric], estimate, rtol=2e-6, atol=1e-8)
        for method in METHODS:
            row["brier_" + method] = float(np.mean((probs[method] - (y <= T))**2))
        results.append(row)
        costs = {name: realized(y, a) for name, a in actions.items()}
        oracle = costs["preventive_oracle"]
        for name, a in actions.items():
            c = costs[name]
            require((c >= oracle - 1e-9).all(), "Oracle cost bound")
            tp, fp, fn = (int((a & (y <= T)).sum()), int((a & (y > T)).sum()),
                          int((~a & (y <= T)).sum()))
            policy_rows.append(dict(model=m, loss=loss, seed=seed, policy=name,
                n_engines=len(y), num_actions=int(a.sum()), tp=tp, fp=fp, fn=fn,
                f1=2*tp/max(2*tp+fp+fn, 1), total_cost=c.sum(),
                cost_per_engine=c.mean(), cost_per_100=100*c.mean(),
                reduction_vs_reactive_pct=100*(1-c.sum()/costs["reactive"].sum())))
        engine_rows.append(pd.DataFrame(dict(model=m, loss=loss, seed=seed,
            unit_id=p.unit_id, y_true=y, y_pred_det=pred, y_pred_mean=mu, y_pred_std=sd,
            padding_length=p.padding_length, decision_ua=actions[UA].astype(int),
            decision_ec=actions[EC].astype(int), cost_ua=costs[UA], cost_ec=costs[EC],
            **{"cost_"+name: c for name, c in costs.items()})))
        for padded, mask in ((True, p.padding_length.to_numpy() > 0), (False, p.padding_length.to_numpy() == 0)):
            if mask.any():
                padding_rows.append(dict(model=m, loss=loss, seed=seed, padded=padded,
                    n_engines=int(mask.sum()), rmse=np.sqrt(np.mean((pred[mask]-y[mask])**2)),
                    ec_cost_per_100=100*costs[EC][mask].mean()))
        write_csv(out / "final_validation_metrics.csv", pd.DataFrame(results))
    frame = pd.DataFrame(results)
    require(len(frame) == frame.run_id.nunique() == 180 and len(cells) == 180, "Incomplete test runs")
    engine = pd.concat(engine_rows, ignore_index=True)
    policies = pd.DataFrame(policy_rows)
    require(len(engine) == 180*N_TEST and len(policies) == 180*19, "Incomplete policy records")
    write_csv(out / "engine_metrics.csv", engine)
    write_csv(out / "policy_metrics.csv", policies)
    write_csv(out / "padding_analysis.csv", pd.DataFrame(padding_rows))
    summary = summarize(frame)
    write_csv(out / "final_summary.csv", summary)
    table8(summary, tables)
    stats, differences = analyze(cells)
    write_csv(out / "paired_differences.csv", differences)
    write_csv(out / "wilcoxon_results.csv", stats)
    write_csv(tables / "statistical_comparison.csv", stats)
    pol_summary = policies.groupby(["model", "loss", "policy"], as_index=False).agg(
        cost_mean=("cost_per_100", "mean"), cost_sd=("cost_per_100", "std"),
        reduction_mean=("reduction_vs_reactive_pct", "mean"))
    write_csv(tables / "policy_comparison.csv", pol_summary)
    write_csv(out / "policy_contrasts.csv", policy_tests(engine))
    fd001 = pd.read_csv(root / "results" / "04_final_validation" / "final_validation_metrics.csv")
    require(len(fd001[fd001.max_rul.eq(150)]) == 180, "Wrong FD001 comparison set")
    comparison = pd.concat([fd001[fd001.max_rul.eq(150)].assign(dataset="FD001"), frame], ignore_index=True)
    cols = ["rmse", "f1", "recall", "ua_cost_per_100", "expected_cost_per_100"]
    cross = comparison.groupby(["dataset", "model_type", "loss_type"], as_index=False)[cols].mean()
    write_csv(tables / "fd001_fd004_comparison.csv", cross)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for ax, m in zip(axes, MODELS):
        sub = cross[cross.model_type.eq(m)]
        for i, dataset in enumerate(("FD001", "FD004")):
            values = sub[sub.dataset.eq(dataset)].set_index("loss_type").loc[list(LOSSES), "expected_cost_per_100"]
            ax.bar(np.arange(3)+(i-.5)*.36, values, width=.36, label=dataset)
        ax.set_xticks(range(3), ["MSE", "Huber", "WMSE"])
        ax.set_title(LABELS[m])
        ax.set_ylabel("Realized EC cost / 100 engines")
    axes[0].legend()
    for ext in ("png", "pdf"):
        fig.savefig(figures / f"fd001_fd004_cost.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    all_files = {p.relative_to(root).as_posix(): sha(p) for folder in (out, tables, figures)
                 for p in folder.iterdir() if p.is_file() and p.name != "stage_complete.json"}
    write_json(out / "stage_complete.json", dict(stage=STAGE, status="completed", dataset=DATASET,
        completed_runs=180, expected_runs=180, validation_runs=180, test_runs=180,
        training_runs=180, n_engines=N_TEST, primary_seeds=SEEDS, bootstrap=BOOTSTRAP,
        p10_validation_runs=90, p10_selected_thresholds=18,
        policy_evaluations=len(policies), wmse_retuning=False, official_test_used_for_selection=False,
        plan_sha256=sha(plan_path), files=all_files, elapsed_seconds=time.monotonic()-start))
    print(summary[["model_type", "loss_type", "rmse_mean", "f1_mean", "recall_mean",
                   "ua_cost_per_100_mean", "expected_cost_per_100_mean"]].to_string(index=False))
    print("STAGE 08: COMPLETED", out, tables, figures, sep="\n")


if __name__ == "__main__":
    main()
