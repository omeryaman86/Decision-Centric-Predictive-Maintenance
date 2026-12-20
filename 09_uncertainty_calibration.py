import argparse
import hashlib
import itertools
import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

STAGE = "09_uncertainty_calibration"
MODELS = ("cnn_lstm", "gru", "lstm")
LOSSES = ("mse", "huber", "weighted_mse")
DATASETS = {"FD001": ("04_final_validation", 100), "FD004": ("08_fd004_generalization", 248)}
SEEDS = [1, 7, 13, 21, 42, 55, 67, 77, 88, 99, 3, 11, 19, 29, 37, 47, 59, 71, 83, 97]
WMSE_CONFIGURATIONS = {"cnn_lstm": (30, 7), "gru": (25, 10), "lstm": (25, 8)}
METHODS = ("gaussian", "empirical")
CALIBRATED = "scaled_gaussian"
ALL_METHODS = METHODS + (CALIBRATED,)
SELECTION_SEEDS = SEEDS[:10]
SIGMA_FLOOR = 1e-6
Z_95 = 1.96
MC_GRID = (10, 20, 25, 30, 50, 100, 200, 500)
MC_REFERENCE = 500
MC_SAVED = 50
LEVELS = (.10, .20, .30, .40, .50, .60, .70, .80, .90, .95, .99)
T, ALPHA = 30, .8
NEAR_THRESHOLD = 10
CP, CF, CI, CL = 25., 100., 1., .5
BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20261216
FRESH_SEED_OFFSET = 90000
KEY = ["dataset", "model", "loss", "seed"]
GROUP = KEY[:-1]
ENDPOINTS = ["unit_id", "cycle", "history_length", "padding_length", "y_true"]
LABELS = {"cnn_lstm": "CNN-LSTM", "gru": "GRU", "lstm": "LSTM",
          "mse": "MSE", "huber": "Huber", "weighted_mse": "WMSE"}
METRICS = ("crps", "brier", "log_loss", "coverage_95", "width_95", "interval_score_95",
           "ua_cost_per_100", "ec_cost_per_100")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_protocol(root):
    records, plans, provenance = [], {}, {}
    for dataset, (stage, n) in DATASETS.items():
        base = root / "results" / stage
        done, plan = read(base / "stage_complete.json"), read(base / "experiment_plan.json")
        require(done["stage"] == stage and done["status"] == "completed"
                and done["official_test_used_for_selection"] is False,
                f"Incomplete upstream stage: {stage}")
        require(sha(base / "experiment_plan.json") == done["plan_sha256"], "Plan hash mismatch")
        path = base / "final_validation_metrics.csv"
        if dataset == "FD001":
            require(done["completed_runs"] == done["expected_runs"] == 360
                    and done["primary_runs"] == 180 and plan["primary_rul_cap"] == 150
                    and plan["primary_seeds"] == SEEDS, "Invalid Stage 04 design")
            require(sha(path) == done["results_sha256"], "Stage 04 results hash mismatch")
            chosen = {m: (v["low_rul_threshold"], v["low_rul_weight"])
                      for m, v in plan["configurations"].items()}
        else:
            require(done["completed_runs"] == done["expected_runs"] == 180
                    and done["wmse_retuning"] is False and plan["seeds"] == SEEDS,
                    "Invalid Stage 08 design")
            require(sha(path) == done["files"][path.relative_to(root).as_posix()],
                    "Stage 08 results hash mismatch")
            chosen = {m: tuple(v) for m, v in plan["configurations"].items()}
        require(chosen == WMSE_CONFIGURATIONS, "WMSE parameters changed")
        settings = {"MAX_RUL": 150, "WINDOW_SIZE": 30, "TARGET_COL": "piecewise_rul",
                    "MC_DROPOUT_ITERATIONS": 50, "DECISION_THRESHOLD": T, "DECISION_ALPHA": ALPHA,
                    "PREVENTIVE_COST": CP, "FAILURE_COST": CF, "INSPECTION_COST": CI, "LOST_LIFE_COST": CL}
        require(all(plan["settings"][k] == v for k, v in settings.items()), "Protocol changed")
        df = pd.read_csv(path)
        df = df[df.max_rul.eq(150)].copy()
        keys = set(df[["model_type", "loss_type", "seed"]].itertuples(index=False, name=None))
        require(len(df) == df.run_id.nunique() == 180
                and keys == set(itertools.product(MODELS, LOSSES, SEEDS))
                and df.dataset.eq(dataset).all() and df.evaluation_split.eq("test").all()
                and df.num_test_samples.eq(n).all(), "Unexpected test runs")
        for m, (t, w) in WMSE_CONFIGURATIONS.items():
            a = df[df.model_type.eq(m) & df.loss_type.eq("weighted_mse")]
            require(a.low_rul_threshold.eq(t).all() and a.low_rul_weight.eq(w).all(),
                    "Wrong WMSE run")
        df["source_stage"] = stage
        records.append(df)
        plans[dataset] = plan
        provenance[dataset] = {"plan": sha(base / "experiment_plan.json"),
                               "results": sha(path), "completion": sha(base / "stage_complete.json")}
    return pd.concat(records, ignore_index=True), plans, provenance


def load_run(root, row, references):
    folder = root / "experiments" / row.source_stage / row.model_type / row.experiment_name
    checkpoint = root / "models" / row.source_stage / row.model_type / (row.experiment_name + ".pt")
    manifest = read(folder / "artifact_manifest.json")
    require(manifest["run_id"] == row.run_id and sha(checkpoint) == manifest["checkpoint_sha256"],
            f"Checkpoint mismatch: {folder}")
    needed = {"config_snapshot.json", "split_info.json", "feature_columns.csv", "scaler.pkl",
              "predictions.csv", "prediction_metadata.json", "mc_predictions.npz"}
    require(needed <= set(manifest["files"]), "Missing run artifacts")
    for name in needed:
        require(sha(folder / name) == manifest["files"][name], f"Artifact mismatch: {folder / name}")
    cfg, meta = read(folder / "config_snapshot.json"), read(folder / "prediction_metadata.json")
    require(fingerprint(cfg) == row.run_id, "Configuration fingerprint mismatch")
    expected = dict(dataset=row.dataset, model_type=row.model_type, loss_type=row.loss_type,
                    random_seed=int(row.seed), evaluation_split="test", max_rul=150,
                    target_col="piecewise_rul", window_size=30, mc_dropout_iterations=50,
                    decision_threshold=T, decision_alpha=ALPHA,
                    preventive_cost=CP, failure_cost=CF, inspection_cost=CI, lost_life_cost=CL)
    require(all(cfg[k] == v for k, v in expected.items()), "Run configuration changed")
    if row.loss_type == "weighted_mse":
        require((cfg["low_rul_threshold"], cfg["low_rul_weight"]) == WMSE_CONFIGURATIONS[row.model_type],
                "WMSE configuration mismatch")
    require(meta["run_id"] == row.run_id and meta["n_iter"] == 50
            and meta["layout"] == "K_by_N" and meta["std_ddof"] == 0
            and meta["evaluation_split"] == "test" and meta["threshold"] == T
            and meta["alpha"] == ALPHA and meta["dataset"] == row.dataset
            and meta["model_type"] == row.model_type and meta["seed"] == row.seed,
            "Prediction metadata mismatch")
    split = read(folder / "split_info.json")
    ntrain, nval = (80, 20) if row.dataset == "FD001" else (200, 49)
    train, val = set(split["train_units"]), set(split["validation_units"])
    require(len(train) == ntrain and len(val) == nval and not train & val
            and train | val == set(range(1, ntrain+nval+1))
            and split == cfg["split_info"], "Invalid training/validation split")
    features = cfg["feature_columns"]
    require(features == meta["feature_columns"]
            == pd.read_csv(folder / "feature_columns.csv").feature.tolist(), "Feature mismatch")
    require(len(features) == len(set(features)) and len(cfg["scaler_mean"]) == len(features)
            and len(cfg["scaler_scale"]) == len(features) and np.isfinite(cfg["scaler_mean"]).all()
            and np.isfinite(cfg["scaler_scale"]).all() and np.min(cfg["scaler_scale"]) > 0,
            "Scaler dimension mismatch")
    p = pd.read_csv(folder / "predictions.csv").sort_values("sample_id").reset_index(drop=True)
    n = DATASETS[row.dataset][1]
    require(len(p) == meta["n_samples"] == n and p.sample_id.is_unique
            and set(p.unit_id) == set(range(1, n+1)), "Invalid test endpoints")
    with np.load(folder / "mc_predictions.npz", allow_pickle=False) as z:
        index = np.argsort(z["sample_id"])
        for col in ["sample_id"] + ENDPOINTS + ["y_pred_det", "y_pred_mean", "y_pred_std"]:
            np.testing.assert_allclose(z[col][index], p[col], rtol=1e-7, atol=1e-8)
        draws = z["all_predictions"][:, index].astype(float)
    require(draws.shape == (50, n) and np.isfinite(draws).all() and (draws >= 0).all(),
            "Invalid saved MC predictions")
    np.testing.assert_allclose(draws.mean(0), p.y_pred_mean, atol=1e-8, rtol=1e-7)
    np.testing.assert_allclose(draws.std(0), p.y_pred_std, atol=1e-8, rtol=1e-7)
    order = np.argsort(p.unit_id.to_numpy())
    p, draws = p.iloc[order].reset_index(drop=True), draws[:, order]
    y = p.y_true.to_numpy(float)
    require(np.isfinite(y).all() and (y >= 0).all(), "Invalid true RUL")
    ep = p[ENDPOINTS].to_numpy()
    require(np.array_equal(references.setdefault(row.dataset, ep), ep), "Unmatched test endpoints")
    for method in METHODS:
        stats = distribution(draws, method)
        np.testing.assert_allclose(stats["p"], p["prob_failure_" + method], atol=1e-8, rtol=1e-7)
        np.testing.assert_array_equal(stats["p"] >= ALPHA, p["decision_" + method])
    mu, sd = draws.mean(0), draws.std(0)
    for level, z in ((80, 1.282), (90, 1.645), (95, 1.96)):
        coverage = ((y >= mu-z*sd) & (y <= mu+z*sd)).mean()
        np.testing.assert_allclose(coverage, getattr(row, f"coverage_{level}"), atol=1e-8)
    g = distribution(draws, "gaussian")
    for metric, a in (("ua_total_cost", g["ua"]), ("expected_cost_total", g["ec"])):
        np.testing.assert_allclose(realized(y, a).sum(), getattr(row, metric), atol=1e-7)
    tag = {k: v for k, v in zip(KEY, (row.dataset, row.model_type, row.loss_type, int(row.seed)))}
    return dict(tag=tag, folder=folder, checkpoint=checkpoint, cfg=cfg, p=p, draws=draws,
                run_id=row.run_id, manifest_sha=sha(folder / "artifact_manifest.json"),
                checkpoint_sha=manifest["checkpoint_sha256"])

def fit_scales(root, runs):
    """Fit one 95% SD multiplier per dataset/model/loss on validation endpoints only."""
    expected = set(itertools.product(MODELS, LOSSES, SELECTION_SEEDS))
    test_runs = {(r["tag"]["dataset"], r["tag"]["model"], r["tag"]["loss"], r["tag"]["seed"]): r
                 for r in runs}
    match_fields = (
        "dataset", "model_type", "loss_type", "random_seed", "target_col", "max_rul",
        "window_size", "stride", "validation_split", "batch_size", "learning_rate",
        "num_epochs", "hidden_size", "num_layers", "dropout", "conv_channels", "kernel_size",
        "huber_delta", "low_rul_threshold", "low_rul_weight", "patience", "min_delta",
        "deterministic", "mc_seed", "feature_columns", "split_info", "train_data_hash",
        "scaler_mean", "scaler_scale", "source_hashes", "mc_dropout_iterations",
        "decision_threshold", "decision_alpha", "preventive_cost", "failure_cost",
        "inspection_cost", "lost_life_cost", "include_op_settings"
    )
    scales, records, diagnostics, provenance = {}, [], [], {}
    for dataset, stage in (("FD001", "06_policy_comparison"), ("FD004", "08_fd004_generalization")):
        base = root / "results" / stage
        done = read(base / "stage_complete.json")
        require(done["stage"] == stage and done["status"] == "completed", "Incomplete validation source")
        path = base / "validation_runs.csv"
        require(sha(path) == done["files"][path.relative_to(root).as_posix()], "Validation index hash mismatch")
        provenance[dataset] = dict(index_sha256=sha(path), stage_complete_sha256=sha(base / "stage_complete.json"))
        if dataset == "FD001":
            require(done["stage04_sha256"] == sha(root / "results" / "04_final_validation" / "stage_complete.json"),
                    "Stage 06 validation source does not match Stage 04")
        else:
            require(done["validation_runs"] == 180, "Incomplete FD004 validation index")
        index = pd.read_csv(path)
        all_seeds = SELECTION_SEEDS if dataset == "FD001" else SEEDS
        require(len(index) == len(MODELS)*len(LOSSES)*len(all_seeds)
                and not index.duplicated(["model", "loss", "seed"]).any()
                and set(index[["model", "loss", "seed"]].itertuples(index=False, name=None))
                == set(itertools.product(MODELS, LOSSES, all_seeds)), "Invalid validation index")
        index = index[index.seed.isin(SELECTION_SEEDS)]
        require(set(index[["model", "loss", "seed"]].itertuples(index=False, name=None)) == expected,
                "Incomplete calibration seeds")
        residuals, endpoint_refs = {}, {}
        for row in index.itertuples(index=False):
            key = (row.model, row.loss, int(row.seed))
            test = test_runs[(dataset,)+key]
            st = row.stage if dataset == "FD001" else "08_fd004_validation"
            require(st == ("03_weighted_mse_search" if row.loss == "weighted_mse" else "02_baseline_screening")
                    if dataset == "FD001" else st == "08_fd004_validation", "Wrong validation stage")
            parent = root / "experiments" / st / row.model
            if dataset == "FD001":
                folders = list(parent.glob("*_"+row.run_id[:16]))
                require(len(folders) == 1 and row.corresponding_test_run_id == test["run_id"],
                        "FD001 validation source not matched to final test run")
                folder = folders[0]
            else:
                folder = parent / row.experiment_name
            man_path = folder / "artifact_manifest.json"
            require(sha(man_path) == row.manifest_sha256, "Validation manifest mismatch")
            manifest = read(man_path)
            require(manifest["run_id"] == row.run_id, "Validation run ID mismatch")
            for name in ("config_snapshot.json", "split_info.json", "predictions.csv",
                         "mc_predictions.npz", "prediction_metadata.json"):
                require(sha(folder / name) == manifest["files"][name], f"Validation artifact mismatch: {folder/name}")
            cfg = read(folder / "config_snapshot.json")
            meta = read(folder / "prediction_metadata.json")
            require(fingerprint(cfg) == row.run_id and cfg["evaluation_split"] == "validation"
                    and cfg["stage"] == st and cfg["dataset"] == dataset, "Invalid validation snapshot")
            require(all(cfg[k] == test["cfg"][k] for k in match_fields), "Training/preprocessing mismatch")
            if dataset == "FD004":
                require(test["cfg"]["validation_run_id"] == row.run_id
                        and test["cfg"]["validation_manifest_sha256"] == row.manifest_sha256
                        and test["checkpoint_sha"] == manifest["checkpoint_sha256"],
                        "FD004 validation checkpoint not linked to test")
            else:
                require(sha(folder / "config_snapshot.json") == row.config_sha256, "FD001 validation config mismatch")
            p = pd.read_csv(folder / "predictions.csv").sort_values("sample_id").reset_index(drop=True)
            split = read(folder / "split_info.json")
            require(split == cfg["split_info"] and set(p.unit_id) == set(split["validation_units"])
                    and not set(p.unit_id) & set(split["train_units"])
                    and p.sample_id.is_unique and not p.duplicated(["unit_id", "cycle"]).any(),
                    "Invalid calibration engine split")
            expected_n = row.n if dataset == "FD001" else row.validation_samples
            require(len(p) == expected_n == meta["n_samples"] and meta["run_id"] == row.run_id
                    and meta["evaluation_split"] == "validation" and meta["n_iter"] == MC_SAVED
                    and meta["layout"] == "K_by_N" and meta["std_ddof"] == 0, "Invalid validation metadata")
            with np.load(folder / "mc_predictions.npz", allow_pickle=False) as z:
                order = np.argsort(z["sample_id"])
                for col in ["sample_id"]+ENDPOINTS+["y_pred_mean", "y_pred_std"]:
                    np.testing.assert_allclose(z[col][order], p[col], rtol=1e-7, atol=1e-8)
                draws = z["all_predictions"][:, order].astype(float)
            require(draws.shape == (MC_SAVED, len(p)) and np.isfinite(draws).all() and (draws >= 0).all(),
                    "Invalid validation draws")
            mu, sd = draws.mean(0), draws.std(0)
            np.testing.assert_allclose(mu, p.y_pred_mean, rtol=1e-7, atol=1e-8)
            np.testing.assert_allclose(sd, p.y_pred_std, rtol=1e-7, atol=1e-8)
            y = p.y_true.to_numpy(float)
            require(np.isfinite(y).all() and (y >= 0).all(), "Invalid validation RUL")
            ep = p.sort_values(["unit_id", "cycle"])[ENDPOINTS].to_numpy()
            require(np.array_equal(endpoint_refs.setdefault(key[2], ep), ep), "Unmatched validation endpoints")
            residuals[key] = (np.abs(y-mu), sd)
            records.append(dict(dataset=dataset, model=key[0], loss=key[1], seed=key[2],
                                n_endpoints=len(p), n_engines=p.unit_id.nunique(),
                                run_id=row.run_id, manifest_sha256=row.manifest_sha256,
                                source_stage=st, matching_test_run_id=test["run_id"],
                                checkpoint_hash_matches=test["checkpoint_sha"] == manifest["checkpoint_sha256"]))
        for model, loss in itertools.product(MODELS, LOSSES):
            pairs = [residuals[model, loss, seed] for seed in SELECTION_SEEDS]
            standardized = [err/np.maximum(sd, SIGMA_FLOOR) for err, sd in pairs]
            values = np.concatenate(standardized)
            weights = np.concatenate([np.full(len(z), 1/(len(SELECTION_SEEDS)*len(z))) for z in standardized])
            order = np.argsort(values, kind="stable")
            cumulative = np.cumsum(weights[order])
            cumulative /= cumulative[-1]
            idx = min(np.searchsorted(cumulative, .95-1e-12), len(order)-1)
            q95 = float(values[order[idx]])
            # Include the quantile boundary despite floating-point rounding.
            factor = q95 / Z_95 * (1+1e-12)
            require(np.isfinite(factor) and factor > 0, "Invalid validation scale factor")
            scales[dataset, model, loss] = factor
            fitted_coverage = np.mean([(err <= Z_95*np.maximum(sd, SIGMA_FLOOR)*factor).mean()
                                       for err, sd in pairs])
            require(fitted_coverage >= .95-1e-10, "Validation quantile coverage mismatch")
            diagnostics.append(dict(dataset=dataset, model=model, loss=loss, scale_factor=factor,
                        calibration_seeds=len(SELECTION_SEEDS), validation_endpoints=len(values),
                        validation_coverage_before=np.mean([(err <= Z_95*sd).mean() for err, sd in pairs]),
                        validation_coverage_after=fitted_coverage,
                        validation_width_before=np.mean([2*Z_95*sd.mean() for _, sd in pairs]),
                        validation_width_after=np.mean([2*Z_95*np.maximum(sd, SIGMA_FLOOR).mean()*factor
                                                        for _, sd in pairs]),
                        zero_or_tiny_sd_count=sum(int((sd < SIGMA_FLOOR).sum()) for _, sd in pairs)))
    require(len(scales) == 18 and len(records) == 180, "Incomplete calibration")
    return scales, pd.DataFrame(records), pd.DataFrame(diagnostics), provenance


def distribution(draws, method, scale=1.0):
    mu, sd = draws.mean(0), draws.std(0)
    require(method in ALL_METHODS, "Unknown probability method")
    if method == CALIBRATED:
        require(np.isfinite(scale) and scale > 0, "Invalid scale")
        sd = np.maximum(sd, SIGMA_FLOOR)*scale
    if method != "empirical":
        z = (mu-T) / np.where(sd > 0, sd, 1)
        p = np.where(sd > 0, ndtr(-z), (mu <= T).astype(float))
        excess = np.where(sd > 0, sd*np.exp(-z*z/2)/np.sqrt(2*np.pi) + (mu-T)*ndtr(z),
                          np.maximum(mu-T, 0))
    else:
        p = (draws <= T).mean(0)
        excess = np.maximum(draws-T, 0).mean(0)
    excess = np.maximum(excess, 0)
    return dict(mu=mu, sd=sd, p=p, excess=excess,
                ua=p >= ALPHA, ec=CP+CL*excess <= CF*p)


def realized(y, action):
    return CI + np.where(action, CP+CL*np.maximum(y-T, 0), CF*(y <= T))


def bounds(draws, d, method, level):
    if method != "empirical":
        z = {0.80: 1.282, 0.90: 1.645, 0.95: Z_95}.get(level, ndtri((1+level)/2))
        return d["mu"]-z*d["sd"], d["mu"]+z*d["sd"]
    return np.quantile(draws, [(1-level)/2, (1+level)/2], axis=0)


def interval_values(y, lo, hi, level):
    width = hi-lo
    score = width + 2/(1-level)*(np.maximum(lo-y, 0)+np.maximum(y-hi, 0))
    return (y >= lo) & (y <= hi), width, score


def crps(y, draws, d, method):
    if method == "empirical":
        x = np.sort(draws, axis=0)
        k = len(x)
        weights = 2*np.arange(1, k+1)-k-1
        return np.maximum(np.abs(x-y).mean(0) - (weights[:, None]*x).sum(0)/k**2, 0)
    mu, sd = d["mu"], d["sd"]
    z = (y-mu)/np.where(sd > 0, sd, 1)
    phi = np.exp(-z*z/2)/np.sqrt(2*np.pi)
    score = sd*(z*(2*ndtr(z)-1)+2*phi-1/np.sqrt(np.pi))
    return np.where(sd > 0, np.maximum(score, 0), np.abs(y-mu))


def reliability(y, p):
    target = y <= T
    bins = np.minimum((p*10).astype(int), 9)
    rows = []
    for i in range(10):
        mask = bins == i
        rows.append(dict(bin=i, count=int(mask.sum()), probability_sum=p[mask].sum(),
                         event_sum=int(target[mask].sum())))
    ece = sum(abs(r["probability_sum"]-r["event_sum"]) for r in rows)/len(y)
    return ece, rows


def evaluate(y, draws, method, scale=1.0):
    d = distribution(draws, method, scale)
    p = d["p"]
    ece, rel = reliability(y, p)
    mu, sd = d["mu"], d["sd"]
    target = (y <= T).astype(float)
    pc = np.clip(p, 1e-6, 1-1e-6)
    interval_rows, cells = [], {}
    for level in LEVELS:
        lo, hi = bounds(draws, d, method, level)
        covered, width, score = interval_values(y, lo, hi, level)
        interval_rows.append(dict(level=level, coverage=covered.mean(),
                                  width=width.mean(), interval_score=score.mean()))
        if level == .95:
            cells["coverage_95"], cells["width_95"], cells["interval_score_95"] = covered, width, score
    cells.update(crps=crps(y, draws, d, method), brier=(p-target)**2,
                 log_loss=-(target*np.log(pc)+(1-target)*np.log1p(-pc)),
                 ua_cost_per_100=100*realized(y, d["ua"]),
                 ec_cost_per_100=100*realized(y, d["ec"]))
    error = np.abs(mu-y)
    corr = np.corrcoef(error, sd)[0, 1] if np.std(error) > 0 and np.std(sd) > 0 else np.nan
    stats = {name: np.mean(value) for name, value in cells.items()}
    stats.update(rmse=np.sqrt(np.mean((mu-y)**2)), mae=error.mean(),
                 mean_std=sd.mean(), error_uncertainty_corr=corr, ece=ece,
                 coverage_mae=np.mean([abs(r["coverage"]-r["level"]) for r in interval_rows]),
                 ua_action_rate=d["ua"].mean(), ec_action_rate=d["ec"].mean(),
                 ua_false_negative=np.sum(~d["ua"] & (target == 1)),
                 ua_false_positive=np.sum(d["ua"] & (target == 0)),
                 ec_false_negative=np.sum(~d["ec"] & (target == 1)),
                 ec_false_positive=np.sum(d["ec"] & (target == 0)),
                 gaussian_negative_mass=np.where(sd > 0, ndtr(-mu/np.where(sd > 0, sd, 1)), 0).mean()
                     if method != "empirical" else 0.,
                 mc_zero_mass=(draws == 0).mean())
    return d, stats, cells, interval_rows, rel


def compare_mc(y, candidate, reference, method):
    a, b = distribution(candidate, method), distribution(reference, method)
    lo_a, hi_a = bounds(candidate, a, method, .95)
    lo_b, hi_b = bounds(reference, b, method, .95)
    return dict(coverage_95=np.mean((y >= lo_a) & (y <= hi_a)),
                width_95=np.mean(hi_a-lo_a),
                brier=np.mean((a["p"]-(y <= T))**2),
                ua_cost_per_100=100*realized(y, a["ua"]).mean(),
                ec_cost_per_100=100*realized(y, a["ec"]).mean(),
                lower_95_mae=np.abs(lo_a-lo_b).mean(), upper_95_mae=np.abs(hi_a-hi_b).mean(),
                mean_rul_mae=np.abs(a["mu"]-b["mu"]).mean(),
                std_mae=np.abs(a["sd"]-b["sd"]).mean(),
                probability_mae=np.abs(a["p"]-b["p"]).mean(),
                excess_mae=np.abs(a["excess"]-b["excess"]).mean(),
                ua_switch_rate=np.mean(a["ua"] != b["ua"]),
                ec_switch_rate=np.mean(a["ec"] != b["ec"]),
                ua_cost_delta=100*np.mean(realized(y, a["ua"])-realized(y, b["ua"])),
                ec_cost_delta=100*np.mean(realized(y, a["ec"])-realized(y, b["ec"])),
                ua_abs_cost_delta=abs(100*np.mean(realized(y, a["ua"])-realized(y, b["ua"]))),
                ec_abs_cost_delta=abs(100*np.mean(realized(y, a["ec"])-realized(y, b["ec"]))))


def inference_setup(root, plans):
    import torch
    import src.config as config
    from src.data_loader import load_test_data, load_rul_data
    from src.experiment_runner import frame_hash
    require(config.OUTPUT_DIR.resolve() == root, "The outputs directory differs from src.config.OUTPUT_DIR")
    src = Path(config.__file__).parent
    for dataset, plan in plans.items():
        for name in ("model.py", "evaluate.py", "windowing.py", "dataset.py", "preprocessing.py",
                     "data_loader.py", "experiment_runner.py", "train.py"):
            require(sha(src / name) == plan["source_hashes"][name],
                    f"{dataset} source changed: {name}. Restore the revised source used in training.")
    raw = {}
    for dataset in DATASETS:
        test, rul = load_test_data(dataset), load_rul_data(dataset)
        raw[dataset] = (test, rul)
        if dataset == "FD004":
            for name, digest in plans[dataset]["audit"]["raw_hashes"].items():
                require(sha(config.RAW_DATA_DIR / name) == digest, "FD004 raw data mismatch")
    versions = dict(torch=str(torch.__version__), device="cuda" if torch.cuda.is_available() else "cpu")
    hashes = {dataset: [frame_hash(test), frame_hash(rul)] for dataset, (test, rul) in raw.items()}
    return raw, versions, hashes


def fresh_draws(run, raw, cache, plan_id):
    tag, cfg, p = run["tag"], run["cfg"], run["p"]
    cache = cache / (run["run_id"] + ".npz")
    meta_path = cache.with_suffix(".json")
    n_fresh = max(MC_GRID)+MC_REFERENCE
    expected = dict(plan_id=plan_id, run_id=run["run_id"], source_manifest=run["manifest_sha"],
                    seed=tag["seed"]+FRESH_SEED_OFFSET, n_draws=n_fresh)
    if cache.exists() and meta_path.exists():
        meta = read(meta_path)
        require(all(meta[k] == v for k, v in expected.items())
                and meta["sha256"] == sha(cache), "Cached MC data mismatch")
        with np.load(cache, allow_pickle=False) as z:
            draws = z["draws"]
            np.testing.assert_array_equal(z["unit_id"], p.unit_id)
        elapsed = meta["elapsed_seconds"]
    else:
        import torch
        from torch.utils.data import DataLoader
        from src.dataset import SequenceDataset
        from src.model import get_model
        from src.evaluate import predict, predict_with_uncertainty
        from src.experiment_runner import set_seed, frame_hash
        from src.windowing import create_test_windows
        from src.preprocessing import filter_selected_sensors
        test, rul = raw[tag["dataset"]]
        if "test_data_hash" in cfg:
            require(frame_hash(test) == cfg["test_data_hash"] and frame_hash(rul) == cfg["test_rul_hash"],
                    "Test data changed")
        with (run["folder"] / "scaler.pkl").open("rb") as f:
            scaler = pickle.load(f)
        np.testing.assert_allclose(scaler.mean_, cfg["scaler_mean"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(scaler.scale_, cfg["scaler_scale"], rtol=0, atol=1e-12)
        features = cfg["feature_columns"]
        selected = [f for f in features if f.startswith("sensor_")]
        filtered = filter_selected_sensors(test, selected, include_op_settings=cfg["include_op_settings"])
        X, y, metadata = create_test_windows(filtered, rul, features, scaler=scaler,
                                             window_size=cfg["window_size"], return_metadata=True)
        for col in ENDPOINTS[:-1]:
            np.testing.assert_array_equal([x[col] for x in metadata], p[col])
        np.testing.assert_array_equal(y, p.y_true)
        model = get_model(tag["model"], input_size=len(features),
                          **{k: cfg[k] for k in ("hidden_size", "num_layers", "dropout",
                                                "conv_channels", "kernel_size")})
        ckpt = torch.load(run["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        loader = DataLoader(SequenceDataset(X, y), batch_size=cfg["batch_size"], shuffle=False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        set_seed(tag["seed"])
        pred = predict(model, loader)
        np.testing.assert_allclose(pred, p.y_pred_det, rtol=2e-5, atol=2e-3,
                                   err_msg="Deterministic checkpoint replay changed")
        set_seed(expected["seed"])
        start = time.perf_counter()
        _, _, draws = predict_with_uncertainty(model, loader, n_iter=n_fresh)
        elapsed = time.perf_counter()-start
        draws = np.asarray(draws, dtype=float)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, draws=draws, unit_id=p.unit_id.to_numpy())
        tmp.replace(cache)
        write_json(meta_path, dict(expected, sha256=sha(cache), elapsed_seconds=elapsed))
    require(draws.shape == (n_fresh, len(p)) and np.isfinite(draws).all() and (draws >= 0).all(),
            "Invalid fresh MC draws")
    return draws, elapsed


def summary(df, groups):
    values = [c for c in df.select_dtypes(include="number").columns if c not in groups+["seed"]]
    return df.groupby(groups, sort=False)[values].agg(["mean", "std"]).pipe(
        lambda x: x.set_axis(["_".join(c) for c in x.columns], axis=1)).reset_index()


def bootstrap_contrasts(cells):
    rows = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for dataset, (_, n) in DATASETS.items():
        sw = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1/len(SEEDS)), BOOTSTRAP)/len(SEEDS)
        ew = rng.multinomial(n, np.full(n, 1/n), BOOTSTRAP)/n
        sources = sorted({k[3] for k in cells if k[0] == dataset})
        for model, loss, source in itertools.product(MODELS, LOSSES, sources):
            a = np.stack([cells[dataset, model, loss, source, seed, "gaussian"] for seed in SEEDS])
            alternatives = ("empirical", CALIBRATED) if source == "saved50" else ("empirical",)
            for alt in alternatives:
                b = np.stack([cells[dataset, model, loss, source, seed, alt] for seed in SEEDS])
                delta = b-a
                seed_boot = sw @ delta.mean(1)
                engine_boot = ew @ delta.mean(0)
                crossed = np.empty((BOOTSTRAP, len(METRICS)))
                for start in range(0, BOOTSTRAP, 250):
                    end = min(start+250, BOOTSTRAP)
                    crossed[start:end] = np.einsum("bs,bn,snm->bm", sw[start:end], ew[start:end],
                                                  delta, optimize=True)
                for k, metric in enumerate(METRICS):
                    seed_delta = delta[:, :, k].mean(1)
                    direction = "signed_coverage_difference" if metric == "coverage_95" else "negative_favors_alternative"
                    row = dict(dataset=dataset, model=model, loss=loss, source=source, alternative=alt,
                               metric=metric, gaussian_mean=a[:, :, k].mean(), alternative_mean=b[:, :, k].mean(),
                               delta_alternative_minus_gaussian=delta[:, :, k].mean(), interpretation=direction,
                               negative_seed_rate=(seed_delta < -1e-10).mean(),
                               tie_seed_rate=(np.abs(seed_delta) <= 1e-10).mean(),
                               positive_seed_rate=(seed_delta > 1e-10).mean())
                    for name, samples in (("seed", seed_boot), ("engine", engine_boot), ("crossed", crossed)):
                        row[name+"_ci_low"], row[name+"_ci_high"] = np.quantile(samples[:, k], [.025, .975])
                    rows.append(row)
    return pd.DataFrame(rows)


def make_figures(folder, calibration, rel, conv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"gaussian": "#2777b6", "empirical": "#c55a34", CALIBRATED: "#008878"}
    for dataset in DATASETS:
        for source in calibration.source.unique():
            methods = ALL_METHODS if source == "saved50" else METHODS
            fig, axes = plt.subplots(3, 3, figsize=(10, 9), sharex=True, sharey=True)
            for ax, (model, loss) in zip(axes.flat, itertools.product(MODELS, LOSSES)):
                sub = calibration[(calibration.dataset == dataset) & (calibration.model == model)
                                  & (calibration.loss == loss) & (calibration.source == source)]
                ax.plot([0, 1], [0, 1], "--", color=".65", linewidth=1)
                for method in methods:
                    g = sub[sub.method == method].sort_values("level")
                    ax.plot(g.level, g.coverage_mean, "o-", ms=3, color=colors[method], label=method.replace("_", " ").title())
                ax.set_title(f"{LABELS[model]} / {LABELS[loss]}", fontsize=10)
                ax.set(xlim=(0, 1), ylim=(0, 1))
                ax.grid(alpha=.16)
            axes[0, 0].legend(frameon=False, fontsize=8)
            fig.supxlabel("Nominal coverage")
            fig.supylabel("Observed coverage")
            save_figure(fig, folder / f"coverage_{dataset}_{source}")
            plt.close(fig)
            fig, axes = plt.subplots(3, 3, figsize=(10, 9), sharex=True, sharey=True)
            for ax, (model, loss) in zip(axes.flat, itertools.product(MODELS, LOSSES)):
                sub = rel[(rel.dataset == dataset) & (rel.model == model)
                          & (rel.loss == loss) & (rel.source == source)]
                ax.plot([0, 1], [0, 1], "--", color=".65", linewidth=1)
                for method in methods:
                    g = sub[(sub.method == method) & (sub["count"] > 0)].sort_values("bin")
                    ax.plot(g.mean_probability, g.event_frequency, "o-", ms=3, color=colors[method], label=method.replace("_", " ").title())
                ax.set_title(f"{LABELS[model]} / {LABELS[loss]}", fontsize=10)
                ax.set(xlim=(0, 1), ylim=(0, 1))
                ax.grid(alpha=.16)
            axes[0, 0].legend(frameon=False, fontsize=8)
            fig.supxlabel("Predicted probability of RUL ≤ 30")
            fig.supylabel("Observed event frequency")
            save_figure(fig, folder / f"reliability_{dataset}_{source}")
            plt.close(fig)

        if not conv.empty:
            metrics = ("probability_mae", "ua_switch_rate", "ec_switch_rate")
            fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True)
            sub = conv[(conv.dataset == dataset) & (conv.source == "fresh_prefix")]
            for ax, metric in zip(axes, metrics):
                for method in METHODS:
                    g = sub[sub.method == method].groupby("mc_samples")[metric].mean()
                    ax.plot(g.index, 100*g, "o-", color=colors[method], label=method.replace("_", " ").title())
                ax.axvline(50, color=".5", linestyle="--", linewidth=1)
                ax.set_xlabel("MC samples")
                ax.set_ylabel({"probability_mae": "Probability MAE (pp)",
                               "ua_switch_rate": "UA switching (%)",
                               "ec_switch_rate": "EC switching (%)"}[metric])
                ax.grid(alpha=.2)
            axes[0].legend(frameon=False, fontsize=8)
            save_figure(fig, folder / f"convergence_{dataset}")
            plt.close(fig)


def calibration_cost_figure(folder, contrasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = contrasts[contrasts.alternative.eq(CALIBRATED)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    keys = list(itertools.product(MODELS, LOSSES))
    labels = [f"{LABELS[m]} / {LABELS[l]}" for m, l in keys]
    colors = {"mse": "#2777b6", "huber": "#c55a34", "weighted_mse": "#008878"}
    for i, dataset in enumerate(DATASETS):
        for j, metric in enumerate(("ua_cost_per_100", "ec_cost_per_100")):
            ax = axes[i, j]
            g = sub[sub.dataset.eq(dataset) & sub.metric.eq(metric)].set_index(["model", "loss"])
            for k, key in enumerate(keys):
                row = g.loc[key]
                estimate = row.delta_alternative_minus_gaussian
                ax.hlines(k, row.crossed_ci_low, row.crossed_ci_high, color=colors[key[1]], linewidth=1.6)
                ax.plot(estimate, k, "o", color=colors[key[1]], ms=4)
            ax.axvline(0, color=".5", linestyle="--", linewidth=1)
            ax.set_title(f"{dataset} / {'UA' if j == 0 else 'EC'}")
            ax.set_yticks(range(len(keys)), labels)
            ax.set_xlabel("Scaled − original cost / 100 engines")
            ax.grid(axis="x", alpha=.2)
    axes[0, 0].invert_yaxis()
    save_figure(fig, folder / "calibration_cost_effects")
    plt.close(fig)


def save_figure(fig, path):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("."+ext), dpi=300, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path(__file__).resolve().parent/"outputs")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validate-only", action="store_true")
    modes.add_argument("--smoke-test", action="store_true", help="Replay one checkpoint per dataset and cache its MC draws.")
    modes.add_argument("--saved-only", action="store_true", help="Analyze original 50 draws only; no inference.")
    args = parser.parse_args()
    root = args.outputs.resolve()
    print("STAGE 09 | Checking Stage 04 and Stage 08", flush=True)
    frame, plans, provenance = validate_protocol(root)
    references, audited = {}, []
    for row in frame.itertuples(index=False):
        audited.append(load_run(root, row, references))
    print(f"PASS | {len(audited)} test runs; 18,000 FD001 and 44,640 FD004 engine records", flush=True)
    scales, calibration_sources, calibration_factors, calibration_provenance = fit_scales(root, audited)
    print("PASS | 180 validation runs; 18 frozen sigma factors (10 selection seeds per dataset)", flush=True)
    if args.validate_only:
        inference_setup(root, plans)
        print("PASS | original MC draws, endpoints, checkpoints, policy replay and inference sources")
        return

    stage = STAGE+("_saved_only" if args.saved_only else "")
    out, tables, figures = (root / name / stage for name in ("results", "tables", "figures"))
    for folder in (out, tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    raw, runtime, raw_hashes = ({}, {}, {}) if args.saved_only else inference_setup(root, plans)
    plan = dict(stage=stage, source_stages=provenance, source_runs={r["run_id"]: r["manifest_sha"] for r in audited},
                seeds=SEEDS, calibration_seeds=SELECTION_SEEDS, models=MODELS, losses=LOSSES, wmse=WMSE_CONFIGURATIONS,
                calibration_sources=calibration_provenance,
                validation_manifest_hashes=dict(zip(calibration_sources.run_id, calibration_sources.manifest_sha256)),
                calibration_scale_factors={"|".join(k): v for k, v in scales.items()},
                sigma_floor=SIGMA_FLOOR, calibration_nominal_coverage=.95,
                saved_draws=MC_SAVED, fresh_grid=MC_GRID, independent_reference=MC_REFERENCE,
                saved_only=args.saved_only, fresh_seed_offset=FRESH_SEED_OFFSET, coverage_levels=LEVELS,
                threshold=T, alpha=ALPHA, near_threshold_cycles=NEAR_THRESHOLD, costs=[CP, CF, CI, CL], bootstrap=BOOTSTRAP,
                bootstrap_seed=BOOTSTRAP_SEED, nominal_target="uncapped official RUL",
                interpretation="Original 50 retained; fresh prefixes share draws, reference uses disjoint draws. "
                "Reference is finite, not ground truth. Gaussian and empirical use identical draws. "
                "Sigma scaling fits only first 10 validation seeds and applies to saved50; validation data also used in development. No official test fitting; no formal conformal guarantee. Crossed intervals are paired, pointwise and conditional on fixed scales. Conditional coverage by observed RUL is descriptive, not a nominal calibration test. Event log loss clips probabilities at 1e-6. Gaussian is untruncated, as in earlier stages.",
                script_sha256=sha(Path(__file__)), runtime=runtime, data_hashes=raw_hashes,
                versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__))
    plan = json.loads(json.dumps(plan))
    plan_path = out / "experiment_plan.json"
    if plan_path.exists():
        require(read(plan_path) == plan, "Stage 09 protocol changed. Archive this stage before changing settings.")
    else:
        write_json(plan_path, plan)
    plan_id = sha(plan_path)
    if args.smoke_test:
        for dataset in DATASETS:
            run = next(r for r in audited if r["tag"]["dataset"] == dataset)
            fresh, elapsed = fresh_draws(run, raw, out / "mc_cache", plan_id)
            print(f"PASS | {dataset}: {fresh.shape[0]} fresh draws, {elapsed:.2f} s")
        print("Smoke test completed. Run without flags to continue.")
        return
    (out / "stage_complete.json").unlink(missing_ok=True)
    start = time.monotonic()
    seed_rows, intervals, reliabilities, convergence, detail, timings = [], [], [], [], [], []
    cells, paired_methods, strata, calibration_switches = {}, [], [], []
    for i, run in enumerate(audited, 1):
        tag, y = run["tag"], run["p"].y_true.to_numpy(float)
        print(f"[{i}/{len(audited)}] {tag['dataset']} | {tag['model']} | {tag['loss']} | Seed={tag['seed']}", flush=True)
        sources = {"saved50": run["draws"]}
        if not args.saved_only:
            fresh, elapsed = fresh_draws(run, raw, out / "mc_cache", plan_id)
            reference = fresh[max(MC_GRID):]
            sources["reference500"] = reference
            timings.append(dict(tag, fresh_draws=len(fresh), inference_seconds=elapsed))
            for method in METHODS:
                for k in MC_GRID:
                    convergence.append(dict(tag, source="fresh_prefix", method=method, mc_samples=k,
                                            **compare_mc(y, fresh[:k], reference, method)))
                convergence.append(dict(tag, source="saved50", method=method, mc_samples=50,
                                        **compare_mc(y, run["draws"], reference, method)))
        for source, draws in sources.items():
            g, e = (distribution(draws, method) for method in METHODS)
            paired_methods.append(dict(tag, source=source, mc_samples=len(draws),
                probability_mae=np.abs(g["p"]-e["p"]).mean(),
                excess_mae=np.abs(g["excess"]-e["excess"]).mean(),
                ua_switch_rate=np.mean(g["ua"] != e["ua"]),
                ec_switch_rate=np.mean(g["ec"] != e["ec"])))
            methods = ALL_METHODS if source == "saved50" else METHODS
            for method in methods:
                scale = scales[tuple(tag[k] for k in GROUP)] if method == CALIBRATED else 1.
                prefix = dict(tag, source=source, method=method, mc_samples=len(draws))
                d, stats, c, cal, rel = evaluate(y, draws, method, scale)
                seed_rows.append(dict(prefix, sigma_scale=scale, **stats))
                if method == CALIBRATED:
                    calibration_switches.append(dict(tag, sigma_scale=scale,
                        probability_mae=np.abs(g["p"]-d["p"]).mean(),
                        ua_switch_rate=np.mean(g["ua"] != d["ua"]),
                        ec_switch_rate=np.mean(g["ec"] != d["ec"]),
                        ua_cost_change=100*np.mean(realized(y,d["ua"])-realized(y,g["ua"])),
                        ec_cost_change=100*np.mean(realized(y,d["ec"])-realized(y,g["ec"]))))
                for label, mask in (("critical_rul", y <= T), ("noncritical_rul", y > T),
                                    ("within_training_cap", y <= 150), ("above_training_cap", y > 150),
                                    ("near_true_threshold", np.abs(y-T) <= NEAR_THRESHOLD),
                                    ("near_predicted_threshold", np.abs(d["mu"]-T) <= NEAR_THRESHOLD)):
                    if mask.any():
                        strata.append(dict(prefix, stratum=label, n_engines=int(mask.sum()),
                                           coverage_95=c["coverage_95"][mask].mean(),
                                           width_95=c["width_95"][mask].mean(),
                                           brier=c["brier"][mask].mean(),
                                           probability_mean=d["p"][mask].mean(),
                                           event_frequency=(y[mask] <= T).mean(),
                                           mae=np.abs(d["mu"][mask]-y[mask]).mean(),
                                           mean_std=d["sd"][mask].mean(),
                                           ua_cost_per_100=c["ua_cost_per_100"][mask].mean(),
                                           ec_cost_per_100=c["ec_cost_per_100"][mask].mean()))
                intervals.extend(dict(prefix, **r) for r in cal)
                reliabilities.extend(dict(prefix, **r) for r in rel)
                detail.append(pd.DataFrame(dict(prefix, unit_id=run["p"].unit_id.to_numpy(), y_true=y,
                                   y_pred_mean=d["mu"], y_pred_std=d["sd"], p=d["p"],
                                   ua_action=d["ua"], ec_action=d["ec"], **c)))
                cells[tuple(tag[k] for k in GROUP)+(source, tag["seed"], method)] = np.column_stack(
                    [c[m] for m in METRICS])

    seeds, cal, rel = map(pd.DataFrame, (seed_rows, intervals, reliabilities))
    conv = pd.DataFrame(convergence)
    conditional = pd.DataFrame(strata)
    # Per-seed conditional summaries may have different subgroup sizes.
    # Keep the original counts for interpretation.
    conditional_keys = GROUP+["source", "method", "mc_samples", "stratum"]
    conditional_summary = summary(conditional, conditional_keys).merge(
        conditional.groupby(conditional_keys).size().rename("n_seeds").reset_index(),
        on=conditional_keys, validate="one_to_one")
    group = GROUP+["source", "method", "mc_samples"]
    summary_table = summary(seeds, group)
    cal_summary = summary(cal, group+["level"])
    rel_summary = rel.groupby(group+["bin"], sort=False)[["count", "probability_sum", "event_sum"]].sum().reset_index()
    rel_summary["mean_probability"] = rel_summary.probability_sum / rel_summary["count"].replace(0, np.nan)
    rel_summary["event_frequency"] = rel_summary.event_sum / rel_summary["count"].replace(0, np.nan)
    contrasts = bootstrap_contrasts(cells)
    expected_groups = 54 if args.saved_only else 90
    require(len(summary_table) == expected_groups and len(seeds) == expected_groups*20,
            "Incomplete uncertainty analysis")
    saved = seeds[seeds.source.eq("saved50")].copy()
    saved["seed_cohort"] = np.where(saved.seed.isin(SELECTION_SEEDS), "selection10", "additional10")
    cohort_summary = summary(saved, group+["seed_cohort"])
    expect_calibration = len(DATASETS)*len(MODELS)*len(LOSSES)*len(SEEDS)
    require(len(calibration_switches) == expect_calibration, "Incomplete scaled comparison")
    frames = {"seed_metrics": seeds, "engine_metrics": pd.concat(detail, ignore_index=True),
              "coverage_by_seed": cal, "coverage_summary": cal_summary,
              "reliability_bins_by_seed": rel, "reliability_summary": rel_summary,
              "gaussian_empirical_contrasts": contrasts[contrasts.alternative.eq("empirical")],
              "sigma_scaling_contrasts": contrasts[contrasts.alternative.eq(CALIBRATED)],
              "validation_sources": calibration_sources, "scale_factors": calibration_factors,
              "sigma_scaling_switches": pd.DataFrame(calibration_switches),
              "sigma_scaling_switch_summary": summary(pd.DataFrame(calibration_switches), GROUP),
              "seed_cohort_summary": cohort_summary,
              "distribution_disagreement": pd.DataFrame(paired_methods),
              "conditional_diagnostics": conditional, "conditional_summary": conditional_summary}
    if not conv.empty:
        frames.update(convergence_by_seed=conv, convergence_summary=summary(conv, group),
                      inference_timing=pd.DataFrame(timings))
    for name, df in frames.items():
        write_csv(out / (name+".csv"), df)
    write_csv(tables / "uncertainty_summary.csv", summary_table)
    write_csv(tables / "scale_factors.csv", calibration_factors)
    write_csv(tables / "sigma_scaling_contrasts.csv", frames["sigma_scaling_contrasts"])
    write_csv(tables / "seed_cohort_summary.csv", cohort_summary)
    comparison = summary_table[summary_table.source.eq("saved50")].copy()
    write_csv(tables / "calibration_economic_comparison.csv", comparison[GROUP+["method",
              "coverage_95_mean", "coverage_95_std", "width_95_mean", "interval_score_95_mean",
              "crps_mean", "brier_mean", "ece_mean", "ua_cost_per_100_mean", "ec_cost_per_100_mean"]])

    write_csv(tables / "near_threshold_summary.csv",
              conditional_summary[conditional_summary.stratum.str.startswith("near_")])
    if not conv.empty:
        write_csv(tables / "mc_convergence_summary.csv", frames["convergence_summary"])
    make_figures(figures, cal_summary, rel_summary, conv)
    calibration_cost_figure(figures, contrasts)
    files = {p.relative_to(root).as_posix(): sha(p) for folder in (out, tables, figures)
             for p in folder.iterdir() if p.is_file() and p.name != "stage_complete.json"}
    if not args.saved_only:
        files.update({p.relative_to(root).as_posix(): sha(p) for p in (out / "mc_cache").glob("*.json")})
    write_json(out / "stage_complete.json", dict(stage=stage, status="completed",
               test_runs=len(audited), datasets=list(DATASETS), seeds=SEEDS,
               validation_runs=len(calibration_sources), calibration_seeds=SELECTION_SEEDS,
               scale_factors=len(calibration_factors), calibration_fitted_on_test=False,
               original_mc_samples=50, convergence_completed=not args.saved_only,
               reference_samples=None if args.saved_only else MC_REFERENCE,
               fresh_samples_per_run=0 if args.saved_only else max(MC_GRID)+MC_REFERENCE,
               bootstrap=BOOTSTRAP, plan_sha256=plan_id, files=files,
               elapsed_seconds=time.monotonic()-start))
    columns = GROUP+["method", "coverage_95_mean", "width_95_mean", "crps_mean", "brier_mean", "ece_mean"]
    print(summary_table[summary_table.source.eq("saved50")][columns].round(4).to_string(index=False))
    print("\nWMSE calibration and realized cost (per 100 engines):")
    cols = GROUP+["method", "coverage_95_mean", "width_95_mean", "ua_cost_per_100_mean", "ec_cost_per_100_mean"]
    print(comparison[comparison.loss.eq("weighted_mse")][cols].round(4).to_string(index=False))
    if not conv.empty:
        print("\n50-sample convergence against independent 500-draw reference:")
        print(conv[conv.mc_samples.eq(50)].groupby(["dataset", "source", "method"])[
              ["probability_mae", "ua_switch_rate", "ec_switch_rate"]].mean().round(4).to_string())
    print("STAGE 09: COMPLETED", out, tables, figures, sep="\n")


if __name__ == "__main__":
    main()
