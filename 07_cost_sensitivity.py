import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
import scipy

SOURCE = "06_policy_comparison"
STAGE = "07_cost_sensitivity"
MODELS = ("cnn_lstm", "gru", "lstm")
LABEL = ("CNN-LSTM", "GRU", "LSTM")
LOSSES = ("mse", "huber", "weighted_mse")
METHODS = ("gaussian", "empirical")
BASE = (25.0, 100.0, 1.0, 0.5)
NAMES = ("cp", "cf", "ci", "cl")
OAT = ((10, 25, 50, 75), (50, 100, 125, 200, 400, 500), (0, 1, 2, 5), (0, 0.25, 0.5, 1, 2))
RC = (2, 4, 5, 8, 10, 15, 16, 20)
RL = (0, 0.005, 0.01, 0.02, 0.04, 0.08)
REF = ("reactive", "preventive_oracle", "predictive_point_estimate")
UA, CR, EC, TUNED = ("predictive_uncertainty_aware", "cost_ratio_threshold",
                      "expected_cost_optimal", "validation_threshold")
RISK = {"risk_0.5":0.5, "risk_1.5":1.5, "risk_2":2.0}
POLICIES = list(REF) + [p + s for s in ("", "_empirical")
                       for p in (UA, CR, EC, *RISK, TUNED)]
INDEX = ["model", "loss", "seed", "unit_id"]
T = 30
ALPHA = 0.8
GRID = np.arange(1, 101) / 100
VALIDATION_SEEDS = [1, 7, 13, 21, 42, 55, 67, 77, 88, 99]
NEW_SEEDS = [3, 11, 19, 29, 37, 47, 59, 71, 83, 97]
PRIMARY_SEEDS = VALIDATION_SEEDS + NEW_SEEDS
WMSE_CONFIGURATIONS = {"cnn_lstm": (30, 7), "gru": (25, 10), "lstm": (25, 8)}
BOOTSTRAP_METHODS = ("seed", "engine", "crossed")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda:f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def scenarios():
    """Build unique cost scenarios, with baseline first."""
    labels = {}

    def add(v, tag):
        labels.setdefault(tuple(map(float, v)), []).append(tag)

    add(BASE, "baseline")
    for i, grid in enumerate(OAT):
        for value in grid:
            c = list(BASE)
            c[i] = value
            add(c, "OAT_" + NAMES[i])
    for rc, rl in itertools.product(RC, RL):
        add((25, 25 * rc, 1, 25 * rl), "grid")
    for name, cf, cl in [("S1_original", 100, 0.5), ("S2_ratio_5", 125, 0.5),
                       ("S3_Zhuang_scale", 125, 0.25), ("S4_low", 50, 0.5),
                       ("S5_high", 250, 0.5), ("S6_severe", 500, 0.5),
                       ("S7_no_lost_life", 100, 0), ("S8_high_lost_life", 100, 2)]:
        add((25, cf, 1, cl), name)
    add((25, 100, 0, 0.5), "no_inspection")
    add((25, 100, 0, 0), "neither")
    for cf, cl in itertools.product((75, 100, 250, 500), (0.25, 0.5, 1)):
        add((25, cf, 1, cl), "legacy_grid")
    add((25, 125, 1, 0.25), "literature_zhuang")
    add((25, 125, 1, 0.5), "literature_de_pater_ratio")
    add((25, 50, 1, 0.5), "literature_lee_mitici_ratio")
    add((25, 30, 1, 0.5), "literature_kamariotis_lower")
    add((25, 1250, 1, 0.5), "literature_kamariotis_upper")
    frame = pd.DataFrame([dict(scenario=f"C{i:02}", cp=a, cf=b, ci=c, cl=d,
                            rc=b / a, rl=d / a, tags="|".join(tags), grid="grid" in tags)
                        for i, ((a, b, c, d), tags) in enumerate(labels.items())])
    check(len(frame) == 60 and frame.grid.sum() == 48
          and not frame.duplicated(list(NAMES)).any(), "Scenario plan")
    return frame


def load(root):
    src = root / "results" / SOURCE
    marker = src / "stage_complete.json"
    meta = json.loads(marker.read_text(encoding="utf-8-sig"))
    for k, v in dict(stage=SOURCE, status="completed", dataset="FD001", primary_cap=150,
                    runs=180, n_engines=100, threshold=T, alpha=0.8, engine_policy_records=306000,
                    policy_evaluations=3060, validation_runs=90,
                    costs=dict(preventive=25, failure=100, inspection=1, lost_life=0.5)).items():
        check(meta.get(k) == v, "Unexpected Stage 06 field: " + k)
    seeds = meta["seeds"]
    check(seeds == PRIMARY_SEEDS and set(meta["policies"]) == set(POLICIES),
          "Need the full 20-seed Stage 06 with P10")

    def read(name):
        path = src / (name + ".csv")
        check(digest(path) == meta["files"][path.relative_to(root).as_posix()],
              "Hash mismatch: " + str(path))
        if name == "engine_policy_metrics":
            return pd.read_csv(
                path,
                converters={"probability": lambda v: float(v) if v else np.nan},
            )
        return pd.read_csv(path)

    for stage, key in (("04_final_validation", "stage04_sha256"),
                       ("05_statistical_analysis", "stage05_sha256")):
        check(digest(root / "results" / stage / "stage_complete.json") == meta[key],
              "Upstream stage marker mismatch: " + stage)
    data = read("engine_policy_metrics")
    runs = read("policy_metrics")
    tuned = read("selected_thresholds").set_index(["model", "loss", "method"])
    check(len(tuned) == 18 and tuned.index.is_unique and tuned.alpha.between(0, 1).all()
          and tuned.selected.eq(True).all(), "P10 settings")
    index = pd.MultiIndex.from_product([MODELS, LOSSES, seeds, range(1, 101)], names=INDEX)
    check(len(data) == 306000 and len(runs) == 3060 and set(data.policy) == set(POLICIES),
          "Wrong record count or policy set")
    runs = runs.set_index(["policy"] + INDEX[:3])
    check(runs.index.is_unique, "Duplicate run keys")
    out = {}
    for name, g in data.groupby("policy"):
        check(len(g) == len(index) and not g.duplicated(INDEX).any(), "Unpaired data " + name)
        g = g.set_index(INDEX).reindex(index)
        fields = ["y_true", "mean_rul", "cycle", "decision", "total_cost", "actual_risk"]
        method = "shared" if name in REF else ("empirical" if name.endswith("_empirical") else "gaussian")
        check(g.method.eq(method).all(), "Wrong method " + name)
        if name not in REF:
            fields += ["probability", "excess"]
            check(g.probability.between(0, 1).all() and (g.excess >= 0).all(), "Distribution " + name)
        check(np.isfinite(g[fields].values).all() and g.decision.isin([0, 1]).all(), "Bad rows " + name)
        a = {k:g[k].to_numpy(float).reshape(3, 3, 20, 100) for k in fields}
        if name.startswith(TUNED):
            cut = np.array([[tuned.loc[(m, l, method), "alpha"] for l in LOSSES] for m in MODELS])
            a["cut"] = cut[:, :, None, None]
            np.testing.assert_allclose(g.alpha.values.reshape(3, 3, 20, 100) - a["cut"], 0, atol=1e-12)
        run = runs.loc[name].reindex(index.droplevel(-1).unique())
        for key, field in [("total_cost", "total_cost"), ("decision", "num_actions")]:
            np.testing.assert_allclose(a[key].sum(-1).ravel(), run[field], rtol=0, atol=1e-8)
        out[name] = a
    ref = out[REF[0]]
    for k in ("y_true", "cycle"):
        check((ref[k] == ref[k][0, 0, 0]).all(), "Different test engines")
    for name, a in out.items():
        for k in ("y_true", "cycle", "mean_rul"):
            check(np.array_equal(a[k], ref[k]), "Endpoint mismatch " + name)
        check(np.array_equal(a["actual_risk"], a["y_true"] <= T), "Risk label")
        if name not in REF:
            source = out[EC + ("_empirical" if name.endswith("_empirical") else "")]
            for k in ("probability", "excess"):
                check(np.array_equal(a[k], source[k]), "Inconsistent inputs " + name)
    provenance = read("validation_runs")
    validation_grid = read("validation_grid")
    check(len(provenance) == 90 and len(validation_grid) == 1800,
          "Missing validation provenance")
    return out, seeds, digest(marker), tuned, provenance, validation_grid


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fit_adaptive_thresholds(root, plan, tuned, provenance, archived_grid):
    """Select thresholds using Stage 06 validation runs."""
    keys = ["model", "loss", "seed"]
    expected = set(itertools.product(MODELS, LOSSES, VALIDATION_SEEDS))
    check(not provenance.duplicated(keys).any()
          and set(provenance[keys].itertuples(index=False, name=None)) == expected,
          "Invalid validation run set")
    by_hash = {}
    for stage in ("02_baseline_screening", "03_weighted_mse_search"):
        base = root / "experiments" / stage
        check(base.is_dir(), "Missing validation artifacts: " + str(base))
        for path in base.glob("*/*/config_snapshot.json"):
            cfg = read_json(path)
            key = cfg["model_type"], cfg["loss_type"], cfg["random_seed"]
            if key not in expected or cfg["max_rul"] != 150:
                continue
            if (key[1] == "weighted_mse") != (stage == "03_weighted_mse_search"):
                continue
            if key[1] == "weighted_mse":
                if (cfg["low_rul_threshold"], cfg["low_rul_weight"]) != WMSE_CONFIGURATIONS[key[0]]:
                    continue
            h = digest(path)
            check(h not in by_hash, "Duplicate validation configuration")
            by_hash[h] = path

    components, endpoints = {}, {}
    for row in provenance.itertuples(index=False):
        check(row.config_sha256 in by_hash, "Missing recorded validation run: " + row.run_id)
        path = by_hash[row.config_sha256]
        folder = path.parent
        cfg = read_json(path)
        manifest_path = folder / "artifact_manifest.json"
        manifest = read_json(manifest_path)
        check(digest(manifest_path) == row.manifest_sha256
              and manifest["run_id"] == row.run_id, "Validation manifest mismatch")
        for name in ("config_snapshot.json", "predictions.csv", "split_info.json",
                     "prediction_metadata.json", "mc_predictions.npz"):
            check(digest(folder / name) == manifest["files"][name],
                  "Validation artifact mismatch: " + str(folder / name))
        check(cfg["evaluation_split"] == "validation" and cfg["stage"] == row.stage
              and cfg["dataset"] == "FD001" and cfg["target_col"] == "piecewise_rul"
              and cfg["max_rul"] == 150 and cfg["window_size"] == 30
              and cfg["decision_threshold"] == T and cfg["decision_alpha"] == ALPHA
              and cfg["model_type"] == row.model and cfg["loss_type"] == row.loss
              and cfg["random_seed"] == row.seed, "Validation configuration mismatch")
        split = read_json(folder / "split_info.json")
        meta = read_json(folder / "prediction_metadata.json")
        d = pd.read_csv(folder / "predictions.csv").sort_values("sample_id")
        check(meta["run_id"] == row.run_id and meta["evaluation_split"] == "validation"
              and meta["dataset"] == "FD001" and meta["n_iter"] == 50
              and meta["seed"] == row.seed and meta["model_type"] == row.model
              and meta["n_samples"] == len(d) == row.n and d.sample_id.is_unique
              and split == cfg["split_info"] and d.unit_id.nunique() == row.validation_engines == 20
              and set(d.unit_id) == set(split["validation_units"])
              and not set(d.unit_id).intersection(split["train_units"])
              and not d.duplicated(["unit_id", "cycle"]).any(), "Validation split mismatch")
        ep = d[["unit_id", "cycle", "y_true"]].sort_values(["unit_id", "cycle"]).to_numpy()
        check(np.array_equal(endpoints.setdefault(row.seed, ep), ep),
              "Unmatched validation endpoints")
        with np.load(folder / "mc_predictions.npz", allow_pickle=False) as z:
            ix = np.argsort(z["sample_id"])
            for k in ("sample_id", "unit_id", "cycle", "y_true", "y_pred_mean", "y_pred_std"):
                np.testing.assert_allclose(z[k][ix], d[k], atol=1e-10, rtol=1e-10)
            draws = z["all_predictions"][:, ix]
        check(draws.shape == (50, len(d)) and np.isfinite(draws).all()
              and (draws >= 0).all(), "Invalid MC predictions")
        y, mu, sd = d[["y_true", "y_pred_mean", "y_pred_std"]].to_numpy(float).T
        np.testing.assert_allclose(draws.mean(0), mu, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(draws.std(0), sd, atol=1e-10, rtol=1e-10)
        p_g = np.where(sd > 0, ndtr((T - mu) / np.where(sd > 0, sd, 1.0)), mu <= T)
        p_e = (draws <= T).mean(0)
        for method, prob in zip(METHODS, (p_g, p_e)):
            np.testing.assert_allclose(prob, d["prob_failure_" + method], atol=1e-10)
            action = prob[None, :] >= GRID[:, None]
            cost_components = np.stack((
                action.sum(1), ((~action) & (y <= T)).sum(1),
                np.full(len(GRID), len(y)),
                (action * np.maximum(y - T, 0)).sum(1)
            ), axis=1) * (100.0 / len(y))
            components.setdefault((row.model, row.loss, method), []).append(cost_components)

    archived = archived_grid.set_index(["model", "loss", "method", "alpha"]).sort_index()
    check(archived.index.is_unique, "Duplicate Stage 06 threshold grid")
    c = plan[list(NAMES)].to_numpy()
    records, curve_records, cuts = [], [], {}
    for i, model in enumerate(MODELS):
        for j, loss in enumerate(LOSSES):
            for method in METHODS:
                key = model, loss, method
                check(len(components[key]) == 10, "Missing validation seed")
                comp = np.mean(components[key], axis=0)
                values = c @ comp.T
                np.testing.assert_allclose(values[0], archived.loc[key].reindex(GRID).validation_cost,
                                           atol=1e-8, rtol=0)
                def select(v):
                    return min(range(len(GRID)), key=lambda k: (
                        round(float(v[k]), 10), round(abs(GRID[k] - ALPHA), 8), k))
                idx = np.array([select(v) for v in values])
                alpha = GRID[idx]
                fixed_alpha = float(tuned.loc[key, "alpha"])
                check(alpha[0] == fixed_alpha, "Baseline P10 threshold mismatch")
                check(alpha[select_inspection_rows(plan)].tolist()
                      == [fixed_alpha] * len(select_inspection_rows(plan)),
                      "Inspection changed P10 threshold")
                check(np.array_equal([select(v) for v in (2 * c) @ comp.T], idx),
                      "Scaled costs changed P10 threshold")
                cuts.setdefault(method, np.empty((len(plan), 3, 3)))[:, i, j] = alpha
                for k, scenario in enumerate(plan.scenario):
                    records.append(dict(scenario=scenario, model=model, loss=loss, method=method,
                                        alpha_fixed=fixed_alpha, alpha_adapted=alpha[k],
                                        validation_cost_fixed=values[k, np.where(GRID == fixed_alpha)[0][0]],
                                        validation_cost_adapted=values[k, idx[k]]))
                    curve_records.extend(dict(scenario=scenario, model=model, loss=loss,
                                              method=method, alpha=g, validation_cost=v,
                                              selected=q == idx[k])
                                         for q, (g, v) in enumerate(zip(GRID, values[k])))
    check(len(records) == 1080, "Incomplete threshold selection")
    return cuts, pd.DataFrame(records), pd.DataFrame(curve_records)


def select_inspection_rows(plan):
    return np.flatnonzero(plan.tags.str.contains("OAT_ci").to_numpy())


def decide(name, a, cp, cf, cl, cut=None):
    kind = name.replace("_empirical", "")
    frozen = a["decision"].astype(bool)
    if kind == "reactive":
        dec = np.zeros_like(frozen)
    elif kind == "preventive_oracle":
        dec = a["y_true"] <= T
    elif kind == "predictive_point_estimate":
        dec = a["mean_rul"] <= T
    else:
        p = a["probability"]
        if kind == UA:
            dec = p >= ALPHA
        elif kind == TUNED:
            dec = p >= (a["cut"] if cut is None else cut[..., None, None])
        elif kind == EC:
            dec = cp + cl * a["excess"] <= cf * p
        elif kind == CR:
            dec = cp <= cf * p
        else:
            dec = cp <= RISK[kind] * cf * p
    return np.broadcast_to(dec, (len(cp),) + frozen.shape)


def replay(name, a, plan, cuts):
    cp, cf, ci, cl = (plan[k].to_numpy()[:, None, None, None, None] for k in NAMES)
    method = "empirical" if name.endswith("_empirical") else "gaussian"
    cut = cuts[method] if name.startswith(TUNED) else None
    y = a["y_true"]
    action = decide(name, a, cp, cf, cl, cut)
    base = a["decision"].astype(bool)
    check(np.array_equal(action[0], base), "Baseline decisions differ: " + name)
    maintain = cp + cl * np.maximum(y - T, 0)
    wait = cf * (y <= T)
    ad = ci + np.where(action, maintain, wait)
    fx = ci + np.where(base, maintain, wait)
    np.testing.assert_allclose(ad[0], a["total_cost"], atol=1e-8, rtol=0)
    bound = ci + np.minimum(maintain, wait)
    check((ad >= bound - 1e-9).all() and (fx >= bound - 1e-9).all(), "Oracle bound")
    kind = name.replace("_empirical", "")
    regret = None
    if kind == EC:
        delta = cp + cl * a["excess"] - cf * a["probability"]
        regret = (base.astype(float) - action) * delta
        check(regret.min() >= -1e-9, "Negative expected regret")
        mask = plan.cl.eq(0).values
        check(np.array_equal(action[mask], (cp <= cf * a["probability"])[mask]),
              "EC at zero lost life != P8")
    if kind == CR:
        p = a["probability"]
        check(np.array_equal(action, (cp <= 1.0 * cf * p)), "rho=1 != cost ratio")
    if kind in (*REF, UA):
        check(np.array_equal(fx, ad), "Nonadaptive policy changed")
    for i in select_inspection_rows(plan):
        check(np.array_equal(action[i], base), "Inspection changed action")
        np.testing.assert_allclose(ad[i] - ad[0], plan.ci[i] - BASE[2], atol=1e-9)
    scaled = decide(name, a, 2 * cp, 2 * cf, 2 * cl, cut)
    check(np.array_equal(scaled, action), "Common scaling changed policy decisions")
    return ad, fx, action, regret


def weights(b, seed):
    rng = np.random.default_rng(seed)
    sw = rng.multinomial(20, np.full(20, 1 / 20), size=b) / 20.0
    ew = rng.multinomial(100, np.full(100, 0.01), size=b).astype(float)
    return sw, ew, (sw[:, :, None] * ew[:, None, :]).reshape(b, 2000)


def stats(x):
    return x.sum(axis=-1).mean(axis=-1)


def draw(x, w):
    sw, ew, cross = w
    return {
        "seed": sw @ x.sum(axis=-1).T,
        "engine": ew @ x.mean(axis=-2).T,
        "crossed": cross @ x.reshape(len(x), -1).T,
    }


def interval_columns(values, prefix=""):
    result = {}
    for method, samples in values.items():
        lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
        result[prefix + method + "_low"] = lo
        result[prefix + method + "_high"] = hi
    return result


def relative_columns(deltas, denominators, prefix=""):
    result = {}
    for method in BOOTSTRAP_METHODS:
        d, den = deltas[method], denominators[method]
        relative = np.divide(100 * d, den, out=np.full_like(d, np.nan), where=den > 0)
        valid = np.isfinite(relative).sum(0)
        check((valid > 0).all(), "No valid relative bootstrap draws")
        lo, hi = np.nanpercentile(relative, [2.5, 97.5], axis=0)
        result[prefix + method + "_pct_low"] = lo
        result[prefix + method + "_pct_high"] = hi
        result[prefix + method + "_valid_relative_draws"] = valid
    return result


def contrast(plan, model, policy, contrast_name, reference, alternative, ref_draw, alt_draw):
    d = (reference - alternative).sum(-1)
    wins = (d > 1e-9).sum(-1)
    losses = (d < -1e-9).sum(-1)
    avg = stats(reference)
    check((avg > 0).all(), "Zero reference cost")
    delta_draw = {k: ref_draw[k] - alt_draw[k] for k in BOOTSTRAP_METHODS}
    absolute = interval_columns(delta_draw)
    relative = relative_columns(delta_draw, ref_draw)
    return pd.DataFrame(dict(
        scenario=plan.scenario, model=model, policy=policy, comparison=contrast_name,
        reference_cost=avg, alternative_cost=stats(alternative), mean_delta=d.mean(-1),
        sd_delta=d.std(-1, ddof=1), median_delta=np.median(d, axis=-1),
        q1_delta=np.percentile(d, 25, axis=-1), q3_delta=np.percentile(d, 75, axis=-1),
        reduction_pct=100 * d.mean(-1) / avg, wins=wins, ties=20 - wins - losses,
        losses=losses, win_rate=wins / 20,
        ci_low=absolute["crossed_low"], ci_high=absolute["crossed_high"],
        pct_low=relative["crossed_pct_low"], pct_high=relative["crossed_pct_high"],
        valid_relative_draws=relative["crossed_valid_relative_draws"],
        **absolute, **relative))


def analyze(data, plan, seeds, w, cuts):
    contrasts, raw, adaptations, benchmarks = [], [], [], []
    ix = pd.MultiIndex.from_product([plan.scenario, MODELS, LOSSES, seeds],
                names=["scenario", "model", "loss", "seed"]).to_frame(index=False)
    results = {}
    for name in POLICIES:
        print("Evaluating", name, flush=True)
        a = data[name]
        ad, fx, act, reg = replay(name, a, plan, cuts)
        changed = act != a["decision"]
        y = a["y_true"]
        cp, cf, ci, cl = (plan[k].to_numpy()[:, None, None, None, None] for k in NAMES)
        base = a["decision"].astype(bool)
        raw.append(ix.assign(
            policy=name, adapted=ad.sum(-1).ravel(), fixed=fx.sum(-1).ravel(),
            actions=act.sum(-1).ravel(),
            fixed_actions=np.broadcast_to(base.sum(-1), act.shape[:-1]).ravel(),
            switches=changed.sum(-1).ravel(),
            false_negatives=((~act) & (y <= T)).sum(-1).ravel(),
            fixed_false_negatives=np.broadcast_to(((~base) & (y <= T)).sum(-1),
                                                 act.shape[:-1]).ravel(),
            preventive_cost=(cp * act).sum(-1).ravel(),
            corrective_cost=(cf * ((~act) & (y <= T))).sum(-1).ravel(),
            lost_life_cost=(cl * act * np.maximum(y - T, 0)).sum(-1).ravel(),
            inspection_cost=np.broadcast_to(100 * ci[..., 0], act.shape[:-1]).ravel(),
            expected_regret=reg.sum(-1).ravel() if reg is not None else np.nan))
        results[name] = (ad, fx)
        if name in REF[:2]:
            continue
        is_ec = name.startswith(EC)
        if is_ec:
            cr = CR + name[len(EC):]
            ratio = results[cr][0]
            mask = plan.cl.eq(0).values
            np.testing.assert_array_equal(ad[mask], ratio[mask])
        for i, m in enumerate(MODELS):
            boot = [draw(ad[:, i, j], w) for j in range(3)]
            for j, l in enumerate(LOSSES):
                u, v = ad[:, i, j], fx[:, i, j]
                if j < 2:
                    contrasts.append(contrast(plan, m, name, "WMSE_vs_" + l,
                                             u, ad[:, i, 2], boot[j], boot[2]))
                if is_ec:
                    r = ratio[:, i, j]
                    contrasts.append(contrast(plan, m, name, "EC_vs_ratio_" + l,
                                             r, u, draw(r, w), boot[j]))
                switched = changed[:, i, j]
                if switched.any():
                    gap_draw = draw(v - u, w)
                    switch_draw = draw(switched.astype(float), w)
                else:
                    gap_draw = {k:np.zeros_like(boot[j][k]) for k in BOOTSTRAP_METHODS}
                    switch_draw = gap_draw
                gap = stats(v) - stats(u)
                gap_ci = interval_columns(gap_draw, "gap_")
                gap_pct_ci = relative_columns(gap_draw, boot[j], "gap_")
                switch_ci = interval_columns(switch_draw, "switch_")
                regret_ci = {}
                if is_ec:
                    regret_ci = interval_columns(draw(reg[:, i, j], w), "regret_")
                adaptations.append(pd.DataFrame(dict(
                    scenario=plan.scenario, model=m, loss=l, policy=name,
                    fixed_cost=stats(v), adapted_cost=stats(u), realized_gap=gap,
                    gap_pct=100 * gap / stats(u), gap_low=gap_ci["gap_crossed_low"],
                    gap_high=gap_ci["gap_crossed_high"],
                    switch_pct=100 * switched.mean(axis=(1, 2)),
                    expected_regret=stats(reg[:, i, j]) if is_ec else np.nan,
                    wins=((v - u).sum(-1) > 1e-9).sum(-1),
                    ties=(np.abs((v - u).sum(-1)) <= 1e-9).sum(-1),
                    losses=((v - u).sum(-1) < -1e-9).sum(-1),
                    **gap_ci, **gap_pct_ci, **switch_ci, **regret_ci)))
    # Paired benchmark comparisons.
    for i, model in enumerate(MODELS):
        for j, loss in enumerate(LOSSES):
            for suffix in ("", "_empirical"):
                names = (EC + suffix, CR + suffix, TUNED + suffix)
                ec, ratio, p10 = [results[n][0][:, i, j] for n in names]
                p10f = results[names[2]][1][:, i, j]
                ec_d, ratio_d, pa_d, pf_d = [draw(x, w) for x in (ec, ratio, p10, p10f)]
                for label, ref, alt, rd, alt_d in (
                    ("EC_vs_P10_F", p10f, ec, pf_d, ec_d),
                    ("EC_vs_P10_A", p10, ec, pa_d, ec_d),
                    ("P10_A_vs_P10_F", p10f, p10, pf_d, pa_d),
                    ("Cost_Ratio_vs_P10_A", p10, ratio, pa_d, ratio_d)):
                    alt_policy = names[0] if label.startswith("EC_") else (
                        names[2] if label.startswith("P10_") else names[1])
                    b = contrast(plan, model, alt_policy, label, ref, alt, rd, alt_d)
                    benchmarks.append(b.assign(loss=loss, probability_method="empirical" if suffix else "gaussian",
                                               evaluation_mode="comparison"))
            for policy, mode in ((UA, "adapted"), (CR, "adapted"), (EC, "adapted"),
                                 (TUNED, "adapted"), (TUNED, "fixed")):
                k = 0 if mode == "adapted" else 1
                gaussian = results[policy][k][:, i, j]
                empirical = results[policy + "_empirical"][k][:, i, j]
                b = contrast(plan, model, policy, "Empirical_vs_Gaussian",
                             gaussian, empirical, draw(gaussian, w), draw(empirical, w))
                benchmarks.append(b.assign(loss=loss, probability_method="paired", evaluation_mode=mode))
        for suffix in ("", "_empirical"):
            p10f = results[TUNED + suffix][1][:, i]
            for j, loss in enumerate(LOSSES[:2]):
                b = contrast(plan, model, TUNED + suffix, "Fixed_P10_WMSE_vs_" + loss,
                             p10f[:, j], p10f[:, 2], draw(p10f[:, j], w), draw(p10f[:, 2], w))
                benchmarks.append(b.assign(loss=loss, probability_method="empirical" if suffix else "gaussian", evaluation_mode="fixed"))
    return tuple(pd.concat(x, ignore_index=True) for x in (raw, contrasts, adaptations, benchmarks))


def plots(folder, plan, summary, contrasts, adapt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.colors import Normalize
    plt.rcParams.update({"font.size":10, "pdf.fonttype":42})
    paths = []

    def export(fig, stem):
        for ext in ("png", "pdf"):
            path = folder / (stem + "." + ext)
            fig.savefig(path, dpi=300, bbox_inches="tight")
            paths.append(path)
        plt.close(fig)

    def heat(frame, col, title, stem, signed=True):
        values = []
        for m in MODELS:
            data = frame[(frame.model == m) & frame.grid]
            mat = data.pivot(index="rl", columns="rc", values=col).loc[list(RL), list(RC)]
            values.append(mat.to_numpy())
        limit = max(0.01, np.max(np.abs(values)))
        fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6))
        norm = Normalize(-limit if signed else 0, limit)
        for i, (ax, a) in enumerate(zip(axes, values)):
            im = ax.imshow(a, origin="lower", aspect="auto", norm=norm, cmap="RdBu" if signed else "Blues")
            ax.set_xticks(range(len(RC)), RC)
            ax.set_yticks(range(len(RL)), [f"{v:g}" for v in RL])
            ax.set_title(LABEL[i], weight="bold")
            ax.set_xlabel("Corrective / preventive cost")
            if i == 0:
                ax.set_ylabel("Lost-life cost / preventive cost\n(per cycle)")
            for (j, k), v in np.ndenumerate(a):
                fg = "white" if abs(v) > 0.62 * limit else "#14293a"
                ax.text(k, j, f"{v:.2f}" if abs(v) < 0.1 and v != 0 else f"{v:.1f}", color=fg,
                        ha="center", va="center", fontsize=8)
            ax.add_patch(Rectangle((0.5, 2.5), 1, 1, fill=False, edgecolor="#df9711", linewidth=2.5))
        fig.subplots_adjust(left=0.067, right=0.94, bottom=0.21, top=0.88, wspace=0.22)
        fig.colorbar(im, cax=fig.add_axes([0.953, 0.21, 0.01, 0.58]), label=("Decision switching (%)" if not signed else ("Adaptation gap (%)" if "adaptation" in stem else "Cost reduction (%)")))
        fig.text(0.5, 0.035, "Outlined cell: baseline  |  20 paired seeds, 100 FD001 engines  |  Discrete scenarios, equally spaced", ha="center")
        export(fig, stem)

    for suffix, method in [("", "Gaussian"), ("_empirical", "Empirical")]:
        p = EC + suffix
        for comparison, caption, stem in [("WMSE_vs_mse", "WMSE relative to MSE", "wmse_mse"),
                            ("WMSE_vs_huber", "WMSE relative to Huber", "wmse_huber"),
                            ("EC_vs_ratio_weighted_mse", "EC relative to cost ratio, WMSE", "ec_ratio")]:
            frame = contrasts[(contrasts.policy == p) & (contrasts.comparison == comparison)]
            heat(frame, "reduction_pct", method + " EC   |   Cost reduction (%)   |   " + caption,
                 stem + suffix)
        frame = adapt[(adapt.policy == p) & (adapt.loss == "weighted_mse")]
        heat(frame, "gap_pct", method + " EC, WMSE   |   (Fixed − adapted) / adapted cost (%)",
             "adaptation_gap" + suffix)
        heat(frame, "switch_pct", method + " EC, WMSE   |   Decisions changed from baseline (%)",
             "switching" + suffix, False)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, k, title in zip(axes.flat, NAMES, ["Preventive cost", "Corrective penalty", "Inspection cost", "Lost-life cost per cycle"]):
        for m, label in zip(MODELS, LABEL):
            data = summary[(summary.model == m) & (summary.loss == "weighted_mse") &
                         (summary.policy == EC) & summary.tags.str.contains("OAT_" + k)].sort_values(k)
            ax.plot(data[k], data.adapted_mean, "o-", label=label)
        ax.axvline(BASE[NAMES.index(k)], color="0.55", ls="--")
        ax.set_xlabel(title)
        ax.set_ylabel("Cost per 100 engines")
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    export(fig, "oat_gaussian_wmse")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--random-seed", type=int, default=20261216)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    check(args.bootstrap >= 1000, "Use at least 1000 bootstrap replicates")
    root = args.outputs.resolve()
    print("Stage 07 | FD001 | checking Stage 06 files", flush=True)
    data, seeds, source_hash, tuned, provenance, validation_grid = load(root)
    plan = scenarios()
    print("Fitting P10-A from 90 saved validation runs", flush=True)
    cuts, thresholds, threshold_grid = fit_adaptive_thresholds(root, plan, tuned, provenance, validation_grid)
    for name in POLICIES:
        replay(name, data[name], plan, cuts)
    print("PASS | 1080 threshold selections; baseline P10 and inspection checks", flush=True)
    print(f"PASS | 306000 records, {len(plan)} unique cost settings, 48 grid cells", flush=True)
    if args.validate_only:
        return
    target, tables, figures = (root / sub / STAGE for sub in ("results", "tables", "figures"))
    for folder in (target, tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    marker = target / "stage_complete.json"
    marker.unlink(missing_ok=True)
    files = {}

    def save(path, txt):
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(txt.encode("utf-8"))
        tmp.replace(path)
        files[path.relative_to(root).as_posix()] = digest(path)

    def csv(folder, name, df):
        save(folder / (name + ".csv"), df.to_csv(index=False))

    protocol = dict(stage=STAGE, dataset="FD001", cap=150, seeds=seeds, policies=POLICIES,
                  source_sha256=source_hash, script_sha256=digest(Path(__file__)),
                  baseline=BASE, threshold=T, replicates=args.bootstrap, bootstrap_seed=args.random_seed,
                  scenarios=plan.to_dict("records"),
                  estimand="Mean paired total cost per 100 engines. Pointwise percentile intervals: paired seed, paired engine, and independently resampled seed rows and engine columns, shared across variants.",
                  interpretation="Positive delta favours the alternative named first in the comparison; Gaussian/empirical contrast is Gaussian minus empirical. Adaptation gap = fixed minus adapted realized cost. Gap percent uses adapted as denominator. Expected regret only for EC. P10-F frozen; P10-A selected only from the original 90 validation runs for each scenario. No test-set selection. Threshold intervals are conditional on fixed selected thresholds.",
                  analysis="Retrospective sensitivity. Scenarios reuse the same engines and are not independent experiments.")
    save(target / "experiment_plan.json", json.dumps(protocol, indent=2, allow_nan=False))
    csv(target, "scenario_map", plan)
    csv(target, "selected_thresholds", thresholds)
    csv(target, "validation_grid", threshold_grid)
    csv(target, "validation_runs", provenance)
    w = weights(args.bootstrap, args.random_seed)
    raw, contrasts, adapt, benchmark = analyze(data, plan, seeds, w, cuts)
    key = ["scenario", "model", "loss", "policy"]
    check(len(raw) == len(plan) * 3060 and not raw.duplicated(key + ["seed"]).any(), "Unbalanced runs")
    np.testing.assert_allclose(raw["adapted"], raw[["preventive_cost", "corrective_cost",
                                                   "lost_life_cost", "inspection_cost"]].sum(axis=1),
                               atol=1e-8, rtol=0)
    summary = raw.groupby(key, as_index=False).agg(adapted_mean=("adapted", "mean"),
             adapted_sd=("adapted", "std"), fixed_mean=("fixed", "mean"), fixed_sd=("fixed", "std"),
             adapted_median=("adapted", "median"), adapted_q1=("adapted", lambda x:x.quantile(0.25)),
             adapted_q3=("adapted", lambda x:x.quantile(0.75)),
             fixed_median=("fixed", "median"), fixed_q1=("fixed", lambda x:x.quantile(0.25)),
             fixed_q3=("fixed", lambda x:x.quantile(0.75)), actions_mean=("actions", "mean"),
             missed_mean=("false_negatives", "mean"), fixed_missed_mean=("fixed_false_negatives", "mean"),
             fixed_actions_mean=("fixed_actions", "mean"), preventive_mean=("preventive_cost", "mean"),
             corrective_mean=("corrective_cost", "mean"), lost_life_mean=("lost_life_cost", "mean"),
             inspection_mean=("inspection_cost", "mean"))

    def attach(d):
        return d.merge(plan, on="scenario", validate="many_to_one")

    summary, contrasts, adapt, benchmark = map(attach, (summary, contrasts, adapt, benchmark))
    check(np.isfinite(contrasts[["mean_delta", "ci_low", "ci_high", "reduction_pct"]]).all().all(),
          "Invalid effect or bootstrap interval")
    check(adapt.loc[adapt.scenario == "C00", ["gap_pct", "switch_pct"]].eq(0).all().all(), "Baseline gap")
    csv(target, "seed_costs", raw)
    csv(target, "policy_summary", summary)
    csv(target, "paired_cost_contrasts", contrasts)
    csv(target, "adaptation", adapt)
    csv(target, "benchmark_contrasts", benchmark)
    csv(tables, "p10_benchmarks", benchmark[benchmark.comparison.str.contains("P10")])
    csv(tables, "gaussian_vs_empirical", benchmark[benchmark.comparison.eq("Empirical_vs_Gaussian")])
    csv(tables, "07A_legacy_scenarios", summary[summary.tags.str.contains("legacy_grid")])
    csv(tables, "07A_oat", summary[summary.tags.str.contains("OAT_")])
    literature = summary[summary.tags.str.contains(r"literature_|S[1-8]_")].copy()
    literature["scenario_label"] = literature.tags
    csv(tables, "07B_cost_scenarios", literature)
    csv(tables, "07C_grid_contrasts", contrasts[contrasts.grid])
    abl = summary[summary.cf.eq(100) & summary.cp.eq(25) & summary.cl.isin([0, 0.5]) & summary.ci.isin([0, 1])]
    csv(tables, "07D_ablation", abl)
    csv(tables, "07E_adaptation", adapt[adapt.grid])
    # OAT table: mean WMSE cost per engine across architectures.
    oat = summary[summary.tags.str.contains("OAT_") & summary.loss.eq("weighted_mse")
                  & summary.policy.isin([*REF, UA, CR, EC])]
    paper = oat.groupby(["scenario", "policy"]).adapted_mean.mean().unstack("policy") / 100
    paper["reduction_vs_reactive_pct"] = 100 * (1 - paper[EC] / paper["reactive"])
    csv(tables, "table7_oat_per_engine", paper.reset_index().merge(plan, on="scenario"))
    # Summarize grid contrasts for expected-cost policies.
    headline = contrasts[contrasts.grid & contrasts.policy.isin([EC, EC + "_empirical"])].copy()
    counts = headline.groupby(["model", "policy", "comparison"], as_index=False).agg(
        scenarios=("scenario", "size"), positive=("mean_delta", lambda v:(v > 1e-9).sum()),
        negative=("mean_delta", lambda v:(v < -1e-9).sum()), lowest_pct=("reduction_pct", "min"),
        highest_pct=("reduction_pct", "max"), lower_bound_positive=("ci_low", lambda v:(v > 1e-9).sum()))
    counts["equal"] = counts.scenarios - counts.positive - counts.negative
    csv(tables, "grid_summary", counts)
    checks = dict(stage06_hashes=True, engine_alignment=True, replayed_decisions=306000,
                baseline_cost_replay=True, inspection_invariance=True,
                zero_lost_life_equals_cost_ratio=True, baseline_adaptation_gap_zero=True,
                oracle_lower_bound=True, nonnegative_ec_expected_regret=True, cost_scale_invariance=True,
                risk_one_equivalence=True, p10_validation_runs=90, p10_threshold_selections=1080,
                p10_baseline_reproduced=True, p10_inspection_invariance=True,
                min_valid_relative_draws=int(contrasts.valid_relative_draws.min()))
    save(target / "07F_consistency.json", json.dumps(checks, indent=2))
    for path in plots(figures, plan, summary, contrasts, adapt):
        files[path.relative_to(root).as_posix()] = digest(path)
    report = dict(stage=STAGE, status="completed", source_sha256=source_hash,
                scenarios=len(plan), grid_cells=48, policy_seed_scenarios=len(raw),
                bootstrap=args.bootstrap, checks=checks, files=files,
                validation_seeds=VALIDATION_SEEDS, test_seeds=seeds, bootstrap_methods=list(BOOTSTRAP_METHODS), cost_component_replay=True,
                python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)
    save(marker, json.dumps(report, indent=2, allow_nan=False))
    print(counts[(counts.policy == EC) & counts.comparison.isin(["WMSE_vs_mse", "EC_vs_ratio_weighted_mse"])].to_string(index=False))
    print("STAGE 07: COMPLETED", target, tables, figures, sep="\n")


if __name__ == "__main__":
    main()
