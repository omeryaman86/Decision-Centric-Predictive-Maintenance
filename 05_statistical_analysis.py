import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.special import ndtr
from scipy.stats import rankdata

SOURCE = "04_final_validation"
STAGE = "05_statistical_analysis"

MODELS = ("cnn_lstm", "gru", "lstm")
LOSSES = ("mse", "huber", "weighted_mse")

KEY = ["max_rul", "model_type", "loss_type", "seed"]

PRIMARY = ("f1", "ua_cost_per_100", "expected_cost_per_100")
METRICS = PRIMARY + ("recall", "precision", "rmse", "mae", "nasa_score")
HIGH = {"f1", "recall", "precision"}

PROTOCOL = dict(DATASET="FD001", DECISION_THRESHOLD=30, DECISION_ALPHA=0.8,
                PREVENTIVE_COST=25, FAILURE_COST=100, INSPECTION_COST=1,
                LOST_LIFE_COST=0.5, MC_DROPOUT_ITERATIONS=50)

NAMES = dict(cnn_lstm="CNN-LSTM", gru="GRU", lstm="LSTM", mse="MSE",
             huber="Huber", f1="F1", ua_cost_per_100="UA cost",
             expected_cost_per_100="EC cost", recall="Recall", precision="Precision",
             rmse="RMSE", mae="MAE", nasa_score="NASA")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(root):
    source = root / "results" / SOURCE
    done = read(source / "stage_complete.json")
    table = source / "final_validation_metrics.csv"
    pp = source / "experiment_plan.json"

    require(done["stage"] == SOURCE and done["status"] == "completed"
            and done["completed_runs"] == done["expected_runs"] == 360,
            "Finish the 360 Stage 04 runs first.")

    require(sha(table) == done["results_sha256"]
            and sha(pp) == done["plan_sha256"]
            and sha(source / "final_summary.csv") == done["summary_sha256"],
            "Stage 04 output hash mismatch")

    for k in ("artifact_validation_passed", "test_endpoint_alignment_passed",
              "paired_split_validation_passed", "paired_preprocessing_validation_passed"):
        require(done[k] is True, "Stage 04 check failed: " + k)

    require(done["official_test_used_for_selection"] is False,
            "Test set used for selection")

    plan = read(pp)

    require(plan["stage"] == SOURCE and plan["evaluation_split"] == "test"
            and plan["final_test"] is True and plan["expected_runs"] == 360,
            "Not the final test protocol")

    for k in ("primary_rul_cap", "robustness_rul_caps", "primary_seeds",
              "robustness_seeds", "additional_seeds", "source_selection_sha256"):
        require(plan[k] == done[k], "Plan/completion mismatch: " + k)

    require(plan["primary_rul_cap"] == 150
            and set(plan["robustness_rul_caps"]) == {125, 160},
            "Unexpected RUL caps")

    for k, v in PROTOCOL.items():
        require(plan["settings"][k] == v, "Unexpected decision protocol: " + k)

    seeds, old = plan["primary_seeds"], plan["robustness_seeds"]

    require(len(seeds) == len(set(seeds)) == 20 and len(old) == len(set(old)) == 10
            and set(old) < set(seeds)
            and set(plan["additional_seeds"]) == set(seeds) - set(old)
            and len(plan["additional_seeds"]) == 10,
            "Invalid primary or robustness seeds")

    expected = {(c, m, l, i) for c in (125, 150, 160) for m in MODELS
                for l in LOSSES for i in (seeds if c == 150 else old)}

    df = pd.read_csv(table, float_precision="round_trip")

    require(len(df) == df.run_id.nunique() == df.experiment_name.nunique() == 360
            and set(df[KEY].itertuples(index=False, name=None)) == expected,
            "Missing, duplicated or unexpected run keys")

    for col, value in dict(stage=SOURCE, evaluation_split="test", dataset="FD001",
                           num_test_samples=100, target_col="piecewise_rul").items():
        require(df[col].eq(value).all(), "Invalid " + col)

    for m in MODELS:
        w = df[(df.model_type == m) & (df.loss_type == LOSSES[-1])]

        for col in ("low_rul_weight", "low_rul_threshold"):
            require(w[col].eq(plan["configurations"][m][col]).all(),
                    "WMSE mismatch " + m)

    require(df.experiment_group.eq(
                np.where(df.max_rul.eq(150), "primary", "robustness")).all()
            and df.seed_group.eq(
                np.where(df.seed.isin(old), "selection_seed", "new_seed")).all(),
            "Invalid experiment or seed group")

    require(np.isfinite(df[list(METRICS)].to_numpy()).all(),
            "Nonfinite Stage 04 metric")

    for col in HIGH:
        require(df[col].between(0, 1).all(), "Invalid " + col)

    return df.sort_values(KEY), plan, done


def contributions(y, pred, mu, sd, ua):
    """Per-engine sufficient statistics. EC is realized cost of the Gaussian EC policy."""

    actual = y <= 30
    z = (mu - 30) / np.where(sd > 0, sd, 1.)

    p = np.where(sd > 0, ndtr(-z), (mu <= 30).astype(float))

    excess = np.where(
        sd > 0,
        sd * np.exp(-z*z/2) / np.sqrt(2*np.pi) + (mu-30)*ndtr(z),
        np.maximum(mu-30, 0)
    )

    ec = (25 + 0.5*np.maximum(excess, 0) <= 100*p)

    def cost(a):
        return 1. + np.where(
            a, 25 + 0.5*np.maximum(y-30, 0), 100.*actual
        )

    err = pred-y
    score = np.expm1(np.where(err < 0, -err/13, err/10))

    return np.stack([actual & ua, ua, actual, err**2, abs(err), score,
                     cost(ua), cost(ec)], axis=-1), p, ec


def aggregate(totals, n):
    """Last axis is the sum over re-sampled engines. Keep Stage 04 zero convention."""

    tp, flagged, actual, se, ae, nasa, ua, ec = np.moveaxis(totals, -1, 0)

    return dict(
        f1=2*tp/np.maximum(flagged+actual, 1),
        precision=tp/np.maximum(flagged, 1),
        recall=tp/np.maximum(actual, 1),
        rmse=np.sqrt(se/n),
        mae=ae/n,
        nasa_score=nasa,
        ua_cost_per_100=100*ua/n,
        expected_cost_per_100=100*ec/n
    )


def load_engines(root, frame):
    cells, splits, preprocessing, rows = {}, {}, {}, []
    reference = None

    for row in frame.itertuples():
        folder = root / "experiments" / SOURCE / row.model_type / row.experiment_name

        require(
            folder.resolve().parent ==
            (root/"experiments"/SOURCE/row.model_type).resolve(),
            "Unexpected experiment path"
        )

        manifest = read(folder/"artifact_manifest.json")
        require(manifest["run_id"] == row.run_id, str(folder))

        for name, digest in manifest["files"].items():
            require(Path(name).name == name and sha(folder/name) == digest,
                    "Artifact mismatch: " + str(folder/name))

        prep = tuple(manifest["files"][k] for k in
                     ("scaler.pkl", "feature_columns.csv", "sensor_statistics.csv"))

        key = (row.seed, row.max_rul)

        require(preprocessing.setdefault(key, prep) == prep,
                "Unpaired preprocessing: " + str(folder))

        meta = read(folder/"prediction_metadata.json")

        require(meta["run_id"] == row.run_id
                and meta["threshold"] == 30 and meta["alpha"] == .8
                and meta["evaluation_split"] == "test" and meta["seed"] == row.seed
                and meta["dataset"] == "FD001" and meta["model_type"] == row.model_type
                and meta["n_samples"] == 100 and meta["n_iter"] == 50
                and meta["costs"] == dict(preventive_cost=25, failure_cost=100,
                                         inspection_cost=1, lost_life_cost=.5),
                str(folder))

        split = read(folder/"split_info.json")

        pair = tuple(tuple(sorted(split[k])) for k in
                     ("train_units", "validation_units"))

        require(len(pair[0]) == 80 and len(pair[1]) == 20
                and len(set(sum(pair, ()))) == 100
                and splits.setdefault(row.seed, pair) == pair,
                "Unpaired split " + str(folder))

        df = pd.read_csv(
            folder/"predictions.csv", float_precision="round_trip"
        ).sort_values("unit_id")

        end = df[["unit_id", "cycle", "y_true"]].to_numpy(float)

        if reference is None:
            reference = end

        require(np.array_equal(end, reference) and np.isfinite(end).all()
                and np.array_equal(end[:, 0], np.arange(1, 101)),
                "Endpoint mismatch " + str(folder))

        v = df[["y_true", "y_pred_det", "y_pred_mean", "y_pred_std",
                "decision_gaussian", "prob_failure_gaussian"]].to_numpy(float)

        y, pred, mu, sd, a, prob = v.T

        require(np.isfinite(v).all() and (v >= 0).all()
                and np.isin(a, [0, 1]).all()
                and np.array_equal(a, prob >= .8),
                "Invalid predictions " + str(folder))

        cell, p, ec = contributions(y, pred, mu, sd, a.astype(bool))

        np.testing.assert_allclose(p, prob, atol=1e-12, err_msg=str(folder))

        replay = aggregate(cell.sum(axis=0), len(y))

        for k, value in replay.items():
            require(np.isclose(value, getattr(row, k), rtol=2e-6, atol=1e-8),
                    f"Replay mismatch: {folder} {k}: {value} vs {getattr(row,k)}")

        require(row.expected_cost_num_actions == ec.sum(),
                "EC actions mismatch " + str(folder))

        if row.max_rul == 150:
            cells[row.model_type, row.loss_type, row.seed] = cell

            rows.append(pd.DataFrame(dict(
                model=row.model_type,
                loss=row.loss_type,
                seed=row.seed,
                unit_id=end[:, 0].astype(int),
                cycle=end[:, 1],
                y_true=y,
                y_pred_det=pred,
                y_pred_mean=mu,
                y_pred_std=sd,
                actual_risk=(y <= 30).astype(int),
                decision_ua=a.astype(int),
                decision_ec=ec.astype(int),
                cost_ua=cell[:, 6],
                cost_ec=cell[:, 7]
            )))

    return cells, pd.concat(rows, ignore_index=True)


def signed_rank(delta):
    # Exact sign enumeration using doubled midranks; zero pairs are excluded.

    d = np.round(np.asarray(delta, dtype=float), 10)
    x = d[d != 0]

    ranks = np.rint(
        2*rankdata(abs(x), method="average")
    ).astype(int)

    pos, neg = int(ranks[x > 0].sum()), int(ranks[x < 0].sum())

    ways = [1] + [0]*(pos+neg)

    for rank in ranks:
        for i in range(len(ways)-1, rank-1, -1):
            ways[i] += ways[i-rank]

    tail = min(pos, neg)
    p = min(1., 2*sum(ways[:tail+1]) / (2**len(x)))

    return dict(
        wilcoxon_W=tail/2,
        p_raw=p,
        n_nonzero=len(x),
        rank_biserial=(pos-neg)/(pos+neg) if len(x) else np.nan,
        wins=int((d>0).sum()),
        ties=int((d==0).sum()),
        losses=int((d<0).sum()),
        win_rate=float((d>0).mean()),
        tie_rate=float((d==0).mean()),
        loss_rate=float((d<0).mean())
    )


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)

    adj[order] = np.minimum(
        1.,
        np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1))
    )

    return adj


def bootstrap_weights(n, b, rng):
    return rng.multinomial(n, np.full(n, 1./n), size=b).astype(float)


def resample(cell, sw, ew):
    # Recompute metrics within each seed before averaging across seeds.

    n, engines, _ = cell.shape

    obs = aggregate(cell.sum(axis=1), engines)

    engine_stats = aggregate(
        np.einsum('bi,sik->bsk', ew, cell), engines
    )

    out = {}

    for k in METRICS:
        out[k] = dict(
            seed=np.einsum('bs,s->b', sw, obs[k])/n,
            engine=engine_stats[k].mean(axis=1),
            crossed=np.einsum('bs,bs->b', sw, engine_stats[k])/n
        )

    return out


def describe(x):
    q1, med, q3 = np.percentile(x, [25, 50, 75])

    return dict(mean=np.mean(x), std=np.std(x, ddof=1),
                median=med, q1=q1, q3=q3, iqr=q3-q1)


def analyze(frame, cells, seeds, b, random_seed):
    rng = np.random.default_rng(random_seed)
    n = len(seeds)

    sw, ew = bootstrap_weights(n, b, rng), bootstrap_weights(100, b, rng)

    stats, differences = [], []

    for model in MODELS:
        print("Paired analysis:", model, flush=True)

        values, boot = {}, {}

        for loss in LOSSES:
            sub = frame[(frame.model_type == model) & (frame.loss_type == loss)]

            values[loss] = sub.set_index("seed").loc[seeds]

            matrix = np.stack(
                [cells[model, loss, i] for i in seeds]
            )

            boot[loss] = resample(matrix, sw, ew)

        for base, k in itertools.product(LOSSES[:2], METRICS):
            a, w = (values[l][k].to_numpy(float) for l in (base, LOSSES[-1]))

            sign = 1 if k in HIGH else -1
            d = sign*(w-a)

            info = dict(model=model, baseline=base, metric=k)

            differences.extend(
                dict(**info, seed=i, reference=x, wmse=y, improvement=z)
                for i, x, y, z in zip(seeds, a, w, d)
            )

            row = dict(
                **info,
                n_pairs=n,
                family="primary" if k in PRIMARY else "secondary",
                baseline_mean=a.mean(),
                wmse_mean=w.mean(),
                delta=d.mean(),
                median_delta=np.median(d),
                **signed_rank(d)
            )

            for kind in ("seed", "engine", "crossed"):
                ref = boot[base][k][kind]
                alt = boot[LOSSES[-1]][k][kind]

                low, high = np.quantile(sign*(alt-ref), [.025, .975])
                row[kind+"_low"], row[kind+"_high"] = low, high

                if k.endswith("per_100"):
                    row["reduction_pct"] = 100*d.mean()/a.mean()

                    lo, hi = np.quantile(100*(ref-alt)/ref, [.025, .975])
                    row[kind+"_pct_low"], row[kind+"_pct_high"] = lo, hi

            stats.append(row)

    result = pd.DataFrame(stats)

    for _, g in result.groupby("family"):
        result.loc[g.index, "p_holm"] = holm(g.p_raw)
        result.loc[g.index, "family_size"] = len(g)

    result["reject_holm_005"] = result.p_holm <= .05

    return result, pd.DataFrame(differences)


def table5_rows(results):
    fields = ["delta", "crossed_low", "crossed_high", "p_raw", "p_holm",
              "rank_biserial", "wins", "ties", "losses", "reject_holm_005"]

    f1 = results[results.metric.eq("f1")].set_index(["model", "baseline"])[fields]

    ec = results[results.metric.eq(
        "expected_cost_per_100"
    )].set_index(["model", "baseline"])[fields]

    return f1.add_prefix("f1_").join(
        ec.add_prefix("ec_"), validate="one_to_one"
    ).reset_index()


def table5_latex(df):
    lines = [
        r"\begin{table*}[!ht]",
        r"\centering\small",
        r"\caption{Paired WMSE comparisons on FD001 (20 seeds). Positive differences favour WMSE. "
        r"EC denotes realized cost per 100 engines under the expected-cost policy. "
        r"Intervals are pointwise 95\% crossed bootstrap intervals. "
        r"Reported p-values use Holm adjustment across all 18 primary tests.}",
        r"\label{tab:wmse_paired}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Model & Ref. & $\Delta$F1 [95\% CI] & $p_{\rm Holm}$ & "
        r"$\Delta$EC [95\% CI] & $p_{\rm Holm}$ & $r_{\rm rb}$ (EC) \\",
        r"\midrule"
    ]

    for x in df.itertuples():
        effect = "--" if np.isnan(x.ec_rank_biserial) else f"{x.ec_rank_biserial:+.3f}"

        f1_ci = f"{x.f1_delta:+.3f} [{x.f1_crossed_low:.3f}, {x.f1_crossed_high:.3f}]"

        ec_ci = f"{x.ec_delta:+.2f} [{x.ec_crossed_low:.2f}, {x.ec_crossed_high:.2f}]"

        lines.append(" & ".join([
            NAMES[x.model],
            NAMES[x.baseline],
            f1_ci,
            p_value(x.f1_p_holm),
            ec_ci,
            p_value(x.ec_p_holm),
            effect
        ]) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        "}",
        r"\end{table*}"
    ])

    return "\n".join(lines) + "\n"


def p_value(x):
    return r"$<0.001$" if x < .001 else f"{x:.3f}"


def latex(df, compact):
    env = "table*" if compact else "longtable"
    cols = "lllrrrrrr"

    caption = (
        "Paired FD001 comparisons, 20 seeds. Positive differences favour WMSE. "
        "UA and EC denote realized costs per 100 engines under the probability "
        "and expected-cost rules. Intervals are pointwise crossed bootstrap "
        "intervals. Holm adjustment is within each outcome family."
    )

    head = (
        r"Model & Ref. & Metric & $\Delta$ & 95\% CI & $p$ & $p_{\rm Holm}$ "
        r"& $r_{\rm rb}$ & W/T/L " + r"\\"
    )

    if compact:
        lines = [
            r"\begin{table*}[!ht]",
            r"\centering\scriptsize",
            r"\caption{"+caption+"}",
            r"\label{tab:wmse_primary_tests}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{"+cols+"}",
            r"\toprule",
            head,
            r"\midrule"
        ]

    else:
        lines = [
            r"\begingroup\scriptsize\setlength{\tabcolsep}{3pt}",
            r"\begin{longtable}{"+cols+"}",
            r"\caption{"+caption+r"}\\",
            r"\toprule",
            head,
            r"\midrule\endhead"
        ]

    for x in df.itertuples():
        digits = 3 if x.metric in HIGH else 2

        effect = "--" if np.isnan(x.rank_biserial) else f"{x.rank_biserial:+.3f}"

        lines.append(" & ".join([
            NAMES[x.model],
            NAMES[x.baseline],
            NAMES[x.metric],
            f"{x.delta:+.{digits}f}",
            f"[{x.crossed_low:.{digits}f}, {x.crossed_high:.{digits}f}]",
            p_value(x.p_raw),
            p_value(x.p_holm),
            effect,
            f"{x.wins}/{x.ties}/{x.losses}"
        ]) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        "}",
        r"\end{table*}"
    ] if compact else [
        r"\bottomrule",
        r"\end{longtable}",
        r"\endgroup"
    ]

    return "\n".join(lines) + "\n"


def main():
    here = Path(__file__).resolve().parent

    default = next(
        (p/"outputs" for p in [here, here.parent, Path.cwd()]
         if (p/"outputs"/"results"/SOURCE).is_dir()),
        here/"outputs"
    )

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--outputs", type=Path, default=default)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--random-seed", type=int, default=20261216)
    parser.add_argument("--validate-only", action="store_true")

    args = parser.parse_args()

    require(args.bootstrap >= 1000, "Use at least 1000 replicates")

    root = args.outputs.resolve()

    print("=" * 78)
    print("STAGE 05 - STATISTICAL ANALYSIS")
    print("=" * 78)

    df, plan, done = validate(root)
    primary = df[df.max_rul == 150]

    print("Dataset: FD001 | Primary RUL cap: 150 | Primary seeds: 20")
    print("Losses: MSE, Huber, Weighted MSE")
    print("Bootstrap replicates:", args.bootstrap)
    print("Stage 04 verification: checking all 360 runs...", flush=True)

    cells, engine_rows = load_engines(root, df)

    print("Verified and replayed 360 runs on 100 aligned test engines.")
    print("Primary runs:", len(cells),
          "| Primary engine records:", len(engine_rows))

    if args.validate_only:
        return

    target, tables = root/"results"/STAGE, root/"tables"/STAGE

    for folder in (target, tables):
        folder.mkdir(exist_ok=True, parents=True)

    marker = target/"stage_complete.json"
    marker.unlink(missing_ok=True)

    results, diff = analyze(
        primary, cells,
        plan["primary_seeds"],
        args.bootstrap,
        args.random_seed
    )

    compact = results[results.family == "primary"]

    descriptions = []

    old = primary[primary.seed.isin(plan["robustness_seeds"])]
    new = primary[primary.seed.isin(plan["additional_seeds"])]

    for subset, data in [
        ("primary", primary),
        ("selection_seeds", old),
        ("new_seeds", new),
        ("matched_caps", df[df.seed.isin(plan["robustness_seeds"])])
    ]:
        for (cap, model, loss), group in data.groupby(KEY[:3]):
            for k in METRICS:
                descriptions.append(dict(
                    subset=subset,
                    max_rul=cap,
                    model=model,
                    loss=loss,
                    metric=k,
                    n=len(group),
                    **describe(group[k])
                ))

    hashes = {}

    def save(path, content):
        temp = path.with_suffix(path.suffix+".tmp")
        temp.write_text(content, encoding="utf-8")
        temp.replace(path)
        hashes[path.relative_to(root).as_posix()] = sha(path)

    for name, data in [
        ("seed_metrics", primary),
        ("engine_metrics", engine_rows),
        ("descriptive_statistics", pd.DataFrame(descriptions)),
        ("paired_differences", diff),
        ("wilcoxon_results", results),
        ("wilcoxon_compact_table", compact)
    ]:
        save(target/(name+".csv"), data.to_csv(index=False))

    table5 = table5_rows(results)

    save(tables/"table5.csv", table5.to_csv(index=False))
    save(tables/"table5.tex", table5_latex(table5))
    save(tables/"wilcoxon_compact_table.tex", latex(compact, True))
    save(tables/"wilcoxon_table.tex", latex(results, False))

    report = dict(
        stage=STAGE,
        status="completed",
        input_results_sha256=done["results_sha256"],
        input_plan_sha256=done["plan_sha256"],
        script_sha256=sha(Path(__file__)),
        primary_seeds=plan["primary_seeds"],
        primary_cap=150,
        n_engines=100,
        verified_runs=len(df),
        engine_records=len(engine_rows),
        primary_tests=len(compact),
        secondary_tests=len(results)-len(compact),
        replicates=args.bootstrap,
        random_seed=args.random_seed,
        method="Gaussian",
        bootstrap="Paired percentile 95% pointwise intervals. Shared multinomial draws across losses and models; independent row and column draws for crossed bootstrap.",
        wilcoxon="Exact two-sided signed ranks on paired seed differences conditional on FD001. Round differences to 10 decimals, discard zeros, average tied ranks. All-zero: p=1, undefined r.",
        multiplicity="Separate Holm families: F1, UA and EC costs (18); secondary metrics (30). Alpha 0.05.",
        interpretation="Positive delta favors WMSE. Rates are fractions of all seeds. Cost reduction is a ratio of means. EC and UA are realized costs per 100 engines. F1 is a fraction. No claim of independent test fleets.",
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__
        ),
        files=hashes
    )

    save(marker, json.dumps(report, allow_nan=False, indent=2))

    print(compact[
        ["model", "baseline", "metric", "delta", "crossed_low", "crossed_high",
         "p_raw", "p_holm", "rank_biserial", "wins", "ties", "losses"]
    ].to_string(index=False))

    print("\nTABLE 5 - PAIRED WMSE COMPARISONS")

    print(table5[
        ["model", "baseline", "f1_delta", "f1_p_holm", "ec_delta",
         "ec_p_holm", "ec_rank_biserial"]
    ].to_string(index=False))

    print("\nStage 05: COMPLETED")
    print("Results:", target, "\nTables:", tables)


if __name__ == "__main__":
    main()
