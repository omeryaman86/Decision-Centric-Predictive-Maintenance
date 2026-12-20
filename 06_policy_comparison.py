import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.special import ndtr
from scipy.stats import rankdata

SOURCE = "04_final_validation"
STAT_STAGE = "05_statistical_analysis"
STAGE = "06_policy_comparison"

MODELS = ("cnn_lstm", "gru", "lstm")
LOSSES = ("mse", "huber", "weighted_mse")
POLICIES = ("reactive", "preventive_oracle", "predictive_point_estimate",
            "predictive_uncertainty_aware", "cost_ratio_threshold",
            "expected_cost_optimal")
METHODS = ("gaussian", "empirical")
RHO = (.5, 1.5, 2.)
TUNED = "validation_threshold"
GRID = np.arange(1, 101) / 100
PRACTICAL = POLICIES[2:]
REFERENCE = PRACTICAL[:-1]
EC = POLICIES[-1]
KEY = ["model", "loss", "seed"]

THRESHOLD = 30
ALPHA = 0.8
CP, CF, CI, CL = 25.0, 100.0, 1.0, 0.5
N_ENGINES = 100

MODEL_LABEL = dict(cnn_lstm="CNN-LSTM", gru="GRU", lstm="LSTM")
LOSS_LABEL = dict(mse="MSE", huber="Huber", weighted_mse="WMSE")
POLICY_LABEL = dict(zip(POLICIES, ("Reactive", "Oracle", "Point", "UA", "Cost ratio", "EC")))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(root):
    s4 = root / "results" / SOURCE
    s5 = root / "results" / STAT_STAGE
    done4 = read(s4 / "stage_complete.json")
    done5 = read(s5 / "stage_complete.json")
    plan = read(s4 / "experiment_plan.json")

    require(done4["stage"] == SOURCE and done4["status"] == "completed"
            and done4["completed_runs"] == done4["expected_runs"] == 360
            and done4["official_test_used_for_selection"] is False,
            "Stage 04 is incomplete or invalid")

    require(done5["stage"] == STAT_STAGE and done5["status"] == "completed"
            and done5["verified_runs"] == 360
            and done5["engine_records"] == 18000
            and done5["primary_cap"] == 150 and done5["n_engines"] == N_ENGINES
            and done5["method"] == "Gaussian",
            "Stage 05 is incomplete or invalid")

    require(sha(s4 / "final_validation_metrics.csv") == done4["results_sha256"]
            == done5["input_results_sha256"]
            and sha(s4 / "experiment_plan.json") == done4["plan_sha256"]
            == done5["input_plan_sha256"],
            "Stage 04/05 provenance mismatch")

    for name in ("seed_metrics.csv", "engine_metrics.csv"):
        path = s5 / name
        require(sha(path) == done5["files"][path.relative_to(root).as_posix()],
                "Stage 05 hash mismatch: " + name)

    settings = dict(DATASET="FD001", DECISION_THRESHOLD=THRESHOLD,
                    DECISION_ALPHA=ALPHA, PREVENTIVE_COST=CP, FAILURE_COST=CF,
                    INSPECTION_COST=CI, LOST_LIFE_COST=CL, MC_DROPOUT_ITERATIONS=50)

    for k, v in settings.items():
        require(plan["settings"][k] == v, "Protocol mismatch: " + k)

    seeds = plan["primary_seeds"]
    require(len(seeds) == len(set(seeds)) == 20
            and seeds == done4["primary_seeds"] == done5["primary_seeds"]
            and plan["primary_rul_cap"] == 150, "Invalid primary protocol")

    metrics = pd.read_csv(s5/"seed_metrics.csv")
    source = pd.read_csv(s4/"final_validation_metrics.csv")
    source = source[source.max_rul.eq(150)]
    order = ["model_type", "loss_type", "seed"]

    pd.testing.assert_frame_equal(
        metrics.sort_values(order).reset_index(drop=True),
        source.sort_values(order).reset_index(drop=True),
        check_dtype=False, rtol=1e-10, atol=1e-10
    )

    require(metrics.dataset.eq("FD001").all() and metrics.evaluation_split.eq("test").all()
            and not metrics.duplicated(order).any(), "Unexpected test keys")
    for m in MODELS:
        w = metrics[(metrics.model_type == m) & (metrics.loss_type == LOSSES[-1])]
        for k in ("low_rul_threshold", "low_rul_weight"):
            require(w[k].eq(plan["configurations"][m][k]).all(), "Selected WMSE mismatch")
    require(len(metrics) == metrics.run_id.nunique() == 180,
            "Invalid primary run count")

    engine = pd.read_csv(s5/"engine_metrics.csv")

    expected = {(m, l, s) for m in MODELS for l in LOSSES for s in seeds}
    require(len(engine) == 18000
            and not engine.duplicated(KEY+["unit_id"]).any()
            and set(engine[KEY].itertuples(index=False, name=None)) == expected,
            "Invalid engine records")

    return plan, metrics, engine


def policy_actions(y, mu, sd, draws, method):
    actual = y <= THRESHOLD
    z = (mu-THRESHOLD) / np.where(sd > 0, sd, 1.0)
    p = np.where(sd > 0, ndtr(-z), (mu <= THRESHOLD).astype(float))

    excess = np.where(
        sd > 0,
        sd*np.exp(-z*z/2)/np.sqrt(2*np.pi) + (mu-THRESHOLD)*ndtr(z),
        np.maximum(mu-THRESHOLD, 0)
    )

    if method == "empirical":
        p = (draws <= THRESHOLD).mean(axis=0)
        excess = np.maximum(draws - THRESHOLD, 0.).mean(axis=0)
    # Inspection cost is common to both actions.
    maintain = CP + CL*np.maximum(excess, 0) + CI
    wait = CF*p + CI

    actions = dict(zip(POLICIES, (
        np.zeros(len(y), dtype=bool), actual, mu <= THRESHOLD,
        p >= ALPHA, p >= CP/CF, maintain <= wait
    )))

    require(np.array_equal(p >= CP/CF, CP+CI <= wait),
            "Zero lost-life decision consistency failed")

    for rho in RHO:
        actions[risk_name(rho)] = rho*CF*p >= CP
    require(np.array_equal(actions[POLICIES[4]], CF*p >= CP), "rho=1 equivalence")
    return actions, p, maintain, wait, excess


def evaluate(y, action):
    actual = y <= THRESHOLD

    tp = int((action & actual).sum())
    fp = int((action & ~actual).sum())
    fn = int((~action & actual).sum())
    tn = int((~action & ~actual).sum())

    preventive = CP*action
    failure = CF*(~action & actual)
    inspection = np.full(len(y), CI)
    lost_life = CL*np.maximum(y-THRESHOLD, 0)*action
    total = preventive + failure + inspection + lost_life

    precision = tp/max(tp+fp, 1)
    recall = tp/max(tp+fn, 1)

    row = dict(
        num_samples=len(y), num_actions=int(action.sum()),
        tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall,
        f1=2*tp/max(2*tp+fp+fn, 1), fn_rate=fn/max(tp+fn, 1),
        preventive_cost_total=preventive.sum(), failure_cost_total=failure.sum(),
        inspection_cost_total=inspection.sum(), early_loss_cost_total=lost_life.sum(),
        total_cost=total.sum(), avg_cost_per_sample=total.mean()
    )

    return row, total, preventive, failure, inspection, lost_life


def risk_name(rho):
    return f"risk_{rho:g}"


def code(policy, method):
    if policy in POLICIES[:3] or method == "gaussian":
        return policy
    return policy+"_empirical"


def audit(folder, files, identity=None):
    manifest = read(folder/"artifact_manifest.json")
    if identity is not None:
        require(manifest["run_id"] == identity, "Wrong run: "+str(folder))
    for name in files:
        require(sha(folder/name) == manifest["files"][name], "Hash mismatch: "+str(folder/name))
    return manifest["run_id"]


def check_draws(folder, data):
    with np.load(folder/"mc_predictions.npz", allow_pickle=False) as npz:
        idx = np.argsort(npz["sample_id"])
        d = data.sort_values("sample_id")
        for k in ("sample_id","unit_id","cycle","y_true","y_pred_mean","y_pred_std"):
            np.testing.assert_allclose(npz[k][idx], d[k], atol=1e-10, rtol=1e-10, err_msg=str(folder))
        draws = npz["all_predictions"][:, idx]
    require(draws.shape == (50, len(d)) and np.isfinite(draws).all()
            and (draws >= 0).all() and d.sample_id.is_unique, "Bad MC draws: "+str(folder))
    for x, k in [(draws.mean(0),"y_pred_mean"), (draws.std(0),"y_pred_std")]:
        np.testing.assert_allclose(x, d[k], atol=1e-10, rtol=1e-10)
    return draws[:, np.argsort(d.unit_id.to_numpy(), kind="stable")]


def check_metadata(folder, rid, cfg, data, split):
    meta = read(folder / "prediction_metadata.json")
    require(meta["run_id"] == rid and meta["dataset"] == "FD001"
            and meta["model_type"] == cfg["model_type"]
            and meta["seed"] == cfg["random_seed"]
            and meta["evaluation_split"] == split
            and meta["layout"] == "K_by_N" and meta["std_ddof"] == 0
            and meta["n_samples"] == len(data) and meta["n_iter"] == 50
            and meta["threshold"] == THRESHOLD and meta["alpha"] == ALPHA,
            "Prediction metadata mismatch: " + str(folder))


def fit_thresholds(root, plan, metrics):
    """P10: equal weight per validation seed. Repeated validation endpoints are not independent."""
    expected = {(m,l,i) for m in MODELS for l in LOSSES for i in plan["robustness_seeds"]}
    test_configs = {
        (r.model_type, r.loss_type, r.seed):
            root / "experiments" / SOURCE / r.model_type / r.experiment_name
        for r in metrics.itertuples()
    }
    match_fields = (
        "dataset", "model_type", "loss_type", "random_seed", "target_col",
        "max_rul", "window_size", "stride", "validation_split", "batch_size",
        "learning_rate", "num_epochs", "hidden_size", "num_layers", "dropout",
        "conv_channels", "kernel_size", "huber_delta", "low_rul_threshold",
        "low_rul_weight", "patience", "min_delta", "deterministic", "mc_seed",
        "feature_columns", "split_info", "train_data_hash", "scaler_mean",
        "scaler_scale", "source_hashes", "mc_dropout_iterations",
        "decision_threshold", "decision_alpha", "preventive_cost",
        "failure_cost", "inspection_cost", "lost_life_cost"
    )
    found, endpoints, curves, provenance = set(), {}, {}, []
    for stage in ("02_baseline_screening", "03_weighted_mse_search"):
        base = root/"experiments"/stage
        require(base.is_dir(), f"Missing {base}. Restore validation artifacts or use --skip-p10.")
        for path in sorted(base.glob("*/*/config_snapshot.json")):
            cfg = read(path)
            m, l, i = cfg["model_type"], cfg["loss_type"], cfg["random_seed"]
            key = m,l,i
            if key not in expected or cfg["max_rul"] != 150:
                continue
            if (l == LOSSES[-1]) != stage.startswith("03"):
                continue
            if l == LOSSES[-1] and any(cfg[k] != plan["configurations"][m][k]
                                      for k in ("low_rul_threshold","low_rul_weight")):
                continue
            f = path.parent
            require(key not in found and cfg["evaluation_split"] == "validation"
                    and cfg["stage"] == stage and cfg["dataset"] == "FD001"
                    and cfg["window_size"] == 30 and cfg["decision_threshold"] == THRESHOLD
                    and cfg["target_col"] == "piecewise_rul", "Bad validation source: "+str(f))
            rid = audit(f, ["config_snapshot.json", "predictions.csv", "split_info.json",
                            "mc_predictions.npz", "prediction_metadata.json"])
            test_folder = test_configs[key]
            test_rid = audit(test_folder, ["config_snapshot.json"])
            test_cfg = read(test_folder / "config_snapshot.json")
            require(test_cfg["evaluation_split"] == "test"
                    and all(cfg[k] == test_cfg[k] for k in match_fields),
                    "Validation/test training configuration mismatch: " + str(f))
            d = pd.read_csv(f/"predictions.csv").sort_values(["unit_id","sample_id"])
            check_metadata(f, rid, cfg, d, "validation")
            split = read(f/"split_info.json")
            require(split == cfg["split_info"] and set(d.unit_id) == set(split["validation_units"]) and
                    not set(d.unit_id).intersection(split["train_units"]) and
                    not d.duplicated(["unit_id","cycle"]).any(), "Invalid validation engines")
            ep = d[["unit_id","cycle","y_true"]].to_numpy()
            require(np.array_equal(endpoints.setdefault(i, ep), ep), "Unmatched validation endpoints")
            draws = check_draws(f, d)
            y, mu, sd = d[["y_true","y_pred_mean","y_pred_std"]].to_numpy(float).T
            for method in METHODS:
                _, p, *_ = policy_actions(y, mu, sd, draws, method)
                np.testing.assert_allclose(p, d["prob_failure_"+method], atol=1e-10)
                realized = np.where(p[None,:] >= GRID[:,None],
                                    CP+CL*np.maximum(y-THRESHOLD,0), CF*(y<=THRESHOLD))+CI
                curves.setdefault((m,l,method),[]).append(100*realized.mean(axis=1))
            found.add(key)
            provenance.append(dict(model=m, loss=l, seed=i, run_id=rid, stage=stage,
                                   n=len(d), validation_engines=d.unit_id.nunique(),
                                   corresponding_test_run_id=test_rid,
                                   config_sha256=sha(path),
                                   manifest_sha256=sha(f / "artifact_manifest.json")))
    require(found == expected and len(found)==90, f"Expected 90 validation runs, found {len(found)}")
    thresholds, rows = {}, []
    for (m,l,method), vals in curves.items():
        avg = np.mean(vals,axis=0)
        # Ties: nearest to the original 0.80, then lower threshold.
        j = min(range(len(GRID)), key=lambda j:(round(avg[j],10), round(abs(GRID[j]-ALPHA),8), j))
        thresholds[m,l,method] = GRID[j]
        rows.extend(dict(model=m,loss=l,method=method,alpha=t,validation_cost=v,selected=k==j)
                    for k,(t,v) in enumerate(zip(GRID, avg)))
    return thresholds, pd.DataFrame(rows), pd.DataFrame(provenance)


def replay(root, metrics, engine, thresholds):
    groups = engine.groupby(KEY)
    rows, detail, matrices = [], [], {}
    endpoints = None
    for row in metrics.itertuples():
        key = row.model_type, row.loss_type, row.seed
        f = root/"experiments"/SOURCE/key[0]/row.experiment_name
        require(f.resolve().parent == (root/"experiments"/SOURCE/key[0]).resolve(), "Invalid path")
        audit(f, ["mc_predictions.npz", "predictions.csv", "cost_comparison_methods.csv",
                  "config_snapshot.json", "prediction_metadata.json"], row.run_id)
        d = pd.read_csv(f/"predictions.csv").sort_values("unit_id")
        cfg = read(f / "config_snapshot.json")
        check_metadata(f, row.run_id, cfg, d, "test")
        require(cfg["model_type"] == key[0] and cfg["loss_type"] == key[1]
                and cfg["random_seed"] == key[2] and cfg["max_rul"] == 150
                and cfg["evaluation_split"] == "test", "Test configuration mismatch")
        data = groups.get_group(key).sort_values("unit_id")
        cols = ["unit_id","cycle","y_true","y_pred_mean","y_pred_std"]
        np.testing.assert_allclose(data[cols],d[cols],rtol=1e-10,atol=1e-9)
        draws = check_draws(f,d)
        ids = data.unit_id.to_numpy()
        y,mu,sd = data[cols[2:]].to_numpy(float).T
        end = data[cols[:3]].to_numpy()
        if endpoints is None:
            endpoints = end
        require(np.array_equal(ids,np.arange(1,101)) and np.array_equal(end,endpoints)
                and np.isfinite([y,mu,sd]).all() and (sd>=0).all(), f"Bad endpoints {key}")
        archived = pd.read_csv(f/"cost_comparison_methods.csv").set_index(["probability_method","policy"])
        require(archived.index.is_unique and len(archived)==10, "Invalid archived policies")
        reactive = CF*(y<=THRESHOLD).sum()+CI*len(y)
        oracle = CP*(y<=THRESHOLD).sum()+CI*len(y)
        for method in METHODS:
            actions,p,maintain,wait,excess = policy_actions(y,mu,sd,draws,method)
            np.testing.assert_allclose(p,d["prob_failure_"+method],atol=1e-10)
            np.testing.assert_array_equal(actions[POLICIES[3]],d["decision_"+method])
            if method=="gaussian":
                np.testing.assert_array_equal(actions[POLICIES[3]],data.decision_ua)
                np.testing.assert_array_equal(actions[EC],data.decision_ec)
            cut = {POLICIES[3]:ALPHA, POLICIES[4]:CP/CF,
                   **{risk_name(r):CP/(CF*r) for r in RHO}}
            if thresholds:
                cut[TUNED] = thresholds[key[0],key[1],method]
                actions[TUNED] = p >= cut[TUNED]
            for policy, action in actions.items():
                info,total,preventive,failure,inspection,lost = evaluate(y,action)
                require(total.sum() >= oracle-1e-9, "Cost below oracle")
                if policy in POLICIES and policy != POLICIES[4]:
                    old = archived.loc[(method,policy)]
                    for col in ("num_samples","num_actions","tp","fp","fn","tn","total_cost",
                                "preventive_cost_total","failure_cost_total","inspection_cost_total","early_loss_cost_total"):
                        require(np.isclose(info[col],old[col],rtol=1e-9,atol=1e-8),
                                f"Replay mismatch {key} {method} {policy} {col}")
                if method=="empirical" and policy in POLICIES[:3]:
                    continue
                if method=="gaussian" and policy in (EC,POLICIES[3]):
                    np.testing.assert_allclose(total,data.cost_ec if policy==EC else data.cost_ua)
                gap = np.where(action, maintain, wait)-np.minimum(maintain,wait)
                if policy==EC:
                    require(np.allclose(gap,0), "EC minimization failed")
                name = code(policy,method)
                tags = dict(model=key[0],loss=key[1],seed=key[2],policy=name,
                            method=method if policy not in POLICIES[:3] else "shared",
                            alpha=cut.get(policy,np.nan))
                rows.append(dict(**tags,**info,reduction_vs_reactive_pct=100*(1-total.sum()/reactive),
                                 oracle_gap=total.sum()-oracle,
                                 expected_cost_gap=gap.sum() if policy not in POLICIES[:3] else np.nan))
                matrices[(*key,name)] = total
                detail.append(pd.DataFrame(dict(**tags,unit_id=ids,cycle=data.cycle.to_numpy(),y_true=y,
                    probability=p if policy not in POLICIES[:3] else np.nan,mean_rul=mu,
                    excess=excess if policy not in POLICIES[:3] else np.nan,
                    actual_risk=(y<=THRESHOLD).astype(int),decision=action.astype(int),
                    preventive_cost=preventive,failure_cost=failure,inspection_cost=inspection,
                    lost_life_cost=lost,total_cost=total)))
    return pd.DataFrame(rows),pd.concat(detail,ignore_index=True),matrices


def signed_rank(delta):
    d = np.round(np.asarray(delta), 10)
    x = d[d != 0]
    r = np.rint(2*rankdata(abs(x), method="average")).astype(int)

    pos, neg = int(r[x > 0].sum()), int(r[x < 0].sum())
    ways = [1]+[0]*(pos+neg)

    for rank in r:
        for i in range(len(ways)-1, rank-1, -1):
            ways[i] += ways[i-rank]

    return dict(p_raw=min(1., 2*sum(ways[:min(pos, neg)+1])/2**len(x)),
                rank_biserial=(pos-neg)/(pos+neg) if len(x) else np.nan,
                wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                losses=int((d < 0).sum()), n_nonzero=len(x))


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1., np.maximum.accumulate(
        p[order]*np.arange(len(p), 0, -1)))
    return adj


def bootstrap(matrix, sw, ew):
    n = matrix.shape[0]
    sample = dict(seed=np.einsum("bi,i->b",sw,matrix.sum(axis=1))/n,
                  engine=np.einsum("bi,i->b",ew,matrix.mean(axis=0)),
                  crossed=np.einsum("bi,bi->b", np.einsum("bi,ij->bj",sw,matrix), ew)/n)
    return sample


def contrasts(matrices, seeds, replicates, random_seed, policies):
    rng = np.random.default_rng(random_seed)
    n = len(seeds)
    sw = rng.multinomial(n, np.full(n, 1/n), size=replicates).astype(float)
    ew = rng.multinomial(N_ENGINES, np.full(N_ENGINES, 1/N_ENGINES),
                         size=replicates).astype(float)

    def matrix(m, l, p):
        return np.stack([matrices[m, l, s, p] for s in seeds])

    def effect(ref, alt, percent=True):
        d = ref-alt
        seed_delta = d.sum(axis=1)
        result = dict(delta=seed_delta.mean(), **signed_rank(seed_delta))
        for col in ("wins","ties","losses"):
            result[col+"_fraction"] = result[col]/n
        draws = bootstrap(d, sw, ew)

        for kind, q in draws.items():
            result[kind+"_low"], result[kind+"_high"] = np.quantile(q, [.025, .975])

        if percent:
            result["reduction_pct"] = 100*seed_delta.mean()/ref.sum(axis=1).mean()
            denom = bootstrap(ref, sw, ew)
            for kind, q in draws.items():
                result[kind+"_pct_low"], result[kind+"_pct_high"] = np.quantile(
                    100*q/denom[kind], [.025, .975])

        return result

    tests, losses, interactions = [], [], []
    for m in MODELS:
        for l in LOSSES:
            def compare(ref, alt, family):
                tests.append(dict(model=m,loss=l,reference=ref,alternative=alt,family=family,
                                  **effect(matrix(m,l,ref),matrix(m,l,alt))))
            for ref in REFERENCE:
                compare(ref,EC,"original_27")
            for method in METHODS:
                ec = code(EC,method)
                ua = code(POLICIES[3],method)
                compare(POLICIES[2],ua,"additional")
                if method == "empirical":
                    for ref in REFERENCE:
                        compare(code(ref,method),ec,"additional")
                for p in [risk_name(r) for r in RHO]+[TUNED]:
                    if code(p,method) in policies:
                        compare(code(p,method),ec,"additional")
            for p in (POLICIES[3],EC):
                compare(p,code(p,"empirical"),"additional")
        for base in LOSSES[:2]:
            def gain(p):
                return matrix(m,base,p)-matrix(m,LOSSES[-1],p)
            for p in policies:
                if p not in POLICIES[:2]:
                    losses.append(dict(model=m,baseline=base,policy=p,
                        **effect(matrix(m,base,p),matrix(m,LOSSES[-1],p))))
            for method in METHODS:
                interactions.append(dict(model=m,baseline=base,method=method,
                    **effect(gain(code(POLICIES[3],method)),gain(code(EC,method)),False)))

    result = pd.DataFrame(tests)
    require((result.family=="original_27").sum()==27,"Missing original comparisons")
    for _,g in result.groupby("family"):
        result.loc[g.index,"p_holm"]=holm(g.p_raw)
    result["p_holm_all_policy_tests"]=holm(result.p_raw)
    result["reject_holm_005"]=result.p_holm<=.05
    # Descriptive differences for losses and exploratory interactions, not additional claims.
    return result,pd.DataFrame(losses).drop(columns="p_raw"),pd.DataFrame(interactions).drop(columns="p_raw")


def summarize(results):
    columns = ["num_actions", "tp", "fp", "fn", "tn", "precision", "recall", "f1",
               "fn_rate", "preventive_cost_total", "failure_cost_total",
               "inspection_cost_total", "early_loss_cost_total", "total_cost",
               "reduction_vs_reactive_pct", "oracle_gap", "expected_cost_gap"]

    summary = results.groupby(["model", "loss", "policy"])[columns].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    return summary.reset_index()


def table_latex(summary):
    table = summary.set_index(["model", "loss", "policy"])
    lines = [r"\begin{table*}[!ht]", r"\centering\small",
             r"\caption{Core policies (Gaussian where applicable). Realized terminal maintenance cost per 100 FD001 engines "
             r"(mean $\pm$ SD over 20 seeds). Oracle uses true RUL; it is not deployable.}",
             r"\label{tab:policy_comparison}", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{llrrrrrr}", r"\toprule",
             "Model & Loss & "+" & ".join(POLICY_LABEL[p] for p in POLICIES)+r" \\",
             r"\midrule"]
    for m in MODELS:
        for l in LOSSES:
            values = []
            for p in POLICIES:
                r = table.loc[m, l, p]
                values.append(f"${r.total_cost_mean:.2f} \\pm {r.total_cost_std:.2f}$")
            lines.append(" & ".join([MODEL_LABEL[m], LOSS_LABEL[l], *values])+r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}"])
    return "\n".join(lines)+"\n"


def short(p):
    labels = dict(POLICY_LABEL)
    labels.update({risk_name(r):f"Risk {r:g}" for r in RHO})
    labels[TUNED]="Tuned"
    return labels[p.replace("_empirical","")]+(" (E)" if p.endswith("_empirical") else "")


def figures(folder,table,tests):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype":42,"font.size":10})
    paths=[]
    def export(fig,stem):
        for ext in ("pdf","png"):
            path=folder/(stem+"."+ext)
            fig.savefig(path,dpi=300,bbox_inches="tight")
            paths.append(path)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(14,5.6))
    grid=table.drop(columns=list(POLICIES[:2]))
    a=grid.to_numpy()
    im=ax.imshow(a,cmap="Blues",aspect="auto")
    ax.set_xticks(range(len(grid.columns)))
    ax.set_xticklabels([short(p) for p in grid.columns],rotation=35,ha="right")
    ax.set_yticks(range(len(grid)))
    ax.set_yticklabels([MODEL_LABEL[m]+" / "+LOSS_LABEL[l] for m,l in grid.index])
    for (i,j),v in np.ndenumerate(a):
        ax.text(j,i,f"{v:.1f}",ha="center",va="center",
                color="white" if im.norm(v)>.58 else "#102840",fontsize=9)
    for k in (2.5,5.5):
        ax.axhline(k,color="white",lw=3)
    fig.colorbar(im,ax=ax,shrink=.82,label="Normalized cost")
    export(fig,"policy_cost_heatmap")
    fig,axes=plt.subplots(1,3,figsize=(12,5.7),sharey=True,sharex=True)
    for ax,ref in zip(axes,REFERENCE):
        group=tests[(tests.family=="original_27") & (tests.reference==ref)].set_index(["model","loss"])
        for i,k in enumerate(table.index):
            x=group.loc[k]
            c="#115C91" if k[1]!="weighted_mse" else "#A34415"
            ax.plot([x.crossed_low,x.crossed_high],[i,i],color=c,lw=2)
            ax.plot(x.delta,i,"o",color=c)
        ax.set_title(short(ref)+" minus EC")
        ax.axvline(0,color="#444444",ls="--",lw=1)
        ax.grid(axis="y",alpha=.25)
    axes[0].set_yticks(range(len(table)))
    axes[0].set_yticklabels([MODEL_LABEL[m]+" / "+LOSS_LABEL[l] for m,l in table.index])
    axes[0].invert_yaxis()
    fig.text(.5,.01,"Cost per 100 engines    •    Positive values favour EC",ha="center")
    export(fig,"policy_forest")
    return paths


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs",type=Path,default=Path(__file__).resolve().parent/"outputs")
    parser.add_argument("--bootstrap",type=int,default=10000)
    parser.add_argument("--random-seed",type=int,default=20261216)
    parser.add_argument("--validate-only",action="store_true")
    parser.add_argument("--skip-p10",action="store_true")
    args=parser.parse_args()
    require(args.bootstrap>=1000,"Use at least 1000 bootstrap replicates")
    root=args.outputs.resolve()
    print("STAGE 06 | FD001 | Checking Stage 04 and 05")
    plan,metrics,engine=validate(root)
    thresholds,curves,selection=({},None,None) if args.skip_p10 else fit_thresholds(root, plan, metrics)
    print("Validation runs:", len(selection) if thresholds else 0)
    print("Validation thresholds:", len(thresholds), "| Replaying both probability methods", flush=True)
    results,detail,matrices=replay(root,metrics,engine,thresholds)
    policies=list(results.policy.unique())
    require(len(policies)==(17 if thresholds else 15) and len(matrices)==len(results)==180*len(policies)
            and len(detail)==100*len(results),"Incomplete replay")
    print("PASS:",len(results),"evaluations,",len(detail),"engine records")
    if args.validate_only:
        return
    # Keep legacy results and reduced runs separate.
    name=STAGE+("_no_p10" if args.skip_p10 else "")
    target,tables,plots=[root/p/name for p in ("results","tables","figures")]
    for folder in (target,tables,plots):
        folder.mkdir(parents=True,exist_ok=True)
    marker=target/"stage_complete.json"
    marker.unlink(missing_ok=True)
    print("Paired bootstrap:",args.bootstrap,flush=True)
    tests,losses,interactions=contrasts(matrices,plan["primary_seeds"],args.bootstrap,args.random_seed,policies)
    summary=summarize(results)
    table=summary.pivot(index=["model","loss"],columns="policy",values="total_cost_mean")
    table=table.reindex(index=pd.MultiIndex.from_product([MODELS,LOSSES],names=["model","loss"]),columns=policies)
    require(np.isfinite(table.to_numpy()).all(),"Invalid table")
    files={}
    def save(path,content):
        tmp=path.with_suffix(path.suffix+".tmp")
        tmp.write_text(content,encoding="utf-8")
        tmp.replace(path)
        files[path.relative_to(root).as_posix()]=sha(path)
    datasets=dict(policy_metrics=results,engine_policy_metrics=detail,policy_summary=summary,
        paired_policy_comparisons=tests,loss_contrasts=losses,loss_policy_interaction=interactions,
        gaussian_vs_empirical=tests[tests.reference.isin([POLICIES[3],EC]) &
                                    tests.alternative.str.endswith("_empirical")])
    if thresholds:
        datasets.update(validation_grid=curves,selected_thresholds=curves[curves.selected],
                        validation_runs=selection)
    for stem,data in datasets.items():
        save(target/(stem+".csv"),data.to_csv(index=False))
    save(tables/"policy_comparison_table.csv",table.reset_index().to_csv(index=False))
    save(tables/"policy_comparison_table.tex",table_latex(summary))
    for path in figures(plots,table,tests):
        files[path.relative_to(root).as_posix()]=sha(path)
    report=dict(stage=name,status="completed",dataset="FD001",primary_cap=150,seeds=plan["primary_seeds"],
        n_engines=N_ENGINES,runs=len(metrics),policy_evaluations=len(results),engine_policy_records=len(detail),
        policies=policies,methods=list(METHODS),alpha=ALPHA,threshold=THRESHOLD,
        costs=dict(preventive=CP,failure=CF,inspection=CI,lost_life=CL),
        p9="Risk multiplier 0.5, 1.5, 2; rho=1 coincides with P8. Gaussian rho=0.5 is equivalent to point estimate; retained for descriptive comparison and conservative multiplicity.",
        p10=("Equal seed weight on stratified Stage 02/03 validation windows. Thresholds per model, loss and method. Grid 0.01 to 1 in steps of .01. Ties nearest .8 then smaller. Conditional on fixed thresholds." if thresholds else "Explicitly disabled"),
        validation_runs=len(selection) if thresholds else 0,
        checks=dict(aligned_endpoints=True,mc_replay=True,prediction_metadata=True,
                    matching_validation_configs=bool(thresholds),stage04_policy_replays=1800,
                    stage05_costs=True,zero_loss_equivalence=True,oracle_bound=True),
        bootstrap_replicates=args.bootstrap,bootstrap_seed=args.random_seed,
        multiplicity="Two-sided exact paired signed ranks over seeds; zeros discarded, midranks. Holm within original 27 and additional family. Also pooled Holm across policy tests. Pointwise percentile intervals.",
        interpretation="Retrospective FD001. Positive delta = reference minus alternative or baseline minus WMSE. Interaction = WMSE gain under UA minus gain under EC. Loss and interaction analyses descriptive. Test seeds share engines. EC cost means realized cost. Shared policies counted once.",
        stage04_sha256=sha(root/"results"/SOURCE/"stage_complete.json"),
        stage05_sha256=sha(root/"results"/STAT_STAGE/"stage_complete.json"),
        script_sha256=sha(Path(__file__)),versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),files=files)
    save(marker,json.dumps(report,indent=2,allow_nan=False))
    print(table[list(POLICIES)].round(2).to_string())
    print("\nOriginal Gaussian comparisons (Holm-adjusted):")
    for ref in REFERENCE:
        g = tests[(tests.family == "original_27") & (tests.reference == ref)]
        print(f"{POLICY_LABEL[ref]:<12} EC wins: {(g.delta > 0).sum()}/9; "
              f"significant EC wins: {((g.delta > 0) & g.reject_holm_005).sum()}/9")
    print("Stage 06: COMPLETED", target, tables, plots, sep="\n")


if __name__=="__main__":
    main()
