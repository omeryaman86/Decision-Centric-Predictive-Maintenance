import argparse
import hashlib
import inspect
import itertools
import json
import os
import platform
import random
import shutil
from functools import lru_cache
from math import erfc, exp, pi, sqrt
from numbers import Integral, Real
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pandas as pd
import scipy
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata, spearmanr, wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
torch = nn = get_model = None



def load_training_dependencies():
    global torch, nn, get_model
    if torch is None:
        try:
            import torch as pytorch
            from torch import nn as layers
            from src.model import get_model as factory
        except ImportError as exc:
            raise RuntimeError('PyTorch and the existing src/model.py are required.') from exc
        torch, nn, get_model = pytorch, layers, factory

# Training and preprocessing

MODELS = {
    'cnn_lstm': (30, 7),
    'gru': (25, 10),
    'lstm': (25, 8),
}
SEEDS = [
    1, 7, 13, 21, 42, 55, 67, 77, 88, 99,
    3, 11, 19, 29, 37, 47, 59, 71, 83, 97,
]
LOSSES = ['weighted_mse', 'mse', 'huber']
HASH={'FD001':'963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8',
      'FD004':'27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218'}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def data(ds):
    path = ROOT / 'data' / 'raw' / ('train_' + ds + '.txt')
    if sha(path) != HASH[ds]:
        raise ValueError('Unexpected raw file ' + str(path))
    a = np.loadtxt(path)
    i, t = a[:, :2].astype(int).T
    assert a.shape == ((20631, 26) if ds == 'FD001' else (61249, 26)) and np.isfinite(a).all()
    ids = np.unique(i)
    assert len(ids) == (100 if ds == 'FD001' else 249)
    assert all((np.array_equal(t[i == u], np.arange(1, 1 + (i == u).sum())) for u in ids))
    ids = np.random.default_rng(102026).permutation(ids)
    n = round(len(ids) * 0.2)
    v = round(len(ids) * 0.1)
    groups = {'holdout': ids[:n], 'calibration': ids[n:2 * n], 'validation': ids[2 * n:2 * n + v], 'fit': ids[2 * n + v:]}
    assert sum(map(len, groups.values())) == len(set(np.concatenate(list(groups.values())))) == len(ids)
    fit = np.isin(i, groups['fit'])
    stats = []
    for j in range(5, 26):
        x = a[fit, j]
        var = float(x.var())
        corr = abs(spearmanr(t[fit], x).statistic) if np.ptp(x) > 0 else 0
        stats.append((j, corr, var))
    stats.sort(key=lambda r: (-r[1], -r[2]))
    cols = [j for j, c, v in stats if v > 0.0001 and c > 0.2] if ds == 'FD001' else [2, 3, 4] + [r[0] for r in stats[:14]]
    assert cols
    x = a[:, cols]
    avg = x[fit].mean(0)
    sd = x[fit].std(0)
    sd[sd == 0] = 1
    x = ((x - avg) / sd).astype('f')
    sets = {}
    for name, units in groups.items():
        records = []
        for u in sorted(units):
            xx = x[i == u]
            end = len(xx)
            assert end > 30
            win = np.lib.stride_tricks.sliding_window_view(xx, 30, axis=0).transpose(0, 2, 1)
            # The failure cycle is a training label only. No decision can be made there.
            stop = end + int(name in ('fit', 'validation'))
            r = np.arange(30, stop)
            records.append((win[:len(r)], end - r, np.full(len(r), u), r))
        sets[name] = tuple((np.concatenate(z) for z in zip(*records)))
    meta = dict(dataset=ds, raw=HASH[ds], groups={k: v.tolist() for k, v in groups.items()}, raw_columns_zero_based=cols, mean=avg.tolist(), std=sd.tolist())
    return (sets, meta)


def fit(ds, model, loss, seed, out, device='auto', epochs=50):
    load_training_dependencies()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    sig = fit_signature(ds, model, loss, seed, device, epochs)
    if sha(ROOT / 'data' / 'raw' / ('train_' + ds + '.txt')) != HASH[ds]:
        raise ValueError(ds)
    done = out / 'fit.json'
    if done.exists():
        validate_fit_cache(out, sig)
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    sets, meta = data(ds)

    def xy(name):
        x, y, *_ = sets[name]
        return (torch.tensor(x, device=device), torch.tensor(y.clip(max=150), dtype=torch.float32, device=device))
    x, y = xy('fit')
    vx, vy = xy('validation')
    net = get_model(model, x.shape[-1], dropout=0.3).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    thr, w = MODELS[model]

    def criterion(pred, target):
        if loss == 'huber':
            return nn.functional.smooth_l1_loss(pred, target, beta=5.0)
        err = (pred - target) ** 2
        if loss == 'weighted_mse':
            err = err * torch.where(target <= thr, float(w), 1.0)
        return err.mean()
    best = float('inf')
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        tr = torch.zeros((), device=device)
        for ix in torch.randperm(len(y), device=device).split(64):
            opt.zero_grad()
            l = criterion(net(x[ix]), y[ix])
            l.backward()
            opt.step()
            tr += l.detach() * len(ix)
        net.eval()
        with torch.no_grad():
            val = criterion(torch.cat([net(b) for b in vx.split(512)]), vy).item()
        history.append([epoch, tr.item() / len(y), val])
        if not np.isfinite(history[-1]).all():
            raise ArithmeticError('Nonfinite loss')
        if val < best - 0.0001:
            best = val
            best_epoch = epoch
            torch.save(net.state_dict(), out / 'best.pt')
        if epoch == 1 or epoch % 5 == 0:
            print(ds, model, loss, seed, epoch, round(val, 3), flush=True)
        if epoch - best_epoch >= 5:
            break
    net.load_state_dict(torch.load(out / 'best.pt', map_location=device, weights_only=True))
    net.eval()
    for layer in net.modules():
        if isinstance(layer, nn.Dropout):
            layer.train()
    with torch.inference_mode():
        for k, name in enumerate(['calibration', 'holdout']):
            torch.manual_seed(seed + 1000 + k * 10000)
            xx, yy, uid, cycle = sets[name]

            # For recurrent-only nets the input to the head is deterministic in eval mode.
            def sample(b):
                if model == 'cnn_lstm':
                    return torch.stack([net(b) for _ in range(50)])
                h = getattr(net, model)(b)[0][:, -1, :]
                return net.regressor(h.unsqueeze(0).expand(50, -1, -1)).squeeze(-1)
            draws = torch.cat([sample(b) for b in torch.tensor(xx, device=device).split(512)], dim=1).clamp_min(0).cpu().numpy()
            assert draws.shape == (50, len(yy)) and np.isfinite(draws).all()
            np.savez_compressed(out / (name + '.npz'), draws=draws, y=yy, unit=uid, cycle=cycle)
    meta.update(signature=sig, best_epoch=best_epoch, history=history, files={p: sha(out / p) for p in ['calibration.npz', 'holdout.npz', 'best.pt']})
    (out / 'fit.tmp').write_text(json.dumps(meta, indent=2))
    (out / 'fit.tmp').replace(done)


# Checkpoint validation and migration

LEGACY_FIT_SHA = '7278d717189eddcd51515562a72b979a72300a0ce1a4ac522e346d9bba351d25'
PREVIOUS_SINGLE_CORE = 'd91963d0e65c11f16e37cbf5d01b9afa627d02fd5c27feec41031dfdba171d71'
LEGACY_COMPATIBLE_CORE = '11658250ee63c87af9d3f70c431140dbbd25afa8dd1eb8e9426ece843ca17af9'
FIT_FILES = ('calibration.npz', 'holdout.npz', 'best.pt')



def fit_protocol_hash():
    source = inspect.getsource(data) + inspect.getsource(fit)
    source += json.dumps({'models': MODELS, 'raw': HASH}, sort_keys=True)
    return hashlib.sha256(source.encode('utf-8')).hexdigest()



def fit_signature(ds, model, loss, seed, device, epochs=50):
    load_training_dependencies()
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    return dict(ds=ds, model=model, loss=loss, seed=seed, epochs=epochs, fit_sha=fit_protocol_hash(), model_sha=sha(ROOT / 'src/model.py'), raw=HASH[ds], torch=str(torch.__version__), device=device)



def validate_fit_cache(folder, expected):
    manifest = json.loads((folder / 'fit.json').read_text())
    signatures = [expected]
    if expected['fit_sha'] == LEGACY_COMPATIBLE_CORE:
        signatures.extend([
            dict(expected, fit_sha=LEGACY_FIT_SHA),
            dict(expected, fit_sha=PREVIOUS_SINGLE_CORE),
        ])
    if manifest.get('signature') not in signatures or set(manifest.get('files', {})) != set(FIT_FILES) or (not all(((folder / k).is_file() and sha(folder / k) == v for k, v in manifest['files'].items()))):
        raise RuntimeError('Fit cache mismatch: preserve and use a clean fit folder: ' + str(folder))
    return manifest



def reuse_fit(source, destination, expected):
    if (destination / 'fit.json').exists() or not (source / 'fit.json').is_file():
        return
    validate_fit_cache(source, expected)
    destination.mkdir(parents=True, exist_ok=True)
    for name in FIT_FILES:
        shutil.copy2(source / name, destination / name)
    # Publish the manifest last; incomplete copies are not accepted as caches.
    shutil.copy2(source / 'fit.json', destination / 'fit.tmp')
    (destination / 'fit.tmp').replace(destination / 'fit.json')
    validate_fit_cache(destination, expected)
    print('  Reused verified fit:', source, flush=True)


# Scalar reference simulation


def validate_arrays(*arrays):
    arrays = tuple(
        np.asarray(array, dtype=np.float64)
        for array in arrays
    )

    for array in arrays:
        if array.ndim != 1:
            raise ValueError("Input arrays must be one-dimensional.")

        if array.size == 0:
            raise ValueError("Input arrays must not be empty.")

        if not np.isfinite(array).all():
            raise ValueError("Input arrays must contain finite values.")

    if any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("Input arrays must have the same shape.")

    return arrays


def validate_threshold(threshold):
    if not np.isscalar(threshold):
        raise ValueError("Threshold must be a scalar.")

    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Threshold must be finite and nonnegative.")


def normal_cdf(x, mean=0.0, std=1.0):
    if not all(np.isscalar(value) for value in (x, mean, std)):
        raise ValueError("CDF inputs must be scalars.")

    x = float(x)
    mean = float(mean)
    std = float(std)

    if not np.isfinite([x, mean, std]).all():
        raise ValueError("CDF inputs must be finite.")

    if std < 0:
        raise ValueError("Standard deviation must be nonnegative.")

    if std == 0:
        return 1.0 if x >= mean else 0.0

    z = ((x - mean) / std) / sqrt(2.0)

    return 0.5 * erfc(-z)


def compute_failure_probability(mean_pred, std_pred, threshold):
    mean_pred, std_pred = validate_arrays(mean_pred, std_pred)

    validate_threshold(threshold)

    if np.any(std_pred < 0):
        raise ValueError("Standard deviations must be nonnegative.")

    probabilities = []

    for mean, std in zip(mean_pred, std_pred):
        probability = normal_cdf(
            threshold,
            mean=mean,
            std=std,
        )
        probabilities.append(probability)

    return np.array(probabilities, dtype=np.float64)


def compute_empirical_failure_probability(all_predictions, threshold):
    all_predictions = np.asarray(
        all_predictions,
        dtype=np.float64,
    )

    validate_threshold(threshold)

    if all_predictions.ndim != 2:
        raise ValueError("MC predictions must be two-dimensional.")

    if all_predictions.shape[0] < 2 or all_predictions.shape[1] == 0:
        raise ValueError("At least two MC iterations are required.")

    if not np.isfinite(all_predictions).all():
        raise ValueError("MC predictions must contain finite values.")

    return np.mean(
        all_predictions <= threshold,
        axis=0,
    )


def _to_numpy(values):
    return np.asarray(values, dtype=float)


def _validate_arrays(*values):
    arrays = tuple(_to_numpy(value) for value in values)
    if any(a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("Expected non-empty finite one-dimensional arrays.")
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Array lengths must match.")
    return arrays


def _validate_nonnegative(value):
    if not np.isscalar(value) or not np.isfinite(value) or value < 0:
        raise ValueError("Expected a finite non-negative scalar.")


def _validate_predictions(mean_pred, std_pred, threshold):
    mean_pred, std_pred = _validate_arrays(mean_pred, std_pred)
    _validate_nonnegative(threshold)
    if np.any(std_pred < 0):
        raise ValueError("Standard deviation must be non-negative.")
    return mean_pred, std_pred


def _validate_mc_predictions(all_predictions, num_samples=None):
    predictions = np.asarray(all_predictions, dtype=float)
    if (predictions.ndim != 2 or predictions.shape[0] < 2
            or predictions.shape[1] == 0 or not np.all(np.isfinite(predictions))):
        raise ValueError("Expected finite MC predictions with shape (K, N), K >= 2.")
    if num_samples is not None and predictions.shape[1] != num_samples:
        raise ValueError("MC prediction sample count must match.")
    return predictions


def expected_empirical_excess_rul_above_threshold(
    all_predictions,
    threshold,
):
    _validate_nonnegative(threshold)
    predictions = _validate_mc_predictions(all_predictions)

    result = np.maximum(
        predictions - threshold,
        0.0,
    ).mean(axis=0)

    if not np.all(np.isfinite(result)):
        raise ValueError("Non-finite expected excess RUL.")

    return result


def _normal_cdf(x, mean=0.0, std=1.0):
    if std == 0:
        return 1.0 if x >= mean else 0.0

    return 0.5 * erfc(
        -((x - mean) / std) / sqrt(2.0)
    )


def _normal_pdf(z):
    return exp(-0.5 * z * z) / sqrt(2.0 * pi)


def expected_excess_rul_above_threshold(
    mean_pred,
    std_pred,
    threshold,
):
    """Estimate the expected RUL above the maintenance threshold."""

    mean_pred, std_pred = _validate_predictions(
        mean_pred,
        std_pred,
        threshold,
    )

    expected_excess = []

    for mean, std in zip(mean_pred, std_pred):

        if std == 0:
            value = max(mean - threshold, 0.0)

        else:
            z = (mean - threshold) / std

            density = _normal_pdf(z)
            probability = _normal_cdf(z)

            value = (
                std * density
                + (mean - threshold) * probability
            )

            value = max(value, 0.0)

        expected_excess.append(value)

    result = np.array(expected_excess)

    if not np.all(np.isfinite(result)):
        raise ValueError("Non-finite expected excess RUL.")

    return result


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative.')
    return float(value)


def _interval(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError('Inspection interval must be a positive integer.')
    return int(value)


def _probability(value, name):
    value = _nonnegative(value, name)
    if value > 1:
        raise ValueError(f'{name} must be between zero and one.')
    return value


def _distribution(mean_pred, std_pred, all_predictions, probability_method):
    mean = np.array([float(mean_pred)])
    std = np.array([_nonnegative(std_pred, 'std_pred')])
    if not np.isfinite(mean).all():
        raise ValueError('mean_pred must be finite.')
    if probability_method == 'gaussian':
        return (lambda t: float(compute_failure_probability(mean, std, t)[0]),
                lambda t: float(expected_excess_rul_above_threshold(mean, std, t)[0]))
    if probability_method == 'empirical':
        draws = np.asarray(all_predictions, dtype=float)
        if draws.ndim != 1 or draws.size < 2 or not np.isfinite(draws).all():
            raise ValueError('Expected at least two finite draws for one engine.')
        draws = draws[:, None]
        return (lambda t: float(compute_empirical_failure_probability(draws, t)[0]),
                lambda t: float(expected_empirical_excess_rul_above_threshold(draws, t)[0]))
    raise ValueError('Unknown probability method.')


def evaluate_deferral(mean_pred, std_pred, interval, threshold=30,
                      preventive_cost=25., failure_cost=100., inspection_cost=1.,
                      lost_life_cost=.5, all_predictions=None,
                      probability_method='gaussian'):
    interval = _interval(interval)
    threshold = _nonnegative(threshold, 'threshold')
    cp, cf, ci, cl = [_nonnegative(v, n) for v, n in zip(
        (preventive_cost, failure_cost, inspection_cost, lost_life_cost),
        ('preventive_cost', 'failure_cost', 'inspection_cost', 'lost_life_cost'))]
    probability, excess = _distribution(mean_pred, std_pred, all_predictions, probability_method)
    risk = probability(interval)
    l0 = excess(threshold)
    ld = excess(threshold + interval)
    maintain = ci + cp + cl * l0
    wait = ci + cf * risk + (ci + cp) * (1 - risk) + cl * ld
    gain = cl * (l0 - ld) - ci - (cf - cp - ci) * risk
    if not np.isfinite([maintain, wait, gain]).all():
        raise ValueError('Nonfinite expected cost.')
    return {'interval': interval, 'failure_probability': risk,
            'excess_now': l0, 'excess_after_wait': ld,
            'expected_maintain_cost': maintain, 'expected_wait_cost': wait,
            'edg': gain, 'edg_per_cycle': gain / interval}


def sequential_decision(mean_pred, std_pred, policy, fixed_interval=10,
                        candidate_intervals=(1, 5, 10, 20), threshold=30,
                        alpha=.8, risk_limit=.05, preventive_cost=25.,
                        failure_cost=100., inspection_cost=1., lost_life_cost=.5,
                        all_predictions=None, probability_method='gaussian'):
    if policy not in ('S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9'):
        raise ValueError('Unknown sequential policy.')
    threshold = _nonnegative(threshold, 'threshold')
    alpha = _probability(alpha, 'alpha')
    risk_limit = _probability(risk_limit, 'risk_limit')
    fixed_interval = _interval(fixed_interval)
    method = {'S4': 'gaussian', 'S5': 'empirical'}.get(policy, probability_method)
    probability, _ = _distribution(mean_pred, std_pred, all_predictions, method)
    intervals = (fixed_interval,)
    if policy in ('S8', 'S9'):
        intervals = tuple(sorted(set(_interval(v) for v in candidate_intervals)))
        if not intervals:
            raise ValueError('At least one candidate interval is required.')
    rows = [evaluate_deferral(mean_pred, std_pred, d, threshold,
                             preventive_cost, failure_cost, inspection_cost,
                             lost_life_cost, all_predictions, method) for d in intervals]
    selected = None
    if policy == 'S3':
        if mean_pred > threshold:
            selected = rows[0]
    elif policy in ('S4', 'S5'):
        if probability(threshold) < alpha:
            selected = rows[0]
    else:
        feasible = [r for r in rows if r['edg'] > 0 and
                    (policy == 'S6' or r['failure_probability'] <= risk_limit)]
        if feasible:
            if policy == 'S9':
                selected = max(feasible, key=lambda r: (r['edg_per_cycle'], -r['interval']))
            else:
                selected = max(feasible, key=lambda r: r['interval'])
    return {'policy': policy, 'probability_method': method,
            'action': 'WAIT' if selected is not None else 'MAINTAIN',
            'interval': selected['interval'] if selected is not None else 0,
            'selected': selected, 'candidates': rows}


def validate_trajectory(cycles, mean_pred, std_pred,
                        failure_cycle, all_predictions):

    cycles = np.asarray(cycles)
    mean = np.asarray(mean_pred, dtype=float)
    std = np.asarray(std_pred, dtype=float)

    if cycles.ndim != 1 or len(cycles) == 0:
        raise ValueError("Empty or invalid trajectory.")

    if cycles.dtype.kind not in "iu":
        raise ValueError("Cycles must be integers.")

    if isinstance(failure_cycle, bool) or not isinstance(
        failure_cycle, Integral
    ):
        raise ValueError("Failure cycle must be an integer.")

    start = int(cycles[0])
    end = int(failure_cycle)

    if start < 1 or end <= start:
        raise ValueError("Invalid trajectory boundaries.")

    if not np.array_equal(cycles, np.arange(start, end)):
        raise ValueError("Incomplete trajectory.")

    if mean.shape != cycles.shape or std.shape != cycles.shape:
        raise ValueError("Prediction shape mismatch.")

    for values in (mean, std):
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid predictions.")

    draws = None

    if all_predictions is not None:
        draws = np.asarray(all_predictions, dtype=float)

        if draws.ndim != 2:
            raise ValueError("Invalid MC prediction dimensions.")

        if draws.shape[0] < 2 or draws.shape[1] != len(cycles):
            raise ValueError("Invalid MC prediction shape.")

        if not np.isfinite(draws).all() or (draws < 0).any():
            raise ValueError("Invalid MC predictions.")

    return start, end, mean, std, draws


def compute_oracle(start, end, intervals, threshold,
                   cp, cf, ci, cl):

    # Minimum inspection count for each reachable cycle
    steps = {start: 1}
    parent = {}

    for cycle in range(start, end):

        if cycle not in steps:
            continue

        for interval in intervals:

            next_cycle = cycle + interval

            if next_cycle >= end:
                continue

            count = steps[cycle] + 1

            if count < steps.get(next_cycle, np.inf):
                steps[next_cycle] = count
                parent[next_cycle] = cycle

    costs = {
        cycle: count * ci + cp
        + cl * max(end - cycle - threshold, 0)
        for cycle, count in steps.items()
    }

    best_cycle = min(
        costs,
        key=lambda cycle: (costs[cycle], cycle)
    )

    if cf <= costs[best_cycle]:
        return cf, []

    path = [best_cycle]

    while path[-1] != start:
        path.append(parent[path[-1]])

    path.reverse()

    return costs[best_cycle], path


def inspection_record(cycle, action, interval, selected=None):

    return {
        "cycle": cycle,
        "action": action,
        "interval": interval,
        "failure_probability": (
            selected["failure_probability"]
            if selected is not None else np.nan
        ),
        "edg": (
            selected["edg"]
            if selected is not None else np.nan
        )
    }


def simulate_engine(
    cycles,
    mean_pred,
    std_pred,
    failure_cycle,
    policy,
    all_predictions=None,
    fixed_interval=10,
    candidate_intervals=(1, 5, 10, 20),
    threshold=30,
    alpha=0.8,
    risk_limit=0.05,
    preventive_cost=25.0,
    failure_cost=100.0,
    inspection_cost=1.0,
    lost_life_cost=0.5,
    probability_method="gaussian"
):

    start, end, mean, std, draws = validate_trajectory(
        cycles,
        mean_pred,
        std_pred,
        failure_cycle,
        all_predictions
    )

    if policy not in [f"S{i}" for i in range(1, 10)]:
        raise ValueError("Unknown policy.")

    if probability_method not in ("gaussian", "empirical"):
        raise ValueError("Unknown probability method.")

    method = probability_method

    if policy == "S4":
        method = "gaussian"
    elif policy == "S5":
        method = "empirical"

    if policy not in ("S1", "S2"):
        if method == "empirical" and draws is None:
            raise ValueError("Empirical policy requires MC draws.")

    fixed = _interval(fixed_interval)

    intervals = tuple(sorted(set(
        _interval(d) for d in candidate_intervals
    )))

    if not intervals:
        raise ValueError("Empty candidate intervals.")

    threshold = _nonnegative(threshold, "threshold")
    alpha = _probability(alpha, "alpha")
    risk_limit = _probability(risk_limit, "risk_limit")

    cp = _nonnegative(preventive_cost, "preventive_cost")
    cf = _nonnegative(failure_cost, "failure_cost")
    ci = _nonnegative(inspection_cost, "inspection_cost")
    cl = _nonnegative(lost_life_cost, "lost_life_cost")

    oracle_intervals = sorted(set(intervals + (fixed,)))

    oracle_cost, oracle_path = compute_oracle(
        start, end, oracle_intervals,
        threshold, cp, cf, ci, cl
    )

    history = []
    cycle = start
    maintained = False

    # Reactive policy
    if policy == "S1":
        cycle = end

    # Perfect-information oracle
    elif policy == "S2":

        if not oracle_path:
            cycle = end

        else:

            for a, b in zip(oracle_path, oracle_path[1:]):

                history.append(
                    inspection_record(a, "WAIT", b - a)
                )

            cycle = oracle_path[-1]
            maintained = True

            history.append(
                inspection_record(cycle, "MAINTAIN", 0)
            )

    # Predictive maintenance policies
    else:

        while cycle < end:

            i = cycle - start

            result = sequential_decision(
                mean_pred=mean[i],
                std_pred=std[i],
                policy=policy,
                fixed_interval=fixed,
                candidate_intervals=intervals,
                threshold=threshold,
                alpha=alpha,
                risk_limit=risk_limit,
                preventive_cost=cp,
                failure_cost=cf,
                inspection_cost=ci,
                lost_life_cost=cl,
                all_predictions=(
                    draws[:, i] if draws is not None else None
                ),
                probability_method=method
            )

            action = result["action"]
            interval = result["interval"]

            history.append(
                inspection_record(
                    cycle,
                    action,
                    interval,
                    result["selected"]
                )
            )

            if action == "MAINTAIN":
                maintained = True
                break

            cycle = min(cycle + interval, end)

    # Realized lifetime cost
    failed = not maintained
    inspection_count = len(history)

    maintenance_rul = end - cycle if maintained else np.nan

    inspection_total = inspection_count * ci
    preventive_total = cp if maintained else 0.0
    failure_total = cf if failed else 0.0

    early_loss = (
        cl * max(maintenance_rul - threshold, 0)
        if maintained else 0.0
    )

    total_cost = (
        inspection_total
        + preventive_total
        + failure_total
        + early_loss
    )

    waits = [
        h["interval"] for h in history
        if h["action"] == "WAIT"
    ]

    return {
        "policy": policy,
        "probability_method": (
            "none" if policy in ("S1", "S2") else method
        ),
        "start_cycle": start,
        "terminal_cycle": cycle,
        "maintained": maintained,
        "failed": failed,
        "maintenance_rul": maintenance_rul,
        "operating_cycles": cycle - start,
        "inspection_count": inspection_count,
        "inspection_cost_total": inspection_total,
        "preventive_cost_total": preventive_total,
        "failure_cost_total": failure_total,
        "early_loss_cost_total": early_loss,
        "total_cost": total_cost,
        "oracle_cost": oracle_cost,
        "maintenance_regret": total_cost - oracle_cost,
        "mean_inspection_interval": (
            float(np.mean(waits)) if waits else np.nan
        ),
        "history": history
    }


# Sequential policies without execution delay

D=np.array([1,5,10,20])
SCENARIOS={'base':(30,100),'no_allowance':(0,100),'low_failure_cost':(30,50),'stress':(0,50)}


def base_surface(draws, method, b, cf, scale=1.0):
    mu = draws.mean(0)
    sd = draws.std(0) * scale

    def moments(h):
        if method == 'empirical':
            return ((draws <= h).mean(0), np.maximum(draws - h, 0).mean(0))
        u = mu - h
        z = u / np.where(sd > 0, sd, 1.0)
        return (np.where(sd > 0, ndtr(-z), u <= 0), np.where(sd > 0, u * ndtr(z) + sd * np.exp(-z * z / 2) / np.sqrt(2 * np.pi), np.maximum(u, 0)))
    prob, excess = moments(30)
    p = np.column_stack([moments(d)[0] for d in D])
    g = 0.5 * (moments(b)[1][:, None] - np.column_stack([moments(b + d)[1] for d in D])) - 1 - (cf - 26) * p
    # z is strictly increasing in survival confidence. Handle zero spread with finite scores.
    z = (mu[:, None] - D) / np.maximum(sd[:, None], 1e-10)
    return (mu, sd, prob, p, g, z)


def base_walk(e, rule, fixed=10, risk=0.05, q=-np.inf, trace=None):
    mu, sd, prob, p, g, z = e
    j = vis = 0
    stop = len(mu)
    pivot = np.inf
    psum = 0.0
    brier = 0.0
    elapsed = 0
    while j < stop:
        vis += 1
        if rule in ('S3', 'S4', 'S5', 'S6', 'S7'):
            ix = {1: 0, 5: 1, 10: 2, 20: 3}[fixed]
            yes = {'S3': mu[j] > 30, 'S4': prob[j] < 0.8, 'S5': prob[j] < 0.8, 'S6': g[j, ix] > 0, 'S7': g[j, ix] > 0 and p[j, ix] <= risk}[rule]
            if not yes:
                ix = -1
        else:
            ix = -1
            best = 0.0
            for h, d in enumerate(D):
                if g[j, h] <= 0:
                    continue
                if rule in ('S8', 'S9', 'BestRisk') and p[j, h] > risk:
                    continue
                if rule == 'Path' and z[j, h] <= q:
                    continue
                value = d if rule == 'S8' else g[j, h] / d if rule == 'S9' else g[j, h]
                if value > best:
                    best = value
                    ix = h
        delta = int(D[ix]) if ix >= 0 else 0
        if trace is not None:
            trace.append((j + 30, mu[j], sd[j], prob[j], delta, p[j, ix] if delta else np.nan, g[j, ix] if delta else np.nan, int(j + delta >= stop)))
        if not delta:
            break
        pivot = min(pivot, z[j, ix])
        elapsed += delta
        psum += p[j, ix]
        brier += (p[j, ix] - int(j + delta >= stop)) ** 2
        j += delta
    return (int(j >= stop), vis, max(stop - j, 0), pivot, psum, brier, elapsed)


def base_path_score(e):
    # right endpoint of the last failing threshold region, strict inclusion z > q
    q = 0.0
    last = -np.inf
    reversal = False
    safe = False
    while np.isfinite(q):
        f, _, _, h, *_ = base_walk(e, 'Path', q=q)
        assert h > q
        if f:
            last = h
            reversal |= safe
        else:
            safe = True
        q = h
    return (last, reversal)


def split_data(path):
    with np.load(path) as a:
        u, y, t, x = (a['unit'], a['y'], a['cycle'], a['draws'].astype(float))
    assert x.shape == (50, len(y)) and np.isfinite(x).all() and (x >= 0).all()
    groups = {}
    for i in np.unique(u):
        sel = u == i
        n = sum(sel)
        assert np.array_equal(t[sel], np.arange(30, 30 + n)) and np.array_equal(y[sel], np.arange(n, 0, -1))
        groups[int(i)] = x[:, sel]
    return groups
@lru_cache(None)


def base_oracle(n,b,cf):
    return compute_oracle(30,30+n,D.tolist(),b,25,cf,1,.5)


def evaluate_base(folder, verify=False):
    cal = split_data(folder / 'calibration.npz')
    test = split_data(folder / 'holdout.npz')
    assert not set(cal) & set(test)
    residual = np.concatenate([np.abs(np.arange(x.shape[1], 0, -1) - x.mean(0)) / np.maximum(x.std(0), 1e-06) for x in cal.values()])
    factor = np.quantile(residual, 0.95, method='inverted_cdf') / ndtri(0.975)
    assert np.isfinite(factor) and factor > 0
    rows = []
    events = []
    cuts = []
    for case, (b, cf) in SCENARIOS.items():
        surfaces = [base_surface(x, 'gaussian', b, cf) for x in cal.values()]
        sc = [base_path_score(e) for e in surfaces]

        def fixed_cost(d):
            values = [base_walk(e, 'S7', d) for e in surfaces]
            return np.mean([v + (cf if f else 25 + 0.5 * max(left - b, 0)) for f, v, left, *_ in values])
        fixed_scores = [fixed_cost(d) for d in D]
        chosen = int(D[np.argmin(fixed_scores)])
        q = max(0.0, sorted([s for s, _ in sc] + [np.inf])[int(np.ceil(0.95 * (len(sc) + 1))) - 1])
        cuts.append([case, len(cal), factor, q, sum((int(v) for _, v in sc)), chosen, *fixed_scores])
        for uid, x in test.items():
            n = x.shape[1]
            oc, path = base_oracle(n, b, cf)

            def emit(label, fail, vis, left, psum=0.0, bs=0.0, elapsed=0):
                waits = vis - (1 - fail)
                total = vis + (cf if fail else 25 + 0.5 * max(left - b, 0))
                assert total >= oc - 1e-08 and 0 <= left <= n and ((left == 0) == bool(fail))
                rows.append([case, uid, label, 30 + n, 30 + n - left, fail, vis, waits, elapsed, left, n - left, 25 * (1 - fail), cf * fail, 0.5 * max(left - b, 0), total, oc, total - oc, psum, bs])
            emit('S1', 1, 0, 0)
            emit('S2', int(not path), len(path), 30 + n - path[-1] if path else 0, elapsed=path[-1] - 30 if path else 0)
            assert rows[-1][-3] == 0
            for method in ('gaussian', 'empirical', 'scaled'):
                if method != 'gaussian' and case != 'base':
                    continue
                e = base_surface(x, method, b, cf, factor if method == 'scaled' else 1.0)
                specs = [('S6', 10, 0.05), ('S7', 10, 0.05), ('S8', 10, 0.05), ('S9', 10, 0.05)]
                if method == 'gaussian':
                    specs += [('S7_cal', chosen, 0.05), ('S3', 10, 0.05), ('S4', 10, 0.05), ('Best', 10, 0.05), ('BestRisk', 10, 0.05), ('Path', 10, 0.05)]
                    if case == 'base':
                        specs += [(r, d, 0.05) for r in ('S3', 'S4', 'S6', 'S7') for d in (1, 5, 20)]
                        specs += [(r, 10, a) for r in ('S7', 'S8', 'S9') for a in (0.01, 0.025, 0.1)]
                elif method == 'empirical':
                    specs += [('S5', d, 0.05) for d in D]
                for rule, d, risk in specs:
                    label = rule + ('_' + method if method != 'gaussian' and rule != 'S5' else '')
                    if d != 10 and rule != 'S7_cal':
                        label += f'_d{d}'
                    if risk != 0.05:
                        label += f'_r{risk:g}'
                    trace = [] if case == 'base' and (d == 10 or rule == 'S7_cal') and (risk == 0.05) else None
                    f, v, l, _, ps, bs, elapsed = base_walk(e, 'S7' if rule == 'S7_cal' else rule, d, risk, q, trace)
                    emit(label, f, v, l, ps, bs, elapsed)
                    if trace is not None:
                        events.extend([[uid, label, *r] for r in trace])
                    if verify and uid == min(test) and (rule in ('S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9')):
                        ref = simulate_engine(np.arange(30, n + 30), e[0], e[1], n + 30, rule, all_predictions=x, fixed_interval=int(d), threshold=b, risk_limit=risk, failure_cost=cf, probability_method='empirical' if method == 'empirical' else 'gaussian')
                        # S3/S4 are only defined for tau=30. Cost allowance b varies independently.
                        if b == 30 or rule not in ('S3', 'S4'):
                            assert (ref['failed'], ref['inspection_count'], ref['total_cost']) == (f, v, rows[-1][-5]), (case, label, uid)
                            if trace is not None:
                                assert [t[4] for t in trace] == [t['interval'] for t in ref['history']]
    return (pd.DataFrame(rows, columns='scenario unit_id policy failure_cycle terminal_cycle failed inspections waits planned_cycles unused_life operating_cycles preventive failure_cost lost_life_cost cost oracle regret predicted_failures brier_sum'.split()), pd.DataFrame(events, columns='unit_id policy cycle mean sd p30 interval p_failure edg failure_before_return'.split()), pd.DataFrame(cuts, columns='scenario n_calibration sigma_factor path_cutoff reversals fixed_selected cost_d1 cost_d5 cost_d10 cost_d20'.split()))


# Execution delay and horizon reliability

DELAYS = (5, 10)
HORIZONS = tuple(sorted(set(D.tolist()) | {int(d + l) for d in D for l in DELAYS}))
CP, CF, CI, CL, B = 25., 100., 1., .5, 30
RISK = .05
ALPHA = .8

# These labels also exist in the zero-delay base scenario.
SPECS = [
    ('S3', 'S3', 'gaussian', 10), ('S4', 'S4', 'gaussian', 10),
    ('S5', 'S5', 'empirical', 10), ('S6', 'S6', 'gaussian', 10),
    ('S7', 'S7', 'gaussian', 10), ('S7_d1', 'S7', 'gaussian', 1),
    ('S7_d5', 'S7', 'gaussian', 5), ('S7_d20', 'S7', 'gaussian', 20),
    ('S7_cal', 'S7', 'gaussian', None), ('S8', 'S8', 'gaussian', 10),
    ('S9', 'S9', 'gaussian', 10), ('Best', 'Best', 'gaussian', 10),
    ('BestRisk', 'BestRisk', 'gaussian', 10), ('Path', 'Path', 'gaussian', 10),
    ('S8_empirical', 'S8', 'empirical', 10), ('S8_scaled', 'S8', 'scaled', 10),
]
N_DELAY_POLICIES = len(SPECS) + 2



def moments(draws, method, scale=1.0):
    mu = draws.mean(axis=0)
    sd = draws.std(axis=0) * scale

    def at(h):
        if method == 'empirical':
            return ((draws <= h).mean(axis=0), np.maximum(draws - h, 0).mean(axis=0))
        u = mu - h
        z = u / np.where(sd > 0, sd, 1.0)
        return (np.where(sd > 0, ndtr(-z), u <= 0), np.where(sd > 0, u * ndtr(z) + sd * np.exp(-z * z / 2) / np.sqrt(2 * np.pi), np.maximum(u, 0)))
    return (mu, sd, at)



def delay_surface(draws, method, delay, scale=1.0):
    mu, sd, at = moments(draws, method, scale)
    p30 = at(30)[0]
    p_l = at(delay)[0] if delay else np.zeros_like(mu)
    p_d = np.column_stack([at(d)[0] for d in D])
    p_dl = np.column_stack([at(d + delay)[0] for d in D])
    l_now = at(B + delay)[1]
    l_wait = np.column_stack([at(B + d + delay)[1] for d in D])
    now = CI + CP + (CF - CP) * p_l + CL * l_now
    wait = CI + CI * (1 - p_d) + CP + (CF - CP) * p_dl + CL * l_wait
    z = (mu[:, None] - D - delay) / np.maximum(sd[:, None], 1e-10)
    return (mu, sd, p30, p_l, p_d, p_dl, now[:, None] - wait, z)



def delay_walk(e, rule, delay, fixed=10, risk=RISK, q=-np.inf, trace=False):
    mu, sd, p30, p_l, p_d, p_dl, g, z = e
    n = len(mu)
    j = visits = waits = planned = 0
    pivot = np.inf
    p_sum = brier = 0.0
    events = []
    while j < n:
        visits += 1
        ix = -1
        if rule in ('S3', 'S4', 'S5', 'S6', 'S7'):
            k = int(np.where(D == fixed)[0][0])
            allowed = {'S3': mu[j] > 30, 'S4': p30[j] < ALPHA, 'S5': p30[j] < ALPHA, 'S6': g[j, k] > 0, 'S7': g[j, k] > 0 and p_dl[j, k] <= risk}[rule]
            if allowed:
                ix = k
        else:
            best = 0.0
            for k, d in enumerate(D):
                if g[j, k] <= 0:
                    continue
                if rule in ('S8', 'S9', 'BestRisk') and p_dl[j, k] > risk:
                    continue
                if rule == 'Path' and z[j, k] <= q:
                    continue
                value = d if rule == 'S8' else g[j, k] / d if rule == 'S9' else g[j, k]
                if value > best:
                    ix, best = (k, value)
        if ix < 0:
            terminal = min(j + delay, n)
            phase = 'execution_delay' if terminal == n else 'none'
            if trace:
                events.append((30 + j, 'MAINTAIN', 0, p_l[j], np.nan, np.nan, np.nan, int(terminal == n)))
            break
        d = int(D[ix])
        waits += 1
        planned += d
        pivot = min(pivot, z[j, ix])
        failure = int(j + d >= n)
        p_sum += p_d[j, ix]
        brier += (p_d[j, ix] - failure) ** 2
        if trace:
            events.append((30 + j, 'WAIT', d, p_l[j], p_d[j, ix], p_dl[j, ix], g[j, ix], failure))
        if failure:
            terminal, phase = (n, 'before_inspection')
            break
        j += d
    return dict(failed=int(terminal == n), inspections=visits, waits=waits, planned_cycles=planned, terminal=terminal, decision=j, phase=phase, pivot=pivot, predicted_failures=p_sum, brier_sum=brier, events=events)



def cost(result, n):
    left = n - result['terminal']
    return result['inspections']*CI + (CF if result['failed'] else CP + CL*max(left-B, 0))



def path_score(e, delay):
    """Last unsafe cutoff; strict z > q at a decision. Infinite means unavoidable."""
    if len(e[0]) <= delay:
        return (np.inf, False)
    q, last, safe, reversal = (0.0, -np.inf, False, False)
    while np.isfinite(q):
        r = delay_walk(e, 'Path', delay, q=q)
        h = r['pivot']
        assert h > q
        if r['failed']:
            last = h
            reversal |= safe
        else:
            safe = True
        q = h
    assert not delay_walk(e, 'Path', delay, q=np.inf)['failed']
    return (last, reversal)


@lru_cache(None)


def delay_oracle(n, delay):
    visits, parent = ({0: 1}, {})
    for j in range(n):
        if j not in visits:
            continue
        for d in D:
            k = j + int(d)
            if k < n and visits[j] + 1 < visits.get(k, np.inf):
                visits[k], parent[k] = (visits[j] + 1, j)
    eligible = {j: CI * v + CP + CL * max(n - j - delay - B, 0) for j, v in visits.items() if j + delay < n}
    if not eligible:
        return (CF, [])
    j = min(eligible, key=lambda j: (eligible[j], j))
    value = eligible[j]
    if CF <= value:
        return (CF, [])
    path = [j]
    while path[-1] != 0:
        path.append(parent[path[-1]])
    return (value, path[::-1])



def reactive(n):
    return dict(failed=1, inspections=0, waits=0, planned_cycles=0, terminal=n, decision=np.nan, phase='reactive', predicted_failures=0.0, brier_sum=0.0, events=[])



def oracle_result(n, delay, path):
    if not path:
        return reactive(n)
    return dict(failed=0, inspections=len(path), waits=len(path) - 1, planned_cycles=path[-1], terminal=path[-1] + delay, decision=path[-1], phase='none', predicted_failures=0.0, brier_sum=0.0, events=[])



def evaluate_delay(folder, scale):
    cal = split_data(folder / 'calibration.npz')
    test = split_data(folder / 'holdout.npz')
    assert not set(cal) & set(test)
    rows, cuts, events = ([], [], [])
    for delay in DELAYS:
        cal_surfaces = [delay_surface(x, 'gaussian', delay) for x in cal.values()]
        fixed_costs = [np.mean([cost(delay_walk(e, 'S7', delay, fixed=int(d)), len(e[0])) for e in cal_surfaces]) for d in D]
        selected = int(D[np.argmin(fixed_costs)])
        scores = [path_score(e, delay) for e in cal_surfaces]
        rank = int(np.ceil((len(scores) + 1) * (1 - RISK)))
        q = max(0.0, sorted([s for s, _ in scores] + [np.inf])[rank - 1])
        cuts.append(dict(delay=delay, n_calibration=len(cal), path_rank=rank, path_cutoff=q, reversals=sum((int(r) for _, r in scores)), immediate_infeasible_cal=sum((len(e[0]) <= delay for e in cal_surfaces)), fixed_selected=selected, **{f'cost_d{d}': v for d, v in zip(D, fixed_costs)}))
        for uid, draws in test.items():
            n = draws.shape[1]
            oc, path = delay_oracle(n, delay)
            cache = {m: delay_surface(draws, m, delay, scale if m == 'scaled' else 1.0) for m in ('gaussian', 'empirical', 'scaled')}
            evaluated = [('S1', reactive(n)), ('S2', oracle_result(n, delay, path))]
            for label, rule, method, d in SPECS:
                result = delay_walk(cache[method], rule, delay, fixed=selected if d is None else d, q=q, trace=label in ('S7_cal', 'S8', 'S9', 'Best', 'BestRisk', 'Path', 'S8_empirical', 'S8_scaled'))
                evaluated.append((label, result))
            for label, r in evaluated:
                left = n - r['terminal']
                total = cost(r, n)
                assert total >= oc - 1e-08 and 0 <= left <= n and ((left == 0) == bool(r['failed']))
                if label == 'S2':
                    assert abs(total - oc) < 1e-08
                before = int(r['phase'] == 'before_inspection')
                pending = int(r['phase'] == 'execution_delay')
                rows.append(dict(delay=delay, unit_id=uid, policy=label, failure_cycle=30 + n, decision_cycle=30 + r['decision'], terminal_cycle=30 + r['terminal'], failed=r['failed'], failure_before_inspection=before, failure_during_delay=pending, failure_phase=r['phase'], inspections=r['inspections'], waits=r['waits'], planned_cycles=r['planned_cycles'], unused_life=left, operating_cycles=r['terminal'], preventive=CP * (1 - r['failed']), failure_cost=CF * r['failed'], lost_life_cost=CL * max(left - B, 0), early_maintenance=int(not r['failed'] and left > B), immediate_infeasible=int(n <= delay), cost=total, oracle=oc, regret=total - oc, predicted_failures=r['predicted_failures'], brier_sum=r['brier_sum']))
                events.extend(((delay, uid, label, *event) for event in r['events']))
    e = pd.DataFrame(events, columns='delay unit_id policy cycle action interval p_execution_now p_before_inspection p_before_intervention edg observed_failure'.split())
    return (pd.DataFrame(rows), e, pd.DataFrame(cuts))



def horizon_diagnostics(folder, scale):
    """All observed pre-failure endpoints; no policy-dependent sampling."""
    test = split_data(folder / 'holdout.npz')
    scores, bins = ([], [])
    lengths = np.array([x.shape[1] for x in test.values()])
    y = np.concatenate([np.arange(n, 0, -1) for n in lengths])
    ids = np.repeat(np.arange(len(lengths)), lengths)
    draws = np.concatenate(list(test.values()), axis=1)
    for method in ('gaussian', 'empirical', 'scaled'):
        mu, _, at = moments(draws, method, scale if method == 'scaled' else 1.0)
        for h in HORIZONS:
            p = at(h)[0]
            event = (y <= h).astype(float)
            for region, mask in [('all', np.ones(len(y), dtype=bool)), ('near_predicted_horizon', abs(mu - h) <= 10)]:
                a, b, i = (p[mask], event[mask], ids[mask])
                if len(a) == 0:
                    continue
                sq = (a - b) ** 2
                counts = np.bincount(i, minlength=len(lengths))
                bs = np.bincount(i, weights=sq, minlength=len(lengths))
                j = np.minimum((a * 10).astype(int), 9)
                count = np.bincount(j, minlength=10)
                pp = np.bincount(j, weights=a, minlength=10)
                ee = np.bincount(j, weights=b, minlength=10)
                scores.append(dict(method=method, horizon=h, region=region, n_windows=len(a), n_engines=int((counts > 0).sum()), probability_mean=a.mean(), event_frequency=b.mean(), brier=sq.mean(), brier_engine_macro=(bs[counts > 0] / counts[counts > 0]).mean(), ece=abs(pp - ee).sum() / len(a)))
                bins.extend((dict(method=method, horizon=h, region=region, bin=k, count=int(count[k]), probability_sum=pp[k], event_sum=ee[k]) for k in range(10)))
    return (pd.DataFrame(scores), pd.DataFrame(bins))


# Paired statistics and baseline reporting

@lru_cache(None)


def weights(n, b, seed):
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=b) / n


def paired(x, b):
    ns, ne = x.shape
    sw = weights(ns, b, 101)
    ew = weights(ne, b, 202)
    sd = x.mean(1)
    se = x.mean(0)
    # Exact conditional two-sided signed-rank permutation, zeros removed, midranks doubled.
    v = sd[sd != 0]
    ranks = (rankdata(abs(v)) * 2).astype(int)
    pmf = np.array([1.0])
    for r in ranks:
        pmf = (np.pad(pmf, (r, 0)) + np.pad(pmf, (0, r))) / 2
    w = ranks[v > 0].sum()
    tot = ranks.sum()
    p = pmf[abs(2 * np.arange(len(pmf)) - tot) >= abs(2 * w - tot)].sum()
    out = dict(delta=x.mean(), n_seed=ns, n_engine=ne, wins=sum(sd < 0), ties=sum(sd == 0), losses=sum(sd > 0), signed_rank_effect=(2 * w - tot) / tot if tot else 0.0, p_raw=p)
    for label, a in [('seed', sw @ sd), ('engine', ew @ se), ('crossed', np.einsum('bi,ij,bj->b', sw, x, ew))]:
        out[label + '_low'], out[label + '_high'] = np.quantile(a, [0.025, 0.975])
    return out


def report(x, out, full, bootstrap=10000):
    keys = ['dataset', 'model', 'loss', 'scenario', 'policy']
    assert not x.duplicated(keys + ['unit_id', 'seed']).any()
    base = x[x.scenario == 'base']
    met = 'cost failed inspections regret operating_cycles unused_life preventive failure_cost lost_life_cost'.split()
    s = x.groupby(keys + ['seed'])[met].mean().reset_index()
    s.to_csv(out / 'seed_metrics.csv', index=False)
    summary = s.groupby(keys)[met].agg(['mean', 'std', 'median']).reset_index()
    summary.columns = ['_'.join(k).rstrip('_') for k in summary.columns]
    summary.to_csv(out / 'summary.csv', index=False)
    exposure = x.groupby(keys)[['failed', 'waits', 'predicted_failures', 'brier_sum', 'planned_cycles']].sum()
    for k in ['failed', 'predicted_failures', 'brier_sum', 'planned_cycles']:
        exposure[k + '_per_wait'] = exposure[k] / exposure.waits.replace(0, np.nan)
    exposure.loc[exposure.index.get_level_values('policy').isin(['S1', 'S2']), :] = np.nan
    exposure.to_csv(out / 'wait_risk.csv')
    comp = []
    for (ds, m), g in base.groupby(['dataset', 'model']):
        for metric in ['cost', 'failed', 'inspections']:
            mat = g.pivot(index=['seed', 'unit_id'], columns=['loss', 'policy'], values=metric)
            assert not mat.isna().any().any()
            pairs = [('weighted_mse', a, 'weighted_mse', b) for a, b in [('S7', 'S6'), ('S8', 'S7'), ('S9', 'S8'), ('S8', 'S7_d20'), ('S8', 'S7_cal'), ('S9', 'S7_cal'), ('S8', 'S3'), ('S8', 'S4'), ('S8', 'S5'), ('S6', 'S3'), ('S6', 'S4'), ('S8_scaled', 'S8'), ('S8_empirical', 'S8'), ('Path', 'Best'), ('Path', 'BestRisk'), ('BestRisk', 'Best')]]
            if full:
                pairs += [('weighted_mse', a, l, a) for a in ('S7', 'S8', 'S9') for l in ('mse', 'huber')]
            for la, a, lb, b in pairs:
                v = (mat[la, a] - mat[lb, b]).unstack().values
                assert np.isfinite(v).all()
                row = dict(dataset=ds, model=m, scenario='base', metric=metric, left=la + '/' + a, right=lb + '/' + b)
                if full:
                    row.update(paired(v, bootstrap))
                else:
                    row.update(delta=v.mean(), n_seed=len(v), n_engine=v.shape[1])
                comp.append(row)
    for (ds, m, case), g in x.query("scenario!='base' and loss=='weighted_mse'").groupby(['dataset', 'model', 'scenario']):
        for metric in ['cost', 'failed', 'inspections']:
            mat = g.pivot(index=['seed', 'unit_id'], columns='policy', values=metric)
            for a, b in [('Path', 'Best'), ('Path', 'BestRisk'), ('S8', 'S7_cal'), ('S9', 'S7_cal')]:
                v = (mat[a] - mat[b]).unstack().values
                row = dict(dataset=ds, model=m, scenario=case, metric=metric, left='weighted_mse/' + a, right='weighted_mse/' + b)
                if full:
                    row.update(paired(v, bootstrap))
                else:
                    row.update(delta=v.mean(), n_seed=len(v), n_engine=v.shape[1])
                comp.append(row)
    c = pd.DataFrame(comp)
    if full:
        p = c.p_raw.values
        order = np.argsort(p)
        adj = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
        c.loc[order, 'p_holm'] = adj
    c.to_csv(out / 'paired.csv', index=False)
    view = summary.query("scenario=='base' and loss=='weighted_mse' and policy in ['S1','S2','S3','S4','S5','S6','S7','S7_cal','S7_d20','S8','S9','Best','BestRisk','Path']")
    view.to_csv(out / 'table10.csv', index=False)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout='constrained')
    for ax, ((ds, m), g) in zip(axes.flat, view.groupby(['dataset', 'model'])):
        labels = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S7_cal', 'S8', 'S9', 'BestRisk', 'Path']
        g = g.set_index('policy').loc[labels]
        ax.bar(g.index, g.cost_mean, color=['#999999', '#97abbc'] + ['#285477'] * 5 + ['#a67828'] + ['#04836e'] * 2 + ['#725296'] * 2)
        ax.tick_params(axis='x', labelrotation=50, labelsize=8)
        ax.set_title(ds + ' / ' + m.upper())
        ax.set_ylabel('Cost per engine')
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=0.25)
    fig.savefig(out / 'cost.pdf')
    plt.close(fig)


# Delay reporting

KEYS = ['dataset', 'model', 'loss', 'delay', 'policy']
METRICS = ['cost', 'failed', 'inspections', 'regret', 'operating_cycles',
           'unused_life', 'preventive', 'failure_cost', 'lost_life_cost',
           'early_maintenance', 'failure_before_inspection', 'failure_during_delay']



def holm(frame):
    p = frame.p_raw.to_numpy()
    order = np.argsort(p)
    frame.loc[order, 'p_holm'] = np.minimum(
        1, np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))



def report_delay(delay_data, baseline, out, full, bootstrap=10000):
    assert not delay_data.duplicated(KEYS + ['seed', 'unit_id']).any()
    s = delay_data.groupby(KEYS + ['seed'])[METRICS].mean().reset_index()
    s.to_csv(out / 'delay_seed_metrics.csv', index=False)
    summary = s.groupby(KEYS)[METRICS].agg(['mean', 'std', 'median']).reset_index()
    summary.columns = ['_'.join(k).rstrip('_') for k in summary.columns]
    summary.to_csv(out / 'delay_summary.csv', index=False)
    exposure = delay_data.groupby(KEYS)[['failure_before_inspection', 'failure_during_delay', 'waits', 'predicted_failures', 'brier_sum']].sum()
    for c in ['failure_before_inspection', 'predicted_failures', 'brier_sum']:
        exposure[c + '_per_wait'] = exposure[c] / exposure.waits.replace(0, np.nan)
    # Oracle and reactive have no predicted next-inspection risk.
    exposure.loc[exposure.index.get_level_values('policy').isin(['S1', 'S2']), ['failure_before_inspection_per_wait', 'predicted_failures_per_wait', 'brier_sum_per_wait']] = np.nan
    exposure.to_csv(out / 'delay_wait_risk.csv')
    old = baseline.query("scenario=='base'").copy()
    old['delay'] = 0
    costs = ['dataset', 'model', 'loss', 'seed', 'unit_id', 'delay', 'policy', 'cost', 'failed', 'inspections']
    combined = pd.concat([old[costs], delay_data[costs]], ignore_index=True)
    rows = []
    for (ds, m), g in combined.groupby(['dataset', 'model']):
        for metric in ['cost', 'failed', 'inspections']:
            mat = g.pivot(index=['seed', 'unit_id'], columns=['loss', 'delay', 'policy'], values=metric)

            def compare(la, da, a, lb, db, b, family):
                v = (mat[la, da, a] - mat[lb, db, b]).unstack().to_numpy()
                assert np.isfinite(v).all()
                row = dict(dataset=ds, model=m, metric=metric, family=family, left=f'{la}/{a}/L{da}', right=f'{lb}/{b}/L{db}')
                if full:
                    row.update(paired(v, bootstrap))
                else:
                    row.update(delta=v.mean(), n_seed=len(v), n_engine=v.shape[1])
                rows.append(row)
            for d in sorted(delay_data.delay.unique()):
                for a, b in [('S8', 'S7_cal'), ('S9', 'S7_cal'), ('Path', 'BestRisk'), ('Path', 'Best'), ('BestRisk', 'Best'), ('S8_scaled', 'S8'), ('S8_empirical', 'S8'), ('S7', 'S6')]:
                    compare('weighted_mse', d, a, 'weighted_mse', d, b, 'policy_at_delay')
                for a in ('S7_cal', 'S8', 'S9', 'BestRisk', 'Path'):
                    compare('weighted_mse', d, a, 'weighted_mse', 0, a, 'delay_vs_zero')
                if full:
                    for a in ('S8', 'Path'):
                        for l in ('mse', 'huber'):
                            compare('weighted_mse', d, a, l, d, a, 'loss_at_delay')
    contrasts = pd.DataFrame(rows)
    if full:
        # Separate, explicitly exploratory delay-analysis family.
        holm(contrasts)
    contrasts.to_csv(out / 'delay_paired.csv', index=False)
    baseline_view = baseline.query("scenario=='base'").copy()
    baseline_view['delay'] = 0
    baseline_view['early_maintenance'] = ((baseline_view.failed == 0) & (baseline_view.unused_life > 30)).astype(int)
    baseline_view['failure_before_inspection'] = ((baseline_view.failed == 1) & ~baseline_view.policy.isin(['S1', 'S2'])).astype(int)
    baseline_view['failure_during_delay'] = 0
    view = pd.concat([baseline_view[KEYS + ['seed', 'unit_id'] + METRICS], delay_data[KEYS + ['seed', 'unit_id'] + METRICS]])
    view = view[view.policy.isin(['S1', 'S2', 'S7_cal', 'S8', 'S9', 'Best', 'BestRisk', 'Path', 'S8_scaled', 'S8_empirical'])]
    view = view.query("loss=='weighted_mse'").groupby(KEYS + ['seed'])[METRICS].mean().groupby(KEYS).mean().reset_index()
    view.to_csv(out / 'delay_table.csv', index=False)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(10, 6), layout='constrained')
    colors = {'S7_cal': '#a67828', 'S8': '#04836e', 'S9': '#285477', 'BestRisk': '#725296', 'Path': '#c85748'}
    a = view.groupby(['dataset', 'delay', 'policy'])[['cost', 'failed']].mean().reset_index()
    for i, (ds, g) in enumerate(a.groupby('dataset')):
        for pol, col in colors.items():
            z = g[g.policy == pol].sort_values('delay')
            ax[i, 0].plot(z.delay, z.cost, marker='o', label=pol, color=col)
            ax[i, 1].plot(z.delay, 100 * z.failed, marker='o', label=pol, color=col)
        ax[i, 0].set_ylabel(ds + ' | Cost per engine')
        ax[i, 1].set_ylabel(ds + ' | Failure rate (%)')
        for sink in ax[i]:
            sink.set_xlabel('Execution delay (cycles)')
            sink.set_xticks(sorted(g.delay.unique()))
            sink.grid(alpha=0.25)
    ax[0, 0].legend(fontsize=8, ncol=2)
    fig.savefig(out / 'delay_cost_risk.pdf')
    plt.close(fig)



def report_horizons(scores, bins, out):
    keys = ['dataset', 'model', 'loss', 'method', 'horizon', 'region']
    scores.to_csv(out / 'horizon_risk_by_seed.csv', index=False)
    cols = ['n_windows', 'n_engines', 'probability_mean', 'event_frequency', 'brier', 'brier_engine_macro', 'ece']
    s = scores.groupby(keys)[cols].agg(['mean', 'std']).reset_index()
    s.columns = ['_'.join(k).rstrip('_') for k in s.columns]
    s.to_csv(out / 'horizon_risk_summary.csv', index=False)
    r = bins.groupby(keys + ['bin'])[['count', 'probability_sum', 'event_sum']].sum().reset_index()
    denom = r['count'].replace(0, np.nan)
    r['mean_probability'] = r.probability_sum / denom
    r['event_frequency'] = r.event_sum / denom
    r.to_csv(out / 'horizon_reliability.csv', index=False)


# Checks


def check_base(include_network=True):
    for ds in HASH:
        sets, meta = data(ds)
        assert len(meta['groups']['holdout']) == (20 if ds == 'FD001' else 50)
        for x, y, u, t in sets.values():
            assert x.shape[1] == 30 and t.min() == 30 and np.isfinite(x).all()
    x = np.full((50, 10), 100.0)
    assert base_walk(base_surface(x, 'gaussian', 30, 100), 'S3')[:3] == (1, 1, 0)
    assert base_walk(base_surface(x * 0, 'empirical', 30, 100), 'S5')[:3] == (0, 1, 10)
    for n in range(1, 45):
        costs = [100.0]

        def search(t, count):
            costs.append(25 + count + 0.5 * max(0, n - t - 30))
            for d in D:
                if t + d < n and count < 4:
                    search(t + d, count + 1)
        search(0, 1)
        assert min(costs) == base_oracle(n, 30, 100)[0]
    rng = np.random.default_rng(90)
    for _ in range(12):
        x = np.maximum(0, rng.normal(np.linspace(80, 0, 84), 10, (50, 84)))
        e = base_surface(x, 'gaussian', 0, 50)
        vals = np.unique(np.r_[0.0, e[-1][(e[-1] > 0) & (e[-2] > 0)]])
        ref = max([h for q, h in zip(vals, vals[1:]) if base_walk(e, 'Path', q=q)[0]], default=-np.inf)
        assert ref == base_path_score(e)[0]
        for method in ('gaussian', 'empirical'):
            e = base_surface(x, method, 30, 100)
            for rule in ['S6', 'S7', 'S8', 'S9']:
                f, v, l, *_ = base_walk(e, rule)
                r = simulate_engine(np.arange(30, 114), e[0], e[1], 114, rule, all_predictions=x, probability_method=method)
                assert (f, v, l) == (r['failed'], r['inspection_count'], 114 - r['terminal_cycle'])
    x = np.arange(1.0, 21)
    x[::3] *= -1
    assert abs(paired(x[:, None], 500)['p_raw'] - wilcoxon(x, method='exact').pvalue) < 1e-08
    assert paired(np.zeros((20, 50)), 1000)['p_raw'] == 1.0
    if include_network:
        load_training_dependencies()
        for m, l in itertools.product(MODELS, LOSSES):
            pred = get_model(m, 3, dropout=0.3)(torch.zeros((2, 30, 3)))
            assert pred.shape == (2,)
    print('PASS | data split, windows, boundaries, oracle, path score, reference simulation, statistics' + (', network shapes' if include_network else ''))



def check_delay():
    rng = np.random.default_rng(12)
    draws = np.maximum(rng.normal(np.linspace(90, 1, 120), 7, (50, 120)), 0)
    for m in ('gaussian', 'empirical', 'scaled'):
        factor = 2.0 if m == 'scaled' else 1.0
        old = base_surface(draws, m, B, CF, factor)
        new = delay_surface(draws, m, 0, factor)
        np.testing.assert_allclose(new[4], old[3], atol=1e-12)
        np.testing.assert_allclose(new[6], old[4], atol=1e-12)
        np.testing.assert_allclose(new[7], old[5], atol=1e-12)
        for rule in ('S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'Best', 'BestRisk', 'Path'):
            a = base_walk(old, rule, q=0)
            b = delay_walk(new, rule, 0, q=0)
            assert (a[0], a[1], a[2]) == (b['failed'], b['inspections'], len(draws.T) - b['terminal'])
            np.testing.assert_allclose(a[4:7], [b['predicted_failures'], b['brier_sum'], b['planned_cycles']])
    # Known alive at the current visit; failure at the scheduled intervention wins ties.
    for n in (5, 6, 10, 11):
        a = delay_surface(np.zeros((50, n)), 'empirical', 5)
        r = delay_walk(a, 'S3', 5)
        assert r['failed'] == int(n <= 5) and r['terminal'] == min(n, 5) and (r['inspections'] == 1)
        assert cost(r, n) == CI + (CF if n <= 5 else CP + CL * max(n - 5 - B, 0))
    # Pending failure must not be counted as a failure in the previous wait.
    a = delay_surface(np.r_[np.full((50, 10), 100.0),].reshape(50, 10), 'empirical', 5)
    r = delay_walk(a, 'S3', 5)
    assert r['phase'] == 'before_inspection' and r['failed'] == 1 and (r['waits'] == 1)
    a = np.concatenate([np.full((50, 10), 100.0), np.zeros((50, 5))], axis=1)
    r = delay_walk(delay_surface(a, 'empirical', 5), 'S3', 5)
    assert r['phase'] == 'execution_delay' and r['waits'] == 1 and (r['brier_sum'] == 0)
    # Oracle exhaustive enumeration of every reachable intervention for small n.
    for n, l in itertools.product(range(1, 32), (0, 5, 10)):
        ref = {0: 1}
        for j in range(n):
            if j not in ref:
                continue
            for d in D:
                k = j + int(d)
                if k < n:
                    ref[k] = min(ref.get(k, 10 ** 9), ref[j] + 1)
        expected = min([CF] + [CI * v + CP + CL * max(n - j - l - B, 0) for j, v in ref.items() if j + l < n])
        assert delay_oracle(n, l)[0] == expected
    # Exhaustive threshold-region comparison for nonmonotone path outcomes.
    for l in (5, 10):
        for _ in range(8):
            x = np.maximum(rng.normal(np.linspace(70, 1, 75), 14, (50, 75)), 0)
            e = delay_surface(x, 'gaussian', l)
            thresholds = np.unique(np.r_[0.0, e[-1][(e[-1] > 0) & (e[-2] > 0)]])
            endpoints = np.r_[thresholds[1:], np.inf]
            expected = max([h for q, h in zip(thresholds, endpoints) if delay_walk(e, 'Path', l, q=q)['failed']], default=-np.inf)
            observed, _ = path_score(e, l)
            assert observed == expected
        assert path_score(delay_surface(np.zeros((50, l)), 'gaussian', l), l)[0] == np.inf
    print('PASS | zero-delay equivalence, execution boundary, risk accounting, delay oracle, path cutoffs')


# Experiment entry point

BOOTSTRAP = 10000



def tag(frame, dataset, model, loss, seed):
    for name, value in [('seed',seed),('loss',loss),('model',model),('dataset',dataset)]:
        frame.insert(0,name,value)



def main():
    if not __debug__:
        raise RuntimeError('Do not run Python with -O')
    parser = argparse.ArgumentParser()
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument('--pilot', action='store_true')
    opts.add_argument('--check', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='auto')
    parser.add_argument('--reuse-fits', type=Path, default=None, help='Optional previous Stage 10 fits directory; only matching verified fits are copied.')
    args = parser.parse_args()
    if args.check:
        check_base()
        check_delay()
        return
    load_training_dependencies()
    full = not args.pilot
    out = ROOT / 'outputs' / ('10_sequential_evaluation' if full else 'pilot10')
    out.mkdir(parents=True, exist_ok=True)
    flag = out / 'stage_complete.json'
    flag.unlink(missing_ok=True)
    runs = list(itertools.product(SEEDS if full else [1], HASH, MODELS, LOSSES if full else ['weighted_mse']))
    versions = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__)
    scripts = {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__).resolve(), ROOT / 'src/model.py']}
    plan = dict(protocol_revision=2, source_layout='single_script', mode='FULL' if full else 'PILOT', runs=runs, models=MODELS, hashes=HASH, software=versions, scenarios=SCENARIOS, scripts=scripts, splits={ds: data(ds)[1]['groups'] for ds in HASH}, fixed_interval=10, risk=0.05, alpha=0.8, threshold=30, cap=150, mc=50, device=args.device, split_seed=102026, execution_delays=[0, *DELAYS], delay_scenario='base', delay_policy_count=N_DELAY_POLICIES, common_risk_horizons=HORIZONS, bootstrap=BOOTSTRAP)
    (out / 'plan.json').write_text(json.dumps(plan, indent=2))
    groups, cuts, diag = ([], [], [])
    delay_rows, delay_cuts, horizons, reliability = ([], [], [], [])
    expected_delay_records = 0
    for j, (s, d, m, l) in enumerate(runs, 1):
        print(f'[{j}/{len(runs)}] {d} {m} {l} seed={s}', flush=True)
        folder = out / 'fits' / d / m / l / str(s)
        if args.reuse_fits is not None:
            signature = fit_signature(d, m, l, s, args.device)
            reuse_fit(args.reuse_fits / d / m / l / str(s), folder, signature)
        fit(d, m, l, s, folder, args.device)
        meta = json.loads((folder / 'fit.json').read_text())
        assert meta['groups'] == plan['splits'][d]
        r, e, c = evaluate_base(folder, verify=s == 1)
        n = len(meta['groups']['holdout'])
        assert set(r.unit_id) == set(meta['groups']['holdout']) and len(r) == 81 * n
        assert (e.query('interval>0').groupby(['unit_id', 'policy']).failure_before_return.sum() <= 1).all()
        scale = float(c.loc[c.scenario == 'base', 'sigma_factor'].iloc[0])
        dr, de, dc = evaluate_delay(folder, scale)
        h, rb = horizon_diagnostics(folder, scale)
        expected = n * len(DELAYS) * N_DELAY_POLICIES
        assert len(dr) == expected and set(dr.unit_id) == set(meta['groups']['holdout'])
        expected_delay_records += expected
        for frame in [r, e, c, dr, de, dc, h, rb]:
            tag(frame, d, m, l, s)
        e.to_csv(folder / 'events.csv.gz', index=False)
        de.to_csv(folder / 'delay_events.csv.gz', index=False)
        groups.append(r)
        cuts.append(c)
        delay_rows.append(dr)
        delay_cuts.append(dc)
        horizons.append(h)
        reliability.append(rb)
        diag.append([d, m, l, s, meta['best_epoch'], meta['history'][meta['best_epoch'] - 1][2], sha(folder / 'fit.json'), sha(folder / 'events.csv.gz'), sha(folder / 'delay_events.csv.gz')])
        print(f'  sequential evaluations: {len(r)} base-grid, {len(dr)} delay records', flush=True)
    x = pd.concat(groups, ignore_index=True)
    dx = pd.concat(delay_rows, ignore_index=True)
    assert len(x) == (1020600 if full else 17010)
    assert len(dx) == expected_delay_records == (453600 if full else 7560)
    x.to_csv(out / 'engine_metrics.csv.gz', index=False)
    dx.to_csv(out / 'delay_engine_metrics.csv.gz', index=False)
    pd.concat(cuts).to_csv(out / 'calibration.csv', index=False)
    pd.concat(delay_cuts).to_csv(out / 'delay_calibration.csv', index=False)
    pd.DataFrame(diag, columns='dataset model loss seed best_epoch validation_loss manifest_sha events_sha delay_events_sha'.split()).to_csv(out / 'training.csv', index=False)
    print('Aggregating policy contrasts and horizon reliability', flush=True)
    report(x, out, full, BOOTSTRAP)
    report_delay(dx, x, out, full, BOOTSTRAP)
    report_horizons(pd.concat(horizons, ignore_index=True), pd.concat(reliability, ignore_index=True), out)
    info = dict(status='FULL_COMPLETE' if full else 'PILOT_ONLY', protocol_revision=2, source_layout='single_script', fits=len(runs), records=len(x), delay_records=len(dx), total_policy_records=len(x) + len(dx), files={p.name: sha(p) for p in out.iterdir() if p.is_file() and p != flag})
    temporary = out / 'stage_complete.tmp'
    temporary.write_text(json.dumps(info, indent=2))
    temporary.replace(flag)
    print(info['status'], len(runs), len(x), len(dx), out)


if __name__=='__main__':
    main()
