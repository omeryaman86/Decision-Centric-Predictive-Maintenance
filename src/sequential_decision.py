"""One-step maintenance deferral decisions."""
from numbers import Integral, Real

import numpy as np

from src.decision import (
    compute_failure_probability,
    compute_empirical_failure_probability,
)
from src.cost_simulation import (
    expected_excess_rul_above_threshold,
    expected_empirical_excess_rul_above_threshold,
)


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
