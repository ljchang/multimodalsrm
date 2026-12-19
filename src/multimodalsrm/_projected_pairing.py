"""In-sample pairing evidence conditional on fixed regression designs."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import permutations
from math import prod

import numpy as np
from scipy.linalg import orth

from .operators import observation_operator


@dataclass
class ProjectedPairingResult:
    """Pairing test for a fixed prediction template, with no lag search.

    The two excesses subtract mean random-assignment scores from observed
    scores. The p-value accounts for choosing between the two scores.
    Groups list the exchangeable participant IDs. The permutation count
    includes the observed assignment.
    """

    p: float
    pc_excess: float
    ridge_excess: float
    groups: list
    permutations: int
    exact: bool


def _remove(x, q):
    residual = x - q @ (q.T @ x)
    if np.any(np.linalg.norm(residual, axis=(1, 2)) <= 1e-10 * np.linalg.norm(x, axis=(1, 2))):
        raise ValueError("pairing needs residual variation in each view and predictor")
    return residual


def _view(data, designs, group, run, modality, times, keep):
    # A common residual maker annihilates every member's declared regressors.
    # Reapplying it after any within-group reassignment gives the same residuals.
    columns = [np.ones((len(times), 1))]
    values = []
    for s in group:
        series = data[s][run][modality]
        if not np.array_equal(series.times, times) or not series.mask.all():
            raise ValueError("pairing needs complete observations on matching clocks per view")
        values.append(series.values[keep])
        if designs is not None and modality in designs[s][run]:
            z = np.asarray(designs[s][run][modality], dtype=float)
            if z.ndim != 2 or len(z) != len(times) or not np.isfinite(z).all():
                raise ValueError("pairing designs need a finite matrix with one row per sample")
            columns.append(z)
    q = orth(np.hstack(columns)[keep])
    if q.shape[1] + 2 > len(q):
        raise ValueError("pairing needs at least two residual dimensions per view")
    return _remove(np.stack(values), q), q


def _axes(x):
    power, axes = np.linalg.eigh(x.swapaxes(1, 2) @ x)
    return x @ axes, power, power + 0.05 * power.mean(axis=1, keepdims=True)


def _scores(x, y):
    # Rows are targets, columns are possible predictors. PC scores are R²
    # for the leading predictor direction. The second score is normalized
    # overlap of two ridge regression hat matrices, without forming either.
    a, ex, wx = _axes(x)
    b, ey, wy = _axes(y)
    cross = (a.swapaxes(1, 2) @ b[:, None]) ** 2
    pc = cross[:, :, -1].sum(-1) / (ex[:, -1] * ey.sum(-1)[:, None])
    ridge = (cross / wx[..., None] / wy[:, None, None, :]).sum((-1, -2))
    ridge /= np.sqrt(((ex / wx) ** 2).sum(-1) * ((ey / wy) ** 2).sum(-1)[:, None])
    return np.stack([pc, ridge], axis=-1)


def _randomize(tables, groups, seed):
    # The product randomization has additive means and variances. Use the
    # entire orbit for standardization even when sampling its upper tail.
    observed = sum(t[0] - t.mean(0) for t in tables)
    sd = np.sqrt(sum(t.var(0) for t in tables))
    # Reordering identical views can differ by roundoff in the sum.
    sd[sd <= 1e-14] = 1
    exact = prod(map(len, tables)) <= 65536
    draws = np.zeros((1 if exact else 9999, 2))
    rng = np.random.default_rng(seed)
    for table in tables:
        z = (table - table.mean(0)) / sd
        if exact:
            draws = (draws[:, None] + z).reshape(-1, 2)
        else:
            draws += z[rng.integers(len(z), size=len(draws))]
    count = len(draws) + int(not exact)
    hits = np.count_nonzero(draws.max(1) >= (observed / sd).max() - 1e-12)
    return ProjectedPairingResult((hits + int(not exact)) / count, *observed, groups, count, exact)


def projected_pairing(data, reference, target, template, designs, seed):
    people = sorted(data, key=lambda s: (type(s).__name__, repr(s)))
    n = len(people)
    groups = [people[i : n if n - i == 3 else i + 2] for i in range(0, n - 1, 2)]
    runs = data[people[0]]
    if any(data[s].keys() != runs.keys() for s in people):
        raise ValueError("pairing needs the same runs for every participant")
    if designs is not None and (
        not isinstance(designs, Mapping)
        or designs.keys() != data.keys()
        or any(
            not isinstance(designs[s], Mapping) or designs[s].keys() != runs.keys() for s in people
        )
        or any(
            not isinstance(designs[s][r], Mapping) or not designs[s][r].keys() <= data[s][r].keys()
            for s in people
            for r in runs
        )
    ):
        raise ValueError("pairing designs must match participants, runs and observed modalities")
    scores = [np.zeros((len(g), len(g), 2)) for g in groups]
    for run in runs:
        first = runs[run]
        for m in (reference, target):
            if any(m not in data[s][run] for s in people):
                raise ValueError("pairing needs both modalities for every participant")
            if len({data[s][run][m].values.shape[1] for s in people}) != 1:
                raise ValueError("pairing needs equal feature counts per view")
        ta, tb = first[reference].times, first[target].times
        op, valid = observation_operator(ta, tb, template)
        op = op[valid]
        for group, score in zip(groups, scores):
            x, _ = _view(data, designs, group, run, reference, ta, slice(None))
            y, q = _view(data, designs, group, run, target, tb, valid)
            prediction = _remove(np.stack([op @ a for a in x]), q)
            score += _scores(prediction, y)
    tables = []
    for group, score in zip(groups, scores):
        ids = np.arange(len(group))
        orders = list(permutations(ids))
        tables.append(score[ids, orders].sum(axis=1) / (n * len(runs)))
    return _randomize(tables, groups, seed)
