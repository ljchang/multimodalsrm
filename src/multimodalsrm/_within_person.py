"""Maps of each person's own, read out from recordings they were not learned from."""

from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ._spatial_factors import _block_eigenvalues
from .spectral import transfer_function

FOLDS = 4  # stretches of a run, each read out with maps learned from the rest
SHORTEST = 8  # samples of the slowest clock in a stretch
LEVEL = 0.01
FLIPS = 999
FEWEST = 8  # people for errors from leaving one out
PASSES = 20  # times that the maps are learned again at the fitted delays
SETTLED = 0.01  # change of a delay between passes, in samples of the slowest clock


class _Stretch:
    """One uninterrupted piece of a run in every modality."""

    def __init__(self, views, names, ratios, start, stop):
        self.values = [
            np.asarray(views[m].values)[start * r : stop * r] for m, r in zip(names, ratios)
        ]
        self.origin = [float(views[m].times[start * r]) for m, r in zip(names, ratios)]
        self.samples = stop - start


def _clocks(runs, names):
    """Samples of each modality per slowest sample, by run, and the slowest interval."""
    out = {}
    for key, views in runs.items():
        steps = np.array([float(np.diff(views[m].times).mean()) for m in names])
        ratios = np.rint(steps.max() / steps).astype(int)
        counts = np.array([len(views[m].times) for m in names]) / ratios
        if not np.allclose(counts, counts[0]) or counts[0] != int(counts[0]):
            raise ValueError("spatial factors need equal FFT periods in every modality")
        out[key] = ratios, int(counts[0]), float(steps.max())
    return out


def _delayed(kernel, by):
    """The transfer function of a response moved ``by`` seconds."""
    return lambda omega: transfer_function(kernel, omega) * np.exp(-1j * omega * by)


def _moments(stretches, names, step, responses, readouts):
    """Cross-moments between the views after a linear readout, over positive frequencies.

    Each view passes through the other view's response, so that activity
    common to both lines up. Stretches are transformed one by one: joining
    them would add steps that every view shares.
    """
    out = {pair: 0.0 for pair in combinations(range(len(names)), 2)}
    for s in stretches:
        omega = 2 * np.pi * np.arange(1, (s.samples + 1) // 2) / (s.samples * step)
        gain = [response(omega) for response in responses]
        spectra = [
            np.fft.rfft(read(x), axis=0)[1 : len(omega) + 1]
            * np.exp(-1j * omega * t0)[:, None]
            / np.sqrt(len(x))
            for read, x, t0 in zip(readouts, s.values, s.origin)
        ]
        for a, b in out:
            left, right = spectra[a] * gain[b][:, None], spectra[b] * gain[a][:, None]
            out[a, b] = out[a, b] + (left.conj().T @ right).real
    return out


def _learn(stretches, names, step, responses, count):
    """Leading canonical pairs: per view the feature mean and unit-variance weights."""
    samples = sum(s.samples for s in stretches)
    means, bases, scales, readouts = [], [], [], []
    for j in range(len(names)):
        x = np.concatenate([s.values[j] for s in stretches])
        mean = x.mean(0)
        # Work in the span of the observations: a wide view needs no more.
        _, size, vt = np.linalg.svd((x - mean) / np.sqrt(len(x)), full_matrices=False)
        keep = size > size[0] * 1e-10 if size[0] > 0 else size > 0
        if not keep.any():
            raise ValueError("spatial factors need varying observations in every view")
        size, vt = size[keep], vt[keep]
        # One average slow-sample share of the variance as ridge.
        scale = 1 / np.sqrt(size**2 + np.sum(size**2) / samples)
        means.append(mean)
        bases.append(vt)
        scales.append(scale)
        readouts.append(lambda y, m=mean, v=vt, d=scale: ((y - m) @ v.T) * d)
    blocks = _moments(stretches, names, step, responses, readouts)
    if len(names) > 2:
        # Each pair counts alike, whatever its gain and number of frequencies.
        blocks = {k: b / max(np.linalg.norm(b), np.finfo(float).tiny) for k, b in blocks.items()}
    starts = np.r_[0, np.cumsum([len(d) for d in scales])]
    vectors = _block_eigenvalues({k: b[None] for k, b in blocks.items()}, starts, count, True)[1]
    weights = []
    for j, (vt, scale, u) in enumerate(zip(bases, scales, vectors)):
        w = vt.T @ (scale[:, None] * u)
        full = np.zeros((len(w), count))
        full[:, : w.shape[1]] = w
        x = np.concatenate([(s.values[j] - means[j]) @ full for s in stretches])
        weights.append(full / np.maximum(x.std(0), np.finfo(float).tiny))
    return means, weights


def _match(stretches, means, weights, reference):
    """Order and joint sign of the pairs that best repeat the whole recording's pairs."""
    agree = 0.0
    for j, (mean, w) in enumerate(zip(means, weights)):
        x = np.concatenate([s.values[j] - mean for s in stretches])
        a, b = x @ w, x @ reference[1][j]
        a, b = a - a.mean(0), b - b.mean(0)
        size = np.linalg.norm(a, axis=0)[:, None] * np.linalg.norm(b, axis=0)
        agree = agree + (a.T @ b) / np.maximum(size, np.finfo(float).tiny)
    order = linear_sum_assignment(-abs(agree.T))[1]
    sign = np.where(agree[order, np.arange(len(order))] < 0, -1.0, 1.0)
    return [w[:, order] * sign for w in weights]


def project(data, names, kernels, count, shifts=None, first=None):
    """Reduce each person's recordings to ``count`` series per view.

    Every stretch of a recording is read out with maps learned from the rest
    of that person's recordings. Maps learned from the same stretch follow
    the noise in which the views happen to agree with the starting response:
    without any coupling, they find that response's delay.

    shifts moves the responses that the maps are learned with, in seconds by
    view. first holds the weights of an earlier call, whose order and signs
    the pairs then keep.

    Returns the series by person, run and view, the maps by person and view,
    the evidence (for each pair the held-out cross-moment by person and
    stretch) and the weights learned from whole recordings.
    """
    series, maps, scores, learned = {}, {}, {}, {}
    shifts = shifts or {}
    responses = [_delayed(kernels[m], shifts.get(m, 0.0)) for m in names]
    for person, runs in data.items():
        clocks = _clocks(runs, names)
        pieces = []
        for key, (_, n, step) in clocks.items():
            folds = FOLDS if n >= FOLDS * SHORTEST else 2
            if n < folds * SHORTEST:
                raise ValueError(f"within_subject maps need {2 * SHORTEST} or more slow samples")
            edges = np.linspace(0, n, folds + 1).astype(int)
            pieces += [(key, int(a), int(b)) for a, b in zip(edges, edges[1:])]
        step = max(c[2] for c in clocks.values())
        reach = max(float(kernels[m].support[1]) + shifts.get(m, 0.0) for m in names)
        whole = [_Stretch(runs[key], names, r, 0, n) for key, (r, n, _) in clocks.items()]
        reference = _learn(whole, names, step, responses, count)
        if first is not None:
            reference = reference[0], _match(whole, *reference, first[person])
        learned[person] = reference
        series[person] = {
            key: {m: np.zeros((len(runs[key][m].times), count)) for m in names} for key in runs
        }
        held = []
        for key, a, b in pieces:
            rest = []
            for other, (r, n, _) in clocks.items():
                if other != key:
                    rest.append(_Stretch(runs[other], names, r, 0, n))
                    continue
                # Leave out the response's reach, but no more than a tenth of the run.
                gap = min(int(np.ceil(reach / step)), n // 10)
                rest += [
                    _Stretch(runs[other], names, r, lo, hi)
                    for lo, hi in ((0, a - gap), (b + gap, n))
                    if hi - lo >= SHORTEST
                ]
            if not rest:
                raise ValueError("within_subject maps need 20 or more slow samples in a single run")
            means, weights = _learn(rest, names, step, responses, count)
            weights = _match(rest, means, weights, reference)
            ratios = clocks[key][0]
            for m, r, mean, w in zip(names, ratios, means, weights):
                part = slice(a * r, b * r)
                series[person][key][m][part] = (np.asarray(runs[key][m].values)[part] - mean) @ w
            here = _Stretch(runs[key], names, ratios, a, b)
            readouts = [
                lambda x, m=mean, w=w: (lambda z: z - z.mean(0))((x - m) @ w)
                for mean, w in zip(means, weights)
            ]
            blocks = _moments([here], names, step, responses, readouts)
            held.append(sum(np.diag(block) for block in blocks.values()))
        scores[person] = np.array(held)
        # How the activity appears in the features, from the whole recording.
        maps[person] = {}
        for j, m in enumerate(names):
            x = np.concatenate([s.values[j] for s in whole])
            x = x - x.mean(0)
            maps[person][m] = x.T @ (x @ reference[1][j]) / len(x)
    return series, maps, scores, learned


def evidence(scores):
    """One-sided p-value of each pair, from sign flips of whole people or, with few, of stretches."""
    people = len(scores)
    values = np.array([s.sum(0) for s in scores.values()]) if people >= 8 else None
    if values is None:
        values = np.concatenate(list(scores.values()))
    signs = np.random.default_rng(0).choice([-1.0, 1.0], (FLIPS, len(values)))
    observed, null = values.sum(0), signs @ values
    return (1 + (null >= observed).sum(0)) / (1 + FLIPS)
