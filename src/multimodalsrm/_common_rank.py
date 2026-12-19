"""Held-person prediction of relative phase for experimental GP alignment."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import i0e, logsumexp

from .spectral import transfer_function

_CONCENTRATION = np.array([0, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32])


@dataclass
class CommonRank:
    """Suggested common rank and held-person scores relative to independent phase.

    scores[rank][person] gives the log score gain in nats. directions[rank]
    gives the first zero-based PC index in each view (reference first) for
    the full-roster choice. Rank two uses adjacent pairs in each view.
    The additional key "rotated" scores one direction allowed to turn
    within a pair of PCs in each view. It competes against rank two.
    """

    rank: int
    scores: dict
    directions: dict


def _components(runs, owner, modality, people):
    """Per-person PCs use only the view's own spectral outer products."""
    all_scores = []
    for i in range(people):
        gram = 0
        common = []
        for st in runs:
            idx = np.flatnonzero((owner[st.key_group] == i) & (st.key_modality == modality))
            window = st.window[idx]
            j = st.J[idx]
            z = j - window * (j[:, :1] / window[:, :1])
            gram += (z @ z.conj().T).real
            common.append(z[:, 1 : (min(st.n) + 1) // 2])
        eig, axes = np.linalg.eigh(gram)
        keep = np.flatnonzero(eig > eig[-1] * 1e-12)[::-1][:6]
        all_scores.append(np.concatenate(common, axis=1).T @ axes[:, keep] / np.sqrt(eig[keep]))
    count = min(z.shape[1] for z in all_scores)
    if not count:
        raise ValueError("common rank needs varying observations in each view")
    return np.stack([z[:, :count] for z in all_scores])


def _surface(x, y, h, shifts, project):
    """Conditional log density ratios, integrating one orientation per person."""
    angles = np.arange(8) * np.pi / 8
    if project:
        # One common direction can lie between PCs. Independently rotate
        # a line in each plane, keeping one orientation across frequencies.
        directions = np.stack([np.cos(angles), np.sin(angles)])
        x, y = x @ directions, y @ directions
    if project or x.shape[-1] == 1:

        def unit(z):
            return z / np.where(abs(z) > 0, abs(z), 1)

        dot = unit(x)[:, :, :, None] * unit(y)[:, :, None, :].conj()
        relative = dot.reshape(*dot.shape[:2], -1).transpose(0, 2, 1) * h
        magnitude = abs(h)[None, None, :]
    else:
        # Quadrature over both components of O(2). The antipodal partner
        # of each rotation or reflection is included by the sign integral.
        a, b = x.transpose(2, 0, 1)
        c, d = y.conj().transpose(2, 0, 1)
        angles = angles[None, :, None]
        dot = np.concatenate(
            [
                u[:, None] * np.cos(angles) + v[:, None] * np.sin(angles)
                for u, v in [(a * c + b * d, a * d - b * c), (a * c - b * d, a * d + b * c)]
            ],
            axis=1,
        )
        mag = np.linalg.norm(x, axis=2) * np.linalg.norm(y, axis=2)
        relative = dot * h / np.where(mag[:, None, :] > 0, mag[:, None, :], 1)
        magnitude = abs(relative)
    proj = (relative @ shifts).real
    kappa = magnitude[..., None] * _CONCENTRATION
    normalizer = (np.log(i0e(kappa)) + kappa).sum(2)
    arg = proj[..., None] * _CONCENTRATION
    terms = np.logaddexp(arg, -arg) - np.log(2) - normalizer[:, :, None, :]
    return logsumexp(terms, axis=1) - np.log(relative.shape[1])


def _predict(x, y, h, shifts, parents=None, *, project=False):
    """Optimize PC indices, lag and concentration on all but the scored row."""
    n = len(x)
    k = 1 if parents is None else 2
    best = np.full(n + 1, -np.inf)
    scores = np.zeros(n)
    selected = [None] * (n + 1)
    for pair in product(range(x.shape[-1] - k + 1), range(y.shape[-1] - k + 1)):
        i, j = pair
        allowed = np.ones(n + 1, dtype=bool)
        if parents is not None:
            delta = np.asarray(parents) - pair
            allowed = ((delta >= 0) & (delta < k)).all(axis=1)
            if not allowed.any():
                continue
        values = _surface(x[:, :, i : i + k], y[:, :, j : j + k], h, shifts, project)
        v = values.reshape(n, -1)
        total = v.sum(0)
        train = np.vstack([total - v, total])
        index = train.argmax(1)
        gain = train[np.arange(n + 1), index]
        wins = (gain > best) & allowed
        best[wins] = gain[wins]
        scores[wins[:-1]] = v[np.arange(n), index[:-1]][wins[:-1]]
        for i in np.flatnonzero(wins):
            selected[i] = pair
    return scores, selected


def common_rank(model, p, runs):
    lik = model.likelihood
    people = {}
    owner = np.array([people.setdefault(s, len(people)) for s, _ in p.groups])
    n = len(people)
    if model.latent != "idiosyncratic" or n < 3 or lik.M != 2 or model.reference in model.estimated:
        raise ValueError(
            "common rank needs idiosyncratic latents, three or more people and two views with a fixed reference"
        )
    if any(st.missing or min(st.n) < 4 for st in runs):
        raise ValueError("common rank needs complete recordings with positive frequencies")
    target = model.estimated[0]
    ref = p.modalities.index(model.reference)
    x, y = [_components(runs, owner, j, n) for j in (ref, 1 - ref)]
    omega = [2 * np.pi * np.arange(1, (min(st.n) + 1) // 2) / (st.N * st.dt0) for st in runs]
    offset = np.concatenate(
        [w * (st.starts[ref] - st.starts[1 - ref]) for w, st in zip(omega, runs)]
    )
    frequency = np.concatenate(omega)
    base = p.responses[target].initial_kernel()
    shifts = np.ones((len(frequency), 1))
    if (target, "lag") in model.free:
        lo, hi = p.bounds[model.free[target, "lag"]]
        if not np.isfinite([lo, hi]).all():
            raise ValueError("common rank needs finite lag bounds")
        lag = np.linspace(lo, hi, int(np.ceil((hi - lo) / 0.5)) + 1)
        shifts = np.exp(-1j * frequency[:, None] * (lag - base.lag))
    h = (
        transfer_function(base, frequency)
        * transfer_function(p.responses[model.reference].initial_kernel(), frequency).conj()
    )
    if not np.any(h):
        raise ValueError("response templates have no overlapping frequency support")
    h = h * np.exp(-1j * offset) / np.max(abs(h))

    # The single-pair search on each training roster restricts the rank-two
    # candidates for that roster only. No choices use the held person's phase.
    def improves(gain):
        return gain.mean() > 1.64 * gain.std(ddof=1) / np.sqrt(n)

    single, pairs = _predict(x, y, h, shifts)
    scores = {1: single}
    directions = {1: pairs[-1]}
    rank = int(improves(single))
    if min(x.shape[-1], y.shape[-1]) >= 2:
        line, planes = _predict(x, y, h, shifts, pairs, project=True)
        double, both = _predict(x, y, h, shifts, pairs)
        scores.update({"rotated": line, 2: double})
        directions.update({"rotated": planes[-1], 2: both[-1]})
        if improves(line):
            rank = 1
        if improves(double) and improves(double - single) and improves(double - line):
            rank = 2
    return CommonRank(rank, {k: dict(zip(people, v)) for k, v in scores.items()}, directions)
