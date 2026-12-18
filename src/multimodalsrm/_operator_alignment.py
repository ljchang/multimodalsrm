"""Spatial screens for individual drives without a common target feature space."""

import numpy as np
from scipy.linalg import eigh, solve


def ridge_spectrum(values, filters, samples):
    """Filter the ridge inverse applied to the observations, using the smaller system."""
    x = np.concatenate(values)
    ridge = np.sum(x**2) / samples
    if ridge <= 0:
        raise ValueError("spatial factors need varying observations in both views")
    # (XX' + rI)^-1 X = X (X'X + rI)^-1. Overall gains cancel in both screens.
    dual = len(x) < x.shape[1]
    a = x if dual else x.T
    z = solve(a @ a.T + ridge * np.eye(len(a)), a, assume_a="pos")
    if not dual:
        z = z.T
    spectra = []
    start = 0
    for run, h in zip(values, filters):
        fft = np.fft.rfft(z[start : start + len(run)], axis=0)
        spectra.append(fft[1 : len(h) + 1] * h[:, None] / np.sqrt(len(run)))
        start += len(run)
    return np.concatenate(spectra)


def _reference_axes(references, limit):
    """Order candidate axes by recurring filtered reference power, excluding their owner."""
    moments = []
    for x in references:
        moment = (x.conj().T @ x).real
        if np.trace(moment) == 0:
            raise ValueError("need energy in the common passband")
        moments.append(moment / np.trace(moment))
    n = len(moments[0])
    if any(len(m) != n for m in moments):
        raise ValueError("anchored factors need matching reference features across people")
    for i in range(len(moments)):
        others = sum(moments[:i] + moments[i + 1 :])
        axes = eigh(others, subset_by_index=(n - limit, n - 1))[1][:, ::-1]
        # Even the sign convention must not depend on the left-out person.
        yield axes * np.sign(axes[np.argmax(abs(axes), axis=0), np.arange(limit)])


def _screen(scores, keep):
    """The observed row competes against the maximum over directions in each null row."""
    null = scores[1:].max(axis=1)
    return dict(
        rank=int(keep.sum()),
        indices=np.flatnonzero(keep),
        scores=scores[0],
        threshold=float(null.max()),
        p_value=float((1 + np.sum(null >= scores[0].max())) / len(scores)),
    )


def anchored(pairs, limit):
    """Test projected target-map energy against independent reference phase rotations."""
    rng = np.random.default_rng(0)
    directions, scores = [], []
    axes = _reference_axes([x for x, _ in pairs], limit)
    for (x, y), v in zip(pairs, axes):
        z = x @ v
        directions.append((v, (y.conj().T @ z).real))
        # Reference power, ridge and axes are invariant to a common phase
        # per frequency across channels. Refit the target for every draw.
        phase = np.exp(2j * np.pi * rng.random((100, len(z))))
        phase[0] = 1
        draws = phase[:, :, None] * z
        a = np.concatenate((draws.real, draws.imag), axis=1)
        a = a.transpose(0, 2, 1).reshape(-1, 2 * len(z))
        b = np.concatenate((y.real, y.imag))
        energy = np.sum((a @ (b @ b.T)) * a, axis=1).reshape(len(phase), limit)
        mean = energy.mean(axis=0)
        scores.append(energy / np.where(mean > 0, mean, 1))
    scores = np.mean(scores, axis=0)
    keep = scores[0] > scores[1:].max()
    return [(a[:, keep], b[:, keep]) for a, b in directions], _screen(scores, keep)


def _operator_pair(x, y, limit):
    """SVD of the real cross-map and its quadrature in compact sample coordinates."""
    a, r = np.linalg.qr(np.concatenate((x.real, x.imag)).T)
    b, s = np.linalg.qr(np.concatenate((y.real, y.imag)).T)
    u, observed, vt = np.linalg.svd(r @ s.T, full_matrices=False)
    n = len(x)
    shifted = r[:, :n] @ s[:, n:].T - r[:, n:] @ s[:, :n].T
    quadrature = np.linalg.svd(shifted, compute_uv=False)
    denom = observed + quadrature
    contrast = (observed - quadrature) / np.where(denom > 0, denom, 1)
    return (a @ u[:, :limit], b @ vt.T[:, :limit]), contrast[:limit]


def operators(pairs, limit):
    """Compare ordered singular strengths at template phase and in quadrature."""
    axes, contrasts = zip(*(_operator_pair(x, y, limit) for x, y in pairs))
    # Swapping the two phases for one person reverses their entire contrast.
    # Maximize over orders in every randomization, retaining only a prefix.
    n = len(pairs)
    if n <= 10:
        signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    else:
        signs = np.random.default_rng(0).choice([-1, 1], size=(1000, n))
        signs[0] = 1
    scale = np.linalg.norm(contrasts, axis=0)
    scores = signs @ (contrasts / np.where(scale > 0, scale, 1))
    keep = np.logical_and.accumulate(scores[0] > scores[1:].max())
    return [(a[:, keep], b[:, keep]) for a, b in axes], _screen(scores, keep)
