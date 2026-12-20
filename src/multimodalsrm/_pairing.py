"""Pairing evidence independent of fitted spatial directions and responses."""

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter1d

from ._projected_pairing import projected_pairing
from .data import normalize_data


@dataclass
class PairingResult:
    """Matched minus random-pair temporal similarity, maximized over lags.

    Positive lags put the target later. The peak describes alignment of
    temporal structure. It neither estimates a kernel peak nor identifies
    the origin of the association. The permutation count includes the
    observed assignment.
    """

    p: float
    lag_grid: np.ndarray
    lag_profile: np.ndarray
    permutations: int
    exact: bool

    @property
    def peak_lag(self):
        """Lag of maximum excess similarity in seconds, even under independence."""
        return float(self.lag_grid[np.argmax(self.lag_profile)])


def _whiten(x):
    # Ridge whitening limits the influence of dominant private directions.
    power, axes = np.linalg.eigh(x.swapaxes(1, 2) @ x)
    ridge = 0.05 * power.mean(axis=1, keepdims=True)
    if np.any(ridge <= 0):
        raise ValueError("pairing needs variable observations in every view")
    return (x @ axes) / np.sqrt(power + ridge)[:, None, :]


def _similarities(x, offsets, length, rank):
    """Fourier transform of selected off-diagonals of the temporal Gram matrix."""
    x = gaussian_filter1d(x, 1.0, axis=1)
    x -= x.mean(axis=1, keepdims=True)
    n, t, p = x.shape
    if rank >= min(t - 1, n * p):
        raise ValueError("pairing rank must leave residual dimensions")
    # A shared trajectory can appear at similar strengths in both views
    # of a person. Remove pooled axes independently in each modality.
    u = _whiten(x).transpose(1, 0, 2).reshape(t, n * p)
    gram = u @ u.T if t <= n * p else u.T @ u
    size = len(gram)
    values, basis = eigh(gram, subset_by_index=(size - rank, size - 1))
    if t > n * p:
        if values[0] <= 0:
            raise ValueError("pairing rank exceeds the observed signal rank")
        basis = (u @ basis) / np.sqrt(values)
    residual = x - basis @ (basis.T @ x)
    if np.any(np.linalg.norm(residual, axis=(1, 2)) <= 1e-10 * np.linalg.norm(x, axis=(1, 2))):
        raise ValueError("no residual variation for pairing after removing shared axes")
    z = _whiten(residual)

    gram = np.zeros((n, len(offsets), t))
    for j, h in enumerate(offsets):
        g = np.einsum("ntp,ntp->nt", z[:, :-h], z[:, h:])
        gram[:, j, :-h] = g - g.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(gram, axis=(1, 2), keepdims=True)
    if np.any(norm == 0):
        raise ValueError("pairing needs variable temporal similarities")
    return rfft(gram / norm, n=length, axis=-1).transpose(2, 0, 1).copy()


def _pair_scores(data, reference, target, max_lag, rank):
    people = sorted(data, key=lambda s: (type(s).__name__, repr(s)))
    runs = data[people[0]]
    if any(data[s].keys() != runs.keys() for s in people):
        raise ValueError("pairing needs the same runs for every participant")
    step = None
    total = 0
    for run in runs:
        views = [data[s][run] for s in people]
        if any(reference not in v or target not in v for v in views):
            raise ValueError("pairing needs both modalities for every participant")
        times = views[0][reference].times
        t = len(times)
        if t < 8:
            raise ValueError("pairing needs at least eight samples per run")
        if step is None:
            step = times[1] - times[0]
            radius = int(np.floor(max_lag / step + 1e-9))
        if 2 * radius >= t:
            raise ValueError("pairing lag window must be shorter than each run")
        if not np.allclose(np.diff(times), step, rtol=1e-7, atol=1e-9):
            raise ValueError("pairing needs one regular sampling rate")
        shifts = np.arange(-radius, radius + 1)
        offsets = np.unique(np.linspace(t // 8, t // 2, 64, dtype=int))
        length = next_fast_len(2 * t)
        spectra = []
        for m in (reference, target):
            series = [v[m] for v in views]
            if any(not np.array_equal(s.times, times) or not s.mask.all() for s in series):
                raise ValueError("pairing needs complete observations on coincident clocks")
            if len({s.values.shape[1] for s in series}) != 1:
                raise ValueError("pairing needs equal feature counts across participants per view")
            spectra.append(
                _similarities(np.stack([s.values for s in series]), offsets, length, rank)
            )
        a, b = spectra
        # Linear correlation for all people and all shifts without circular wrap.
        total += irfft(a.conj() @ b.swapaxes(1, 2), n=length, axis=0)[shifts]
    return shifts * step, total.transpose(1, 2, 0) / len(runs)


def evaluate_pairing(
    data, reference, target, *, rank=1, max_lag=15.0, seed=0, template=None, designs=None
):
    """Test whether the true participant pairing gives excess alignment.

    Experimental. For person-specific regression, supply a prespecified
    kernel template mapping reference observations onto the target clock.
    designs maps each participant to runs to optional modality-specific
    matrices (samples by regressors, with an intercept added automatically).
    Use run-01 for short-form data. Within each group of two or three IDs
    both views remove the respective combined regressor spaces. The test
    randomizes within groups, jointly testing leading-direction regression
    and ridge overlap. At least one residual view must be exchangeable
    given the other and the designs. Returns a ProjectedPairingResult.
    A positive test can reflect personal artefacts and cannot validate timing.

    Without a template, returns a PairingResult from a lag scan. Avoid this
    scan after person-specific regression, which can induce matching temporal
    patterns. It requires complete, simultaneous observations on coincident
    regular clocks. Choose max_lag in seconds and rank before looking at
    the data. Each view removes rank pooled temporal directions to reduce
    sensitivity to shared activity expressed with person-specific gains.
    The statistic compares temporal similarities of the two modalities,
    subtracting their mean across all pairings separately at each lag.
    Each permutation reassigns whole people across all runs and repeats
    the lag maximization. Enumerate through seven people, otherwise use
    999 uniform draws and include the observed assignment.

    Valid under exchangeability of target identities given the reference
    recordings. Matched traits, motion and other person-specific artefacts
    can violate this null. Test shared coupling separately with evaluate_coupling.
    """
    data = normalize_data(data)
    n = len(data)
    if n < 2 or target == reference:
        raise ValueError("pairing needs two different modalities and at least two people")
    if template is not None:
        if rank != 1 or max_lag != 15.0:
            raise ValueError("rank and max_lag apply only to the lag scan without a template")
        return projected_pairing(data, reference, target, template, designs, seed)
    if designs is not None:
        raise ValueError("pairing designs require a prespecified template")
    if not np.isfinite(max_lag) or max_lag < 0:
        raise ValueError("max_lag must be finite and nonnegative")
    if not isinstance(rank, (int, np.integer)) or rank < 1:
        raise ValueError("rank must be a positive integer")
    lags, scores = _pair_scores(data, reference, target, max_lag, rank)
    scores -= scores.mean(axis=(0, 1))
    ids = np.arange(n)
    observed = scores[ids, ids].mean(0)
    exact = n <= 7
    if exact:
        orders = np.array(list(permutations(ids)))
    else:
        rng = np.random.default_rng(seed)
        orders = rng.permuted(np.broadcast_to(ids, (999, n)), axis=1)
    peaks = (sum(scores[i, column] for i, column in enumerate(orders.T)) / n).max(axis=1)
    count = len(orders) + int(not exact)
    p = (np.count_nonzero(peaks >= observed.max() - 1e-14) + int(not exact)) / count
    return PairingResult(p, lags, observed, count, exact)
