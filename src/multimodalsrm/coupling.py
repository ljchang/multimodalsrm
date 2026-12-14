"""A cross-participant test for a consistent lagged relation between two modalities."""

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.linalg import eigh
from scipy.special import stdtrit

from .data import normalize_data
from .kernels import DilatedDoubleGamma, DoubleGamma, Gaussian, Identity


@dataclass
class CouplingResult:
    """Evidence for coupling of the target to the reference across different people.

    A tested result gives the sign-test probability ``p``, the maximum ``test_stat``
    and the mean squared cross-covariance across splits, ``lag_profile``,
    on ``lag_grid`` (seconds).
    Otherwise ``status`` is "unavailable" and ``reason`` explains why. Missing
    estimates and their intervals are None.

    ``r`` is the mean signed cosine on later blocks using split-specific
    directions and a common ``train_lag`` learned on the first ``ntrain`` blocks.
    One block separates training from the ``nscore`` scored blocks. Scores
    are averaged over splits within each block before computing the
    approximate 95% interval ``r_ci`` for these people. ``r2`` and ``r2_ci`` square the score and
    its interval. ``lag`` and ``lag_ci`` give a separate full-data delay and
    approximate 95% interval. Positive means the target comes later.
    ``support`` maps each modality to (mean, lower, upper) for agreement
    between two subgroups on held-out blocks. ``timing_eligible`` records
    whether the data checks passed. It does not establish a fitted timing.

    ``participants`` gives the full roster for each modality. Each entry of
    ``splits`` gives the two disjoint tuples of IDs in reference and target
    order. ``clocks[run][modality]`` records rate in Hz, start in seconds,
    sample count and rows with any gap. For every proposed block, including
    dropped ones, ``block_counts[run, index]`` counts complete participants
    per modality across the roster and ``block_splits[run, index]`` counts
    usable assignments. ``support_blocks`` counts scored blocks with subgroup
    agreement available per modality when checking timing.
    ``windows`` lists (run, original block index, start, duration, frequencies
    in Hz) for retained blocks. ``dropped`` counts losses by cause. ``units``
    counts independently signed groups and ``patterns`` includes the observation.
    ``line`` is the largest single-bin power fraction and ``coincident`` flags
    strong lines at the same frequency in both modalities. ``line_screen``
    identifies the rule used. The lag grid is centred on ``lag_center``.
    For eligible asymmetric pairs the estimators also supply a normalized
    ``predicted_profile`` and its interior maximum ``predicted_lag``, in seconds.
    These describe expected block alignment, not a kernel peak time.
    """

    reference: str
    target: str
    rank: int
    seed: int
    status: str = "unavailable"
    reason: str | None = None
    participants: dict = field(default_factory=dict)
    clocks: dict = field(default_factory=dict)
    windows: list = field(default_factory=list)
    dropped: dict = field(default_factory=dict)
    group: str | None = None
    units: int = 0
    patterns: int = 0
    line: float | None = None
    coincident: bool = False
    p: float | None = None
    lag_profile: tuple = ()
    r: float | None = None
    r_ci: tuple | None = None
    ntrain: int = 0
    nscore: int = 0
    train_lag: float | None = None
    effect_reason: str | None = None
    lag: float | None = None
    lag_ci: tuple | None = None
    timing_reason: str | None = None
    support: dict = field(default_factory=dict)
    support_reason: str | None = None
    block_counts: dict = field(default_factory=dict)
    support_blocks: dict = field(default_factory=dict)
    splits: tuple = ()
    block_splits: dict = field(default_factory=dict)
    lag_center: float = 0.0
    lag_half_width: float = 6.0
    block_seconds: float | None = None
    line_screen: str = "power"
    predicted_profile: tuple = ()
    predicted_lag: float | None = None

    @property
    def _offsets(self):
        return np.arange(-self.lag_half_width, self.lag_half_width + 0.01, 0.25)

    @property
    def subjects(self):
        """Participant counts in reference and target order."""
        return tuple(map(len, self.participants.values()))

    @property
    def blocks(self):
        """Number of retained blocks."""
        return len(self.windows)

    @property
    def proposed(self):
        """Number of blocks before dropping gaps and short blocks."""
        return self.blocks + sum(self.dropped.values())

    @property
    def frequencies(self):
        """Distinct frequencies retained across runs, in Hz."""
        return tuple(sorted({f for *_, bins in self.windows for f in bins}))

    @property
    def lag_grid(self):
        """Delays at which the lag profile was evaluated, in seconds."""
        return tuple(self.lag_center + self._offsets) if self.lag_profile else ()

    @property
    def test_stat(self):
        return max(self.lag_profile, default=None)

    @property
    def r2(self):
        return self.r**2 if self.r is not None else None

    @property
    def r2_ci(self):
        if self.r_ci is None:
            return None
        lo, hi = self.r_ci
        return (0.0 if lo <= 0 <= hi else min(lo**2, hi**2), max(lo**2, hi**2))

    @property
    def timing_eligible(self):
        """Both subgroup checks passed after detection, delay and held-out effect checks."""
        return bool(self.support) and all(lo > 0 for _, lo, _ in self.support.values())

    def summary(self):
        """Show the test, held-out effect, delay and limits on interpretation."""
        limits = f"{self.lag_center - self.lag_half_width:g} to {self.lag_center + self.lag_half_width:g}".replace(
            "-", "−"
        )
        lines = [
            f"Test for consistent lagged coupling of {self.target} to {self.reference} "
            f"across different participants ({limits} s)"
        ]
        if self.p is None:
            lines.append(f"p-value, effect and delay unavailable ({self.reason})")
        else:
            counts = [self.block_counts[run, j] for run, j, *_ in self.windows]
            people = []
            for side, total in zip(zip(*counts), self.subjects):
                lo, hi = min(side), max(side)
                used = str(lo) if lo == hi else f"{lo}–{hi}"
                people.append(used if lo == total else f"{used} of {total}")
            lines.append(
                f"p = {self.p:.5g} ({self.patterns} sign patterns, {self.units} {self.group}), "
                f"{self.blocks}/{self.proposed} blocks, {len(self.splits)} splits, "
                f"{' and '.join(people)} participants available across splits"
            )
            for name, value, interval, reason in (
                ("Held-out effect (signed cosine)", self.r, self.r_ci, self.effect_reason),
                (
                    "Delay in seconds (positive means target later)",
                    self.lag,
                    self.lag_ci,
                    self.timing_reason,
                ),
            ):
                if value is None:
                    lines.append(f"{name} unavailable ({reason})")
                else:
                    lines.append(
                        f"{name} {value:.3f}, approximate 95% interval "
                        f"[{interval[0]:.3f}, {interval[1]:.3f}]"
                    )
            if self.lag is not None:
                if self.support:
                    for name, (mean, lo, hi) in self.support.items():
                        lines.append(f"  {name} subgroup agreement {mean:.3f} [{lo:.3f}, {hi:.3f}]")
                eligible = "passed" if self.timing_eligible else self.support_reason or "failed"
                lines.append(f"Within-modality timing checks {eligible}")
                if not self.timing_eligible:
                    lines.append("Treat the delay and its interval as exploratory.")
        if self.predicted_lag is not None:
            lines.append(
                f"Predicted block alignment {self.predicted_lag:.3f} s. Compatibility does not establish the kernel peak."
            )
        lines.extend(
            [
                "One pair can drive detection. Common tones, repeated synchronised artefacts "
                "and time-reversed replays can mislead.",
                "Weak coupling can be missed. Verify clock offsets and a common delay. "
                "Width is not established.",
            ]
        )
        return "\n".join(lines)


@dataclass
class _View:
    times: np.ndarray
    dt: float
    values: np.ndarray
    valid: np.ndarray  # time by participant
    owner: np.ndarray  # participant index of each feature column


def _partitions(n):
    """Balanced partitions and their complements, fixed independently of the recordings."""
    if n <= 8:
        cuts = []
        for left in combinations(range(n), n // 2):
            if n % 2 or left[0] == 0:
                cuts.append(np.isin(np.arange(n), left))
    else:
        # Spread comparisons over different pairs. Prefer cuts with little
        # overlap (in either orientation) with the ones already selected.
        rng = np.random.default_rng(0)
        candidates = rng.random((256, n)).argsort(axis=1) < n // 2
        signs = 2 * candidates.astype(float) - 1
        cost = np.zeros(len(signs))
        cuts = []
        for _ in range(32):
            i = np.argmin(cost)
            cuts.append(candidates[i])
            overlap = signs @ signs[i]
            cost += overlap**2
            cost[abs(overlap) == n] = np.inf
    return np.array([side for cut in cuts for side in (cut, ~cut)])


def _matched_runs(data, result):
    # Mixed string and numeric IDs need a comparable key. Never use insertion
    # order as a tie breaker, even for custom IDs with identical reprs.
    keys = {(type(i).__module__, type(i).__qualname__, repr(i)): i for i in data}
    if len(keys) != len(data):
        raise ValueError("participant IDs need distinct stable representations")
    ids = tuple(keys[key] for key in sorted(keys))
    if len(ids) < 4:
        raise ValueError("need at least four participants")
    if result.reference == result.target:
        raise ValueError("choose two different modalities")
    result.participants = {result.reference: ids, result.target: ids}
    order = data[ids[0]].keys()
    if any(runs.keys() != order for runs in data.values()):
        raise ValueError("all runs must have the same participant roster")
    runs = {}
    for run in order:
        pair = []
        result.clocks[run] = {}
        for name in result.participants:
            if any(name not in data[i][run] for i in ids):
                raise ValueError(f"missing {name} in run {run} for part of the roster")
            series = [data[i][run][name] for i in ids]
            times = series[0].times
            if len(times) < 2:
                raise ValueError(f"need at least two timestamps for {name} in run {run}")
            dt = float(np.median(np.diff(times)))
            if not np.allclose(np.diff(times), dt, rtol=1e-7, atol=1e-9):
                raise ValueError(f"irregular clock for {name} in run {run}")
            if any(not np.array_equal(s.times, times) for s in series):
                raise ValueError(f"participant clocks differ for {name} in run {run}")
            valid = np.column_stack([s.mask.all(axis=1) for s in series])
            values = np.concatenate([s.values for s in series], axis=1)
            counts = [s.values.shape[1] for s in series]
            owner = np.repeat(np.arange(len(ids)), counts)
            # Translate the target clock before choosing overlap, masks and taper.
            aligned = (
                times - result.lag_center if name == result.target and result.lag_center else times
            )
            pair.append(_View(aligned, dt, values, valid, owner))
            result.clocks[run][name] = dict(
                rate=1 / dt,
                start=float(times[0]),
                samples=len(times),
                masked=int((~valid).any(axis=1).sum()),
            )
        runs[run] = pair
    return runs


def _basis(t, dt, length, freq):
    # Apply the tapered Fourier transform and weighted local detrend together.
    window = np.sin(np.pi * (t + dt / 2) / length)
    trend = np.column_stack((np.ones(len(t)), t - t.mean()))
    basis = np.exp(-2j * np.pi * np.outer(freq, t)) * window
    basis -= (basis @ trend) @ np.linalg.pinv(window[:, None] * trend) * window
    return basis * (dt / np.sqrt(length / 2))


def _coefficients(view, rows, start, length, freq):
    basis = _basis(view.times[rows] - start, view.dt, length, freq)
    x = view.values[rows]
    return basis.real @ x + 1j * (basis.imag @ x)


def _blocks(runs, result):
    slow = max(v.dt for pair in runs.values() for v in pair)
    target = result.block_seconds or max(30.0, 16 * slow)
    result.dropped = {"samples": 0, "mask": 0}
    candidates, availability = [], []
    cuts = _partitions(result.subjects[0])
    for run, pair in runs.items():
        start = max(v.times[0] for v in pair)
        stop = min(v.times[-1] + v.dt for v in pair)
        count = int(np.floor((stop - start) / target + 1e-8))
        if count < 1:
            continue
        length = (stop - start) / count
        last = int(np.floor(length * min(0.4 / slow, 1 / 6) + 1e-8))
        freq = np.arange(2, last + 1) / length
        if len(freq) < 3:
            raise ValueError("fewer than three usable frequencies")
        edges = start + np.arange(count + 1) * length
        for j, left in enumerate(edges[:-1]):
            rows = [slice(*np.searchsorted(v.times, edges[j : j + 2] - 1e-8)) for v in pair]
            complete = [v.valid[s].all(axis=0) for v, s in zip(pair, rows)]
            counts = tuple(int(keep.sum()) for keep in complete)
            result.block_counts[run, j] = counts
            short = any(s.stop - s.start < 10 for s in rows)
            usable = (cuts[:, complete[0]].sum(axis=1) >= 2) & (
                (~cuts[:, complete[1]]).sum(axis=1) >= 2
            )
            if short:
                usable[:] = False
            window = (run, j, left, length, tuple(freq))
            candidates.append((window, rows, complete, short, min(j, count - 1 - j)))
            availability.append(usable)
    if not candidates:
        raise ValueError("fewer than six complete blocks")
    # Retain both orientations together, using only availability to decide.
    valid = np.stack(availability)
    eligible = (valid.sum(axis=0) >= 6).reshape(-1, 2).all(axis=1).repeat(2)
    insufficient = not eligible.any()
    if insufficient:
        # Report the planned splits and actual losses even on a short recording.
        eligible[:] = True
    ids = result.participants[result.reference]
    result.splits = tuple(
        tuple(tuple(ids[i] for i in np.flatnonzero(side)) for side in (cut, ~cut))
        for cut in cuts[eligible]
    )
    slices, mirrors, present, retained = [], [], [], []
    for (window, rows, complete, short, mirror), usable in zip(candidates, valid[:, eligible]):
        run, j = window[:2]
        result.block_splits[run, j] = int(usable.sum())
        keep = result.block_splits[run, j] > 0
        for view, s, ok in zip(runs[run], rows, complete):
            view.valid[s] = ok if keep else False
        if not keep:
            result.dropped["samples" if short else "mask"] += 1
            continue
        result.windows.append(window)
        mirrors.append((run, mirror))
        slices.append(rows)
        present.append(complete)
        retained.append(usable)
    if insufficient:
        raise ValueError(
            "fewer than six complete blocks with two participants per arm in both orientations"
        )
    # Keep each person's columns in fixed positions. Zeros contribute neither
    # power to the block norm nor cross-products to the PCA Gram matrix.
    for pair in runs.values():
        for v in pair:
            if not v.valid.all():
                v.values[~v.valid[:, v.owner]] = 0
    spectra = ([], [])
    for (run, _, left, length, freq), rows in zip(result.windows, slices):
        for z, v, s in zip(spectra, runs[run], rows):
            z.append(_coefficients(v, s, left, length, freq))
    z = [np.concatenate(side) for side in spectra]
    edges = np.cumsum([0] + [len(w[-1]) for w in result.windows])
    present = np.stack(present, axis=1)
    owners = [v.owner for v in next(iter(runs.values()))]
    return _Blocks(
        z,
        edges,
        owners,
        present,
        cuts[eligible],
        np.stack(retained),
        np.concatenate([w[-1] for w in result.windows]),
    ), mirrors


def _project(z, rank):
    """Whiten real PCA directions. A block sign cancels in the feature Gram matrix."""
    x = np.vstack((z.real, z.imag))
    if min(x.shape) < rank:
        raise ValueError("insufficient dimensions for the requested rank")
    # Use the smaller Gram matrix for large feature sets.
    dual = x.shape[0] < x.shape[1]
    gram = x @ x.T if dual else x.T @ x
    values, vectors = eigh(gram, subset_by_index=(len(gram) - rank, len(gram) - 1))
    if values[0] <= 1e-10 * max(values[-1], 1e-20):
        raise ValueError("insufficient in-band rank")
    if dual:
        return (x.T @ vectors) / values
    return vectors / np.sqrt(values)


def _line_screen(runs, weights, result):
    """Check for persistent lines in either arm and weaker coincident lines."""
    result.line = 0.0
    for pair in runs.values():
        peaks = []
        for v, w in zip(pair, weights):
            n = len(v.times)
            valid = v.valid.sum(axis=1) >= 2
            if not valid.any():
                break
            signal = v.values @ w
            if not v.valid.all():
                # Changes in who contributes must not create steps from different baselines.
                mean = v.values.sum(axis=0) / np.maximum(1, v.valid.sum(axis=0)[v.owner])
                signal -= v.valid[:, v.owner] @ (mean[:, None] * w)
            signal -= signal[valid].mean(axis=0)
            signal[~valid] = 0.0
            band = slice(16, int(1.6 * n) + 1)  # Four cycles through 80% of Nyquist.
            spectrum = abs(np.fft.rfft(signal, n=4 * n, axis=0)) ** 2
            power = spectrum[band]
            fraction = 2 * power / (valid.sum() * (signal**2).sum(axis=0) + 1e-20)
            result.line = max(result.line, float(fraction.max(initial=0)))
            if result.line_screen == "local":
                # Compare with neighbours one to four independent bins away.
                # The FFT grid itself has four points per bin.
                index = np.arange(band.start, band.stop)
                # On short runs a neighbour can cross Nyquist. Real signals
                # have mirror-symmetric power there.
                if band.stop + 16 > len(spectrum):
                    spectrum = np.pad(spectrum, ((0, 16), (0, 0)), mode="reflect")
                background = sum(spectrum[index + 4 * j] for j in (-4, -3, -2, -1, 1, 2, 3, 4)) / 8
                # With locally flat Gaussian noise the idealized power ratio
                # has F(2, 16) tails. Scale the screen for the grid searched.
                contrast = 8 * ((len(index) / 0.05) ** (1 / 8) - 1)
                narrow = ((power >= contrast * background) & (fraction >= 0.05)).any(axis=1)
                candidate = fraction.max(axis=1) >= 0.05
            else:
                candidate = narrow = fraction.max(axis=1) >= 0.125
            freq = np.fft.rfftfreq(4 * n, v.dt)[band]
            peaks.append((freq[candidate], freq[narrow]))
        if len(peaks) == 2:
            resolution = max(1 / (len(v.times) * v.dt) for v in pair)
            if any(
                np.any(abs(peaks[i][0][:, None] - peaks[1 - i][1]) <= 0.5 * resolution + 1e-12)
                for i in (0, 1)
            ):
                result.coincident = True
    if result.line >= 0.35 or result.coincident:
        raise ValueError("persistent periodic component in one or both modalities")


@dataclass
class _Blocks:
    """Native spectra stacked by frequency row, with block boundaries in edges."""

    spectra: list
    edges: np.ndarray
    owners: list
    present: np.ndarray
    cuts: np.ndarray
    usable: np.ndarray
    freq: np.ndarray

    def normalize(self, a, use):
        """Normalize on one arm alone. Missing columns are already zero."""
        power = np.add.reduceat(np.sum(abs(a) ** 2, axis=1), self.edges[:-1])
        if np.any(power[use] < 1e-20):
            raise ValueError("a block has no in-band variation after detrending")
        scale = np.zeros(len(use))
        scale[use] = 1 / np.sqrt(power[use])
        return a * np.repeat(scale, np.diff(self.edges))[:, None]

    def project(self, rank, ntrain=None):
        """Fit each arm separately. A participant never enters both sides of a fit."""
        for cut, use in zip(self.cuts, self.usable.T):
            if ntrain and use[:ntrain].sum() < 2:
                continue
            scores, subgroups = [], []
            for z, owner, present, arm in zip(self.spectra, self.owners, self.present, (cut, ~cut)):
                active = arm
                if ntrain:
                    active = arm & present[:ntrain][use[:ntrain]].any(axis=0)
                cols = active[owner]
                available = use & (present[:, active].sum(axis=1) >= 2)
                a = self.normalize(z[:, cols], available)
                end = self.edges[ntrain] if ntrain else len(a)
                w = _project(a[:end], rank)
                if ntrain:
                    first = np.zeros(len(arm), bool)
                    first[np.flatnonzero(arm)[::2]] = True
                    subgroups.append(a @ (w * first[owner[cols], None]))
                scores.append(a @ w)
            yield scores, subgroups


def _curves(blocks, result, ntrain=None):
    """Stack split coordinates so their squared norms average at each lag."""
    edges = blocks.edges[: ntrain + 1] if ntrain else blocks.edges
    rank = result.rank
    steps = np.exp(2j * np.pi * blocks.freq[: edges[-1], None] * result._offsets)
    curves, projections = [], []
    for scores, subgroups in blocks.project(rank, ntrain):
        x, y = (a[: edges[-1]] for a in scores)
        cross = (x.conj()[:, :, None] * y[:, None, :]).reshape(len(x), -1)
        curves.append(
            np.add.reduceat((steps[:, :, None] * cross[:, None, :]).real, edges[:-1], axis=0)
        )
        if ntrain:
            projections.append((scores, subgroups))
    if not curves:
        raise ValueError("no split has two training blocks")
    return np.concatenate(curves, axis=2) / np.sqrt(rank * len(curves)), projections


def _signs(n, seed):
    # The squared norm is invariant to global inversion. Fix the last sign.
    if n <= 12:
        bits = np.arange(2 ** (n - 1))[:, None] >> np.arange(n)
        signs = 1.0 - 2 * (bits % 2)
    else:
        rng = np.random.default_rng([seed, 63019])
        signs = 1.0 - 2 * rng.integers(2, size=(1000, n))
        signs[0] = 1
        signs[:, -1] = 1
    return signs


def _profiles(curves, signs):
    # Every split uses the SAME sign for a block. Contract the small block
    # Gram matrices before expanding over randomizations and lags.
    a = curves.transpose(1, 0, 2)
    gram = a @ a.transpose(0, 2, 1)
    return np.einsum("si,lij,sj->sl", signs, gram, signs, optimize=True)


def _sign_test(curves, mirrors, reverse_control, result):
    groups = {}
    for key, curve in zip(mirrors, curves):
        groups[key] = groups.get(key, 0) + curve
    if len(groups) >= 6:
        curves = np.stack(list(groups.values()))
        result.group = "mirror pairs"
    elif reverse_control:
        raise ValueError("fewer than six mirror groups for a reversal control")
    else:
        result.group = "single blocks"
    result.units = len(curves)
    signs = _signs(len(curves), result.seed)
    profiles = _profiles(curves, signs)
    maxima = profiles.max(axis=1)
    result.patterns = len(signs)
    result.lag_profile = tuple(profiles[0])
    result.p = float(np.mean(maxima >= maxima[0] - 1e-12))
    result.status = "tested"


def _delay(curves, result):
    if result.p > 0.05:
        result.timing_reason = "coupling not detected"
        return
    n = result.blocks
    if n < 8:
        result.timing_reason = "fewer than eight blocks"
        return
    # Perturb the observed profile using centered individual blocks, even
    # when the null randomization used pairs. Restore both sign orientations.
    signs = _signs(n, result.seed)
    centered = signs - signs.mean(axis=1, keepdims=True)
    centered *= np.sqrt(n / (n - 1)) * stdtrit(n - 1, 0.975) / 1.959964
    grid = np.asarray(result.lag_grid)
    peaks = grid[_profiles(curves, np.vstack((1 + centered, 1 - centered))).argmax(axis=1)]
    lo, hi = np.quantile(peaks, [0.025, 0.975], method="inverted_cdf")
    lo, hi = lo - 0.125, hi + 0.125
    profile = result.lag_profile
    i = np.argmax(profile)
    if lo <= grid[0] or hi >= grid[-1] or hi - lo > 6 or i in (0, len(grid) - 1):
        result.timing_reason = "ambiguous peak or delay at the search boundary"
        return
    result.lag = _interpolate_peak(grid, profile, i)
    result.lag_ci = (float(lo), float(hi))


def _interpolate_peak(grid, profile, i):
    left, center, right = profile[i - 1 : i + 2]
    return float(grid[i]) + 0.125 * (right - left) / (2 * center - left - right)


def _cosines(x, y, starts):
    def dot(a, b):
        return np.add.reduceat((a.conj() * b).real, starts)

    norm = np.sqrt(dot(x, x) * dot(y, y))
    return np.divide(dot(x, y), norm, out=np.full(len(starts), np.nan), where=norm > 1e-12)


def _interval(values):
    # Splits reuse people and time. Average within block before estimating uncertainty.
    n = len(values)
    means = np.nanmean(values, axis=1)
    mean = float(np.mean(means))
    half = stdtrit(n - 1, 0.975) * np.std(means, ddof=1) / np.sqrt(n)
    return mean, max(-1.0, mean - half), min(1.0, mean + half)


def _heldout_effect(blocks, result):
    if result.blocks < 7:
        raise ValueError("fewer than seven blocks")
    n = max(2, min(result.blocks - 5, round(0.35 * result.blocks)))
    result.ntrain = n
    curves, projections = _curves(blocks, result, n)
    fit = curves.sum(axis=0)
    i = np.argmax((fit**2).sum(axis=1))
    offset = result._offsets[i]
    result.train_lag = float(result.lag_center + offset)
    phase = np.exp(2j * np.pi * blocks.freq * offset)
    starts = blocks.edges[:-1]
    scores, support = [], []
    fits = fit[i].reshape(-1, result.rank, result.rank)
    for (pair, first), matrix in zip(projections, fits):
        u, _, vh = np.linalg.svd(matrix)
        axes = (u[:, 0], vh[0])
        x, y = [a @ w for a, w in zip(pair, axes)]
        scores.append(_cosines(x, y * phase, starts))
        halves = [a @ w for a, w in zip(first, axes)]
        support.append([_cosines(a, b - a, starts) for a, b in zip(halves, (x, y))])
    values = np.stack(scores, axis=1)
    values[: n + 1] = np.nan
    valid = np.isfinite(values).any(axis=1)
    result.nscore = int(valid.sum())
    if result.nscore < 4:
        raise ValueError("fewer than four held-out blocks with two trained participants per arm")
    result.r, lo, hi = _interval(values[valid])
    result.r_ci = (lo, hi)
    return np.stack(support, axis=-1)[:, valid], np.isfinite(values[valid])


def _within_support(support, valid, result):
    intervals = {}
    for name, values in zip(result.participants, support):
        use = valid & np.isfinite(values)
        keep = use.any(axis=1)
        result.support_blocks[name] = int(keep.sum())
        if keep.sum() >= 4:
            intervals[name] = _interval(np.where(use, values, np.nan)[keep])
    if len(intervals) < 2:
        result.support_reason = "fewer than four held-out blocks with both subgroups represented"
    else:
        result.support = intervals


def evaluate_coupling(
    data,
    reference,
    target,
    *,
    rank=1,
    seed=0,
    reverse_control=False,
    lag_center=0.0,
    lag_half_width=6.0,
    block_seconds=None,
    line_screen="power",
):
    """Test for a consistent lagged relation between two modalities in different people.

    Supply the usual participant, run and modality mappings of ``TimeSeries``,
    with times in seconds. Both named modalities must share a roster of at
    least four people across runs. Use stable participant IDs. They are
    ordered by type and representation, so roster order does not affect the
    result. Run order follows the first ID in that ordering. Clocks must be regular and
    shared within each modality and run. Rates and start times may differ
    between modalities. A gap in any feature excludes that participant for
    the block in that modality.

    Each balanced split assigns different people to reference and target.
    Swapping their roles gives a second split. Use all balanced splits for
    up to eight people and 32 fixed complementary pairs otherwise. Retain
    a pair if each orientation has at least six blocks with two complete
    people on each side. Learn separate principal directions in each arm
    and average squared cross-covariances across splits at each lag.

    Choose ``rank`` (1 to 3 principal directions per modality) in advance.
    Prespecify one lag window in seconds. The target clock is shifted back
    by ``lag_center`` and the test searches ±``lag_half_width`` around it
    in 0.25 s steps. A boundary maximum cannot locate a delay. The minimum
    block duration ``block_seconds`` defaults to the larger of 30 seconds
    and 16 slow samples. The default ``line_screen="power"`` checks whole-run
    power fractions. Use ``"local"`` for smooth signals to require a sharp
    peak for the coincident-line veto. Choose these settings before looking
    at the observations. Trying several windows and reporting the smallest
    p-value invalidates the test.

    The test flips whole blocks or
    reflected block pairs together across all directions, frequencies and
    splits. Under the null, each unit must allow an independent fair sign
    flip jointly across splits given the masks. A person's two modalities
    never enter the same split, but dependence across splits can remain.
    Through 12 units the test enumerates signs. Otherwise it uses 999 random
    draws plus the observed statistic. The nonnegative integer ``seed`` also
    controls the delay interval. It never changes the participant splits.

    Set ``reverse_control=True`` for an intentional within-run reversal. This
    requires at least six reflected groups and suppresses effect and timing.
    Automatic screens withhold the test for strong common tones but can miss
    them, and they do not detect repeated synchronised artefacts.

    Returns a ``CouplingResult`` with a p-value or the reason the test is
    unavailable. The diagnostic uses no fitted model parameters. Both response
    estimators can request it with ``coupling="blocks"``.
    """
    result = CouplingResult(reference, target, rank, seed)
    try:
        if not isinstance(rank, (int, np.integer)) or not 1 <= rank <= 3:
            raise ValueError("rank must be an integer from 1 to 3")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not np.isfinite(lag_center):
            raise ValueError("lag_center must be finite")
        if not np.isfinite(lag_half_width) or lag_half_width <= 0 or lag_half_width % 0.25:
            raise ValueError("lag_half_width must be a positive multiple of 0.25 s")
        if block_seconds is not None and (not np.isfinite(block_seconds) or block_seconds <= 0):
            raise ValueError("block_seconds must be positive and finite")
        if line_screen not in ("power", "local"):
            raise ValueError("line_screen must be 'power' or 'local'")
        result.lag_center, result.lag_half_width = lag_center, lag_half_width
        result.block_seconds, result.line_screen = block_seconds, line_screen
        runs = _matched_runs(normalize_data(data), result)
        blocks, mirrors = _blocks(runs, result)
        # Pooled directions are only for the line screen, never the test statistic.
        use = np.ones(result.blocks, bool)
        weights = [_project(blocks.normalize(z, use), rank) for z in blocks.spectra]
        _line_screen(runs, weights, result)
        curves, _ = _curves(blocks, result)
        _sign_test(curves, mirrors, reverse_control, result)
    except (ValueError, np.linalg.LinAlgError) as exc:
        result.reason = str(exc)
        return result
    if reverse_control:
        result.effect_reason = result.timing_reason = "reversal control"
        return result
    _delay(curves, result)
    try:
        support, valid = _heldout_effect(blocks, result)
    except (ValueError, np.linalg.LinAlgError) as exc:
        result.effect_reason = str(exc)
        result.support_reason = "held-out effect unavailable"
        return result
    if result.lag is None:
        result.support_reason = "delay unavailable"
    elif result.r_ci[0] <= 0:
        result.support_reason = "held-out interval does not establish positive alignment"
    else:
        _within_support(support, valid, result)
    return result


def _check_coupling(coupling, surrogates):
    if coupling not in (None, "blocks"):
        raise ValueError('coupling must be None or "blocks"')
    if coupling and surrogates:
        raise ValueError('coupling="blocks" and surrogates cannot be requested together')


def _predict_alignment(test, kernels, runs):
    """Square the expected block cross-covariance for a smooth common drive."""
    from .spectral import transfer_function

    # A fixed Matérn-shaped spectrum. Integrate both signs of frequency
    # because windowing mixes them, especially near the slow Nyquist limit.
    omega = 2 * np.pi * np.linspace(-0.7, 0.7, 1401)
    drive = (1 + omega**2) ** -2
    filters = [transfer_function(kernels[m], omega) for m in test.participants]
    shifted = drive * np.exp(1j * omega * test.lag_center)
    offsets = test._offsets
    alignment = np.zeros_like(offsets)
    for run, j, start, length, bins in test.windows:
        freq = np.asarray(bins)
        responses = []
        for m, h in zip(test.participants, filters):
            clock = test.clocks[run][m]
            times = runs[run][m].times
            if m == test.target:
                times = times - test.lag_center
            left, right = np.searchsorted(times, [start - 1e-8, start + length - 1e-8])
            t = times[left:right] - start
            basis = _basis(t, 1 / clock["rate"], length, freq)
            response = (basis @ np.exp(1j * np.outer(t, omega))) * h
            # Approximate each random norm by its root expected power.
            power = (abs(response) ** 2 * drive).sum()
            if not power > 0:
                return
            responses.append(response / np.sqrt(power))
        x, y = responses
        cross = (x.conj() * y) @ shifted
        steps = np.exp(2j * np.pi * np.outer(offsets, freq))
        alignment += test.block_splits[run, j] * (steps @ cross).real
    profile = alignment**2
    i = np.argmax(profile)
    if profile[i] > 0:
        test.predicted_profile = tuple(profile / profile[i])
        if 0 < i < len(profile) - 1:
            test.predicted_lag = _interpolate_peak(test.lag_grid, profile, i)


def _block_results(data, reference, estimated, features, kernels):
    """Plan from family and clocks alone. Only predict after testing."""
    runs = next(iter(normalize_data(data).values()))
    results = {}
    for m in estimated:
        if m == reference:
            continue
        pair = (reference, m)
        slow = max(
            (
                np.median(np.diff(run[name].times))
                for run in runs.values()
                for name in pair
                if name in run and len(run[name].times) > 1
            ),
            default=0.0,
        )
        # Canonical peak of the double gamma, independent of fitted or
        # data-initialised lag, scale and ratio. Two such offsets cancel.
        offsets = [
            5.0 if isinstance(kernels[name], (DoubleGamma, DilatedDoubleGamma)) else 0.0
            for name in pair
        ]
        options = {}
        if 16 * slow > 30:
            options = dict(block_seconds=max(30.0, 14 * slow), line_screen="local")
        test = evaluate_coupling(
            data, reference, m, rank=min(3, features), lag_center=offsets[1] - offsets[0], **options
        )
        if test.timing_eligible and not all(
            isinstance(kernels[q], (Gaussian, Identity)) for q in pair
        ):
            _predict_alignment(test, kernels, runs)
        results[m] = test
    return results


def _block_status(test, delay, kernels):
    """Evidence for an interior, converged estimate of relative peak delay."""
    if test is None:
        return "unavailable (reference relative to itself)"
    if test.p is None:
        return f"unavailable ({test.reason})"
    if test.p > 0.05:
        return f"not established (block test p = {test.p:.5g} exceeds 0.05)"
    symmetric = all(
        isinstance(kernels[m], (Gaussian, Identity)) for m in (test.reference, test.target)
    )
    lo, hi = test.lag_center - test.lag_half_width, test.lag_center + test.lag_half_width
    if symmetric and not lo <= delay <= hi:
        return f"not established (fitted delay outside the {lo:g} to {hi:g} s block search)"
    if test.lag_ci is None:
        return f"unavailable (delay interval: {test.timing_reason})"
    if test.r_ci is None:
        return f"unavailable (held-out effect interval: {test.effect_reason})"
    if test.r_ci[0] <= 0:
        return "not established (held-out effect interval reaches or falls below zero)"
    if not test.timing_eligible:
        if test.support_reason:
            return f"unavailable (within-modality support: {test.support_reason})"
        return "not established (insufficient within-modality support)"
    if not symmetric:
        if test.predicted_lag is None:
            return "unavailable (no interior predicted alignment)"
        if not test.lag_ci[0] <= test.predicted_lag <= test.lag_ci[1]:
            return "not established (predicted alignment outside the block delay interval)"
        return "timing compatible"
    if not test.lag_ci[0] <= delay <= test.lag_ci[1]:
        return "not established (fitted delay outside the block delay interval)"
    return "established"


def _width_status(delay_status, blocks):
    if blocks and delay_status in ("established", "timing compatible"):
        return "conditional on coupling"
    return delay_status


def _block_summary(test):
    if test is None:
        return "blocks unavailable (reference relative to itself)"
    if test.p is None:
        return f"blocks unavailable ({test.reason})"
    effect = (
        "unavailable"
        if test.r_ci is None
        else f"{test.r:.3f} [{test.r_ci[0]:.3f}, {test.r_ci[1]:.3f}]"
    )
    delay = (
        "unavailable" if test.lag_ci is None else f"[{test.lag_ci[0]:.3f}, {test.lag_ci[1]:.3f}] s"
    )
    prediction = (
        ""
        if test.predicted_lag is None
        else f", predicted alignment {test.predicted_lag:.3f} s (compatibility does not establish the kernel peak)"
    )
    return f"blocks p = {test.p:.5g}, held-out r {effect}, delay interval {delay}{prediction}"
