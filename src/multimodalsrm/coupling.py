"""A cross-participant test for a consistent lagged relation between two modalities."""

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigh
from scipy.special import stdtrit

from .data import normalize_data

_LAGS = np.arange(-6, 6.01, 0.25)


@dataclass
class CouplingResult:
    """Evidence for coupling of the target to the reference across different people.

    A tested result gives the sign-test probability ``p``, the maximum ``test_stat``
    and the squared cross-covariance curve ``lag_profile`` on ``lag_grid`` (seconds).
    Otherwise ``status`` is "unavailable" and ``reason`` explains why. Missing
    estimates and their intervals are None.

    ``r`` is the mean signed cosine on later blocks using the directions and
    ``train_lag`` learned on the first ``ntrain`` blocks. One block separates
    training from the ``nscore`` scored blocks. ``r_ci`` is an approximate 95%
    interval for the same cohorts. ``r2`` and ``r2_ci`` square the score and
    its interval. ``lag`` and ``lag_ci`` give a separate full-data delay and
    approximate 95% interval. Positive means the target comes later.
    ``support`` maps each modality to (mean, lower, upper) for agreement
    between two subgroups on held-out blocks. ``timing_eligible`` records
    whether the data checks passed. It does not establish a fitted timing.

    ``participants`` gives the IDs assigned per modality. ``clocks[run][modality]``
    records rate in Hz, start in seconds, sample count and rows with any gap.
    ``block_counts[run, index]`` gives the complete participant counts in
    reference and target order for every proposed block, including dropped ones.
    ``support_blocks`` counts validation blocks with both subgroups represented
    per modality when checking timing.
    ``windows`` lists (run, original block index, start, duration, frequencies
    in Hz) for retained blocks. ``dropped`` counts losses by cause. ``units``
    counts independently signed groups and ``patterns`` includes the observation.
    ``line`` is the largest single-bin power fraction and ``coincident`` flags
    strong lines at the same frequency in both modalities.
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
        return tuple(_LAGS) if self.lag_profile else ()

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
        lines = [
            f"Test for consistent lagged coupling of {self.target} to {self.reference} "
            "across different participants (−6 to 6 s)"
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
                f"{self.blocks}/{self.proposed} blocks, {' and '.join(people)} participants"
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
        lines.extend(
            [
                "Common tones, repeated synchronised artefacts and time-reversed replays can mislead.",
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


def _matched_runs(data, result):
    ids = tuple(data)
    if len(ids) < 4:
        raise ValueError("need at least four participants")
    if result.reference == result.target:
        raise ValueError("choose two different modalities")
    result.participants = {result.reference: ids[::2], result.target: ids[1::2]}
    order = data[ids[0]].keys()
    if any(runs.keys() != order for runs in data.values()):
        raise ValueError("all runs must have the same participant roster")
    runs = {}
    for run in order:
        pair = []
        result.clocks[run] = {}
        for name, people in result.participants.items():
            if any(name not in data[i][run] for i in ids):
                raise ValueError(f"missing {name} in run {run} for part of the roster")
            series = [data[i][run][name] for i in people]
            times = series[0].times
            if len(times) < 2:
                raise ValueError(f"need at least two timestamps for {name} in run {run}")
            dt = float(np.median(np.diff(times)))
            if not np.allclose(np.diff(times), dt, rtol=1e-7, atol=1e-9):
                raise ValueError(f"irregular clock for {name} in run {run}")
            if any(not np.array_equal(data[i][run][name].times, times) for i in ids):
                raise ValueError(f"participant clocks differ for {name} in run {run}")
            # Exclude the other arm before combining masks or reading values.
            valid = np.column_stack([s.mask.all(axis=1) for s in series])
            values = np.concatenate([s.values for s in series], axis=1)
            counts = [s.values.shape[1] for s in series]
            owner = np.repeat(np.arange(len(people)), counts)
            pair.append(_View(times, dt, values, valid, owner))
            result.clocks[run][name] = dict(
                rate=1 / dt,
                start=float(times[0]),
                samples=len(times),
                masked=int((~valid).any(axis=1).sum()),
            )
        runs[run] = pair
    return runs


def _coefficients(view, rows, start, length, freq):
    # Apply the tapered Fourier transform and weighted local detrend together.
    t = view.times[rows] - start
    window = np.sin(np.pi * (t + view.dt / 2) / length)
    trend = np.column_stack((np.ones(len(t)), t - t.mean()))
    basis = np.exp(-2j * np.pi * np.outer(freq, t)) * window
    basis -= (basis @ trend) @ np.linalg.pinv(window[:, None] * trend) * window
    basis *= view.dt / np.sqrt(length / 2)
    x = view.values[rows]
    z = basis.real @ x + 1j * (basis.imag @ x)
    norm = np.linalg.norm(z)
    if norm < 1e-10:
        raise ValueError("a block has no in-band variation after detrending")
    return z / norm


def _blocks(runs, result):
    slow = max(v.dt for pair in runs.values() for v in pair)
    target = max(30.0, 16 * slow)
    result.dropped = {"samples": 0, "mask": 0}
    slices = []
    mirrors = []
    present = []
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
            # A single missing feature removes only its owner for this block.
            # Use the same participants for the Fourier and line calculations.
            short = any(s.stop - s.start < 10 for s in rows)
            usable = not short and min(counts) >= 2
            for v, s, keep in zip(pair, rows, complete):
                v.valid[s] = keep if usable else False
            if not usable:
                result.dropped["samples" if short else "mask"] += 1
                continue
            result.windows.append((run, j, left, length, tuple(freq)))
            mirrors.append((run, min(j, count - 1 - j)))
            slices.append(rows)
            present.append(complete)
    if result.blocks < 6:
        reason = "fewer than six complete blocks"
        if result.dropped["mask"]:
            reason += " (need at least two complete participants per modality in each block)"
        raise ValueError(reason)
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
    return spectra, mirrors, [np.stack(side) for side in zip(*present)]


def _project(blocks, rank):
    """Whiten real PCA directions. A block sign cancels in the feature Gram matrix."""
    z = np.concatenate(blocks)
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
            power = abs(np.fft.rfft(signal, n=4 * n, axis=0)[band]) ** 2
            fraction = 2 * power / (valid.sum() * (signal**2).sum(axis=0) + 1e-20)
            result.line = max(result.line, float(fraction.max(initial=0)))
            peaks.append(np.fft.rfftfreq(4 * n, v.dt)[band][fraction.max(axis=1) >= 0.125])
        if len(peaks) == 2:
            resolution = max(1 / (len(v.times) * v.dt) for v in pair)
            if np.any(abs(peaks[0][:, None] - peaks[1]) <= 0.5 * resolution + 1e-12):
                result.coincident = True
    if result.line >= 0.35 or result.coincident:
        raise ValueError("persistent periodic component in one or both modalities")


def _curves(windows, spectra, weights):
    """One matrix per block and lag. Positive delay means target later."""
    rank = weights[0].shape[1]
    curves = []
    for window, a, b in zip(windows, *spectra):
        x, y = a @ weights[0], b @ weights[1]
        cross = (x.conj()[:, :, None] * y[:, None, :]).reshape(len(x), -1)
        phase = np.exp(2j * np.pi * np.outer(_LAGS, window[-1]))
        curves.append((phase @ cross).real)
    return np.stack(curves) / np.sqrt(rank)


def _signed_sums(curves, seed):
    # The squared norm is invariant to global inversion. Fix the last sign.
    n = len(curves)
    if n <= 12:
        bits = np.arange(2 ** (n - 1))[:, None] >> np.arange(n)
        signs = 1.0 - 2 * (bits % 2)
    else:
        rng = np.random.default_rng([seed, 63019])
        signs = 1.0 - 2 * rng.integers(2, size=(1000, n))
        signs[0] = 1
        signs[:, -1] = 1
    totals = signs @ curves.reshape(n, -1)
    return signs, totals.reshape(len(signs), len(_LAGS), -1)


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
    signs, totals = _signed_sums(curves, result.seed)
    profiles = np.einsum("sli,sli->sl", totals, totals)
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
    signs, totals = _signed_sums(curves, result.seed)
    observed = totals[0]
    error = totals - signs.mean(axis=1)[:, None, None] * observed
    error *= np.sqrt(n / (n - 1)) * stdtrit(n - 1, 0.975) / 1.959964
    base = result.lag_profile + np.einsum("sli,sli->sl", error, error)
    shift = 2 * np.einsum("sli,li->sl", error, observed)
    peaks = _LAGS[np.r_[np.argmax(base + shift, axis=1), np.argmax(base - shift, axis=1)]]
    lo, hi = np.quantile(peaks, [0.025, 0.975], method="inverted_cdf")
    lo, hi = lo - 0.125, hi + 0.125
    profile = result.lag_profile
    i = np.argmax(profile)
    if lo <= -6 or hi >= 6 or hi - lo > 6:
        result.timing_reason = "ambiguous peak or delay at the search boundary"
        return
    # Local quadratic interpolation around the best quarter-second grid point.
    result.lag = float(_LAGS[i])
    if 0 < i < len(_LAGS) - 1:
        left, center, right = profile[i - 1 : i + 2]
        result.lag += 0.125 * (right - left) / (2 * center - left - right)
    result.lag_ci = (float(lo), float(hi))


def _cosine_interval(pairs):
    values = []
    for x, y in pairs:
        norm = np.linalg.norm(x) * np.linalg.norm(y)
        if norm < 1e-12:
            raise ValueError("zero projected power on a held-out block")
        values.append(np.vdot(x, y).real / norm)
    n = len(values)
    mean = float(np.mean(values))
    half = stdtrit(n - 1, 0.975) * np.std(values, ddof=1) / np.sqrt(n)
    return mean, max(-1.0, mean - half), min(1.0, mean + half)


def _heldout_effect(spectra, present, pair, result):
    if result.blocks < 7:
        raise ValueError("fewer than seven blocks")
    # Only the training prefix determines the directions, their signs and the lag.
    n = max(2, min(result.blocks - 5, round(0.35 * result.blocks)))
    result.ntrain = n
    # A person absent throughout discovery has no learned loading. Select
    # validation blocks by mask alone, never by the sign or size of the score.
    trained = [side[:n].any(axis=0) for side in present]
    known = [side & seen for side, seen in zip(present, trained)]
    usable = (known[0].sum(axis=1) >= 2) & (known[1].sum(axis=1) >= 2)
    validation = np.flatnonzero(usable[n + 1 :]) + n + 1
    result.nscore = len(validation)
    if result.nscore < 4:
        raise ValueError(
            "fewer than four held-out blocks with two trained participants per modality"
        )
    train = [z[:n] for z in spectra]
    weights = [_project(z, result.rank) for z in train]
    for w, view, seen in zip(weights, pair, trained):
        w[~seen[view.owner]] = 0
    fit = _curves(result.windows[:n], train, weights).sum(axis=0)
    i = np.argmax((fit**2).sum(axis=1))
    u, _, vh = np.linalg.svd(fit[i].reshape(result.rank, result.rank))
    a, b = weights[0] @ u[:, 0], weights[1] @ vh[0]
    result.train_lag = float(_LAGS[i])
    scores = []
    for j in validation:
        freq = np.asarray(result.windows[j][-1])
        phase = np.exp(2j * np.pi * freq * result.train_lag)
        scores.append((spectra[0][j] @ a, (spectra[1][j] @ b) * phase))
    result.r, lo, hi = _cosine_interval(scores)
    result.r_ci = (lo, hi)
    return (a, b), known, validation


def _within_support(spectra, pair, directions, known, validation, result):
    # Subgroups stay fixed across blocks, even when someone is absent.
    shared = {}
    for name, side in zip(result.participants, known):
        both = side[:, ::2].any(axis=1) & side[:, 1::2].any(axis=1)
        shared[name] = validation[both[validation]]
        result.support_blocks[name] = len(shared[name])
    support = {}
    for name, z, view, w in zip(result.participants, spectra, pair, directions):
        if len(shared[name]) < 4:
            raise ValueError(f"fewer than four held-out blocks with both subgroups in {name}")
        first = view.owner % 2 == 0
        support[name] = _cosine_interval(
            (z[j][:, first] @ w[first], z[j][:, ~first] @ w[~first]) for j in shared[name]
        )
    result.support = support


def evaluate_coupling(data, reference, target, *, rank=1, seed=0, reverse_control=False):
    """Test for a consistent lagged relation between two modalities in different people.

    Supply the usual participant, run and modality mappings of ``TimeSeries``,
    with times in seconds. Both named modalities must share a roster of at
    least four people across runs. Fix the participant order before analysis.
    The reference uses even positions and the target uses odd positions, starting at zero.
    Run order follows the first participant. Clocks must be regular and
    shared within each modality and run. Rates and start times may differ
    between modalities. A gap in any feature excludes that participant for
    the block. At least two complete people per side must remain in each
    of at least six blocks. The participant split never changes.

    Choose ``rank`` (1 to 3 principal directions per modality) in advance.
    The test searches delays from −6 to 6 seconds and flips whole blocks or
    reflected block pairs together across all directions and frequencies.
    Under the null the units must allow independent fair sign flips given
    the observed masks. Do not choose gaps based on the signs of responses.
    Through 12 units the test enumerates signs. Otherwise it uses 999 random
    draws plus the observed statistic. The nonnegative integer ``seed`` also
    controls the delay interval.

    Set ``reverse_control=True`` for an intentional within-run reversal. This
    requires at least six reflected groups and suppresses effect and timing.
    Automatic screens withhold the test for strong common tones but can miss
    them, and they do not detect repeated synchronised artefacts.

    Returns a ``CouplingResult`` with a p-value or the reason the test is
    unavailable. This diagnostic runs independently of either response estimator.
    """
    result = CouplingResult(reference, target, rank, seed)
    try:
        if not isinstance(rank, (int, np.integer)) or not 1 <= rank <= 3:
            raise ValueError("rank must be an integer from 1 to 3")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        runs = _matched_runs(normalize_data(data), result)
        spectra, mirrors, present = _blocks(runs, result)
        weights = [_project(z, rank) for z in spectra]
        _line_screen(runs, weights, result)
        curves = _curves(result.windows, spectra, weights)
        _sign_test(curves, mirrors, reverse_control, result)
    except (ValueError, np.linalg.LinAlgError) as exc:
        result.reason = str(exc)
        return result
    if reverse_control:
        result.effect_reason = result.timing_reason = "reversal control"
        return result
    _delay(curves, result)
    pair = next(iter(runs.values()))
    try:
        directions, known, validation = _heldout_effect(spectra, present, pair, result)
    except (ValueError, np.linalg.LinAlgError) as exc:
        result.effect_reason = str(exc)
        result.support_reason = "held-out effect unavailable"
        return result
    if result.lag is None:
        result.support_reason = "delay unavailable"
    elif result.r_ci[0] <= 0:
        result.support_reason = "held-out interval does not establish positive alignment"
    else:
        try:
            _within_support(spectra, pair, directions, known, validation, result)
        except ValueError as exc:
            result.support_reason = str(exc)
    return result
