"""Frequency-domain estimation of shared response kernels for R-MSRM.

A response delays and smooths the latent. In the frequency domain a delay is a
phase shift that grows with frequency and smoothing is an attenuation that
grows with frequency, so the response of one modality *relative to another* can
be read from how the two modalities' shared signals differ in phase and
amplitude across frequencies. Latent power at every frequency is unknown.
The latent penalty enters only through the cross-fitted loadings.

The procedure is:

1. Fit the model with every response held fixed, on one half of each run.
2. Take the other half's features to the frequency domain. At each frequency
   every feature of every participant is its fitted loading times its
   modality's response times one latent vector shared by everyone, plus noise.
3. Estimate the response parameters, a gain per modality and a noise level per
   modality by maximum likelihood, with the latent profiled out at every
   frequency.
4. Swap the halves, sum the two objectives, and repeat from the new responses.

Fitting loadings and estimating responses on different halves matters: loadings
of a weak modality are regressions on a latent built under the assumed
responses, and on the same data they carry that assumption into the estimate.

Only responses relative to a fixed reference modality are identified.
"""

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import minimize
from scipy.signal.windows import tukey
from sklearn.base import clone

from ._parallel import ordered_tasks, worker_count
from .coupling import (
    CouplingResult,
    _block_results,
    _block_status,
    _block_summary,
    _check_coupling,
    _width_status,
)
from .data import TimeSeries, normalize_data
from .kernels import Gamma, Gaussian, Identity, Kernel, Response
from .lags import peak_delay

# Each modality is used up to this fraction of its own Nyquist frequency.
NYQUIST_FRACTION = 0.8
TAPER = 0.5
MINIMUM_SAMPLES = 16
GAIN_BOUNDS = (-12.0, 12.0)
NOISE_BOUNDS = (-30.0, 30.0)
# The coupling test uses every second frequency: see _Part.thinned.
TEST_STRIDE = 2
# The window's squared transform is taken this many frequency bins either side, at this spacing.
KERNEL_REACH = 4.0
KERNEL_RESOLUTION = 0.25
# Log-likelihood gain over no latent power that a fitted latent spectrum must reach to be used.
SPECTRUM_EVIDENCE = 6.0


def _window(name, grid):
    """Window shape on [0, 1]: ``"tukey"`` for estimation, ``"sine"`` for the coupling test.

    Estimation uses the Tukey window, which tapers only the outer half. The sine window
    was no less biased, but in 40 simulated one-feature Bateman responses it sent one
    decay to its bound and had a root-mean-square peak error of 0.33 s against 0.26 s.
    The test uses the sine window: see ``_Part.thinned``.
    """
    if name == "tukey":
        return tukey(len(grid), TAPER)
    return np.sin(np.pi * grid)


def _window_kernel(name):
    """Offsets in frequency bins and the window's squared transform there, summing to one."""
    grid = np.linspace(0, 1, 4097)
    offsets = np.arange(-KERNEL_REACH, KERNEL_REACH + 0.5 * KERNEL_RESOLUTION, KERNEL_RESOLUTION)
    transform = (_window(name, grid)[None, :] * np.exp(-2j * np.pi * np.outer(offsets, grid))).sum(
        axis=1
    )
    weight = np.abs(transform) ** 2
    return offsets, weight / weight.sum()


def _matern_like(scale, exponent):
    return lambda omega: (1 + (np.asarray(omega) * scale) ** 2) ** (-exponent)


def transfer_function(kernel, omega):
    """Fourier transform of a response kernel at angular frequencies ``omega``.

    The scale is arbitrary: it differs between families and is absorbed by the
    gain every modality is given. Gaussian, Gamma and Identity use closed
    forms; other families are integrated numerically over their support.
    """
    if not isinstance(kernel, Kernel):
        raise ValueError("transfer_function requires a response kernel")
    omega = np.asarray(omega, dtype=float)
    return _transfer(type(kernel), kernel.parameters, omega, kernel)


def _transfer(family, parameters, omega, template):
    if family is Identity:
        return np.ones(len(omega), complex)
    if family is Gaussian:
        return np.exp(-0.5 * (parameters["width"] * omega) ** 2 - 1j * omega * parameters["lag"])
    if family is Gamma:
        return (1 + 1j * omega * parameters["scale"]) ** (-parameters["shape"]) * np.exp(
            -1j * omega * parameters["lag"]
        )
    kernel = template.with_parameters(**parameters)
    lo, hi = kernel.support
    step = min((hi - lo) / 2000, 0.25 * np.pi / max(float(omega.max()), 1e-12))
    grid = np.arange(lo, hi + step, step)
    values = kernel._raw(grid)
    values = values / np.sqrt(np.sum(values * values) * step)
    return (values[None, :] * np.exp(-1j * np.outer(omega, grid))).sum(axis=1) * step


def _spread(kernel):
    """Match Whittle's standard deviation of the absolute response on its support."""
    if isinstance(kernel, Identity):
        return 0.0
    t = np.linspace(*kernel.support, 8193)
    h = np.abs(kernel.evaluate(t))
    mean = np.sum(t * h) / np.sum(h)
    return float(np.sqrt(np.sum((t - mean) ** 2 * h) / np.sum(h)))


@dataclass(frozen=True)
class SpectralTiming:
    """A reference-relative estimate with an optional participant jackknife standard error."""

    value: float
    se: float = np.nan
    status: str = "untested"

    @property
    def established(self):
        """Whether the search settled, the response is interior and coupling passed."""
        return self.status == "established"

    def __str__(self):
        value = f"{self.value:.3f}"
        timing = f"{value} established" if self.established else f"[{value}] {self.status}"
        return f"{timing} (SE {self.se:.3f})" if np.isfinite(self.se) else timing


def _timing_status(modality, settled, bounded, coupling, checks, delay, kernels):
    """Whittle's precedence for timing relative to a fixed reference."""
    if not settled:
        return "not converged"
    if modality in bounded:
        return "at bound"
    if modality in checks:
        return _block_status(checks[modality], delay, kernels)
    if coupling is None:
        return "untested"
    p = coupling[modality]["p_value"]
    if p <= 0.05:
        return "established"
    return f"not established ({modality} coupling test p = {p:.2f})"


@dataclass(frozen=True)
class SpectralResponses:
    """Response kernels estimated in the frequency domain.

    ``kernels`` holds one kernel per modality; those that were not estimated
    are returned unchanged. They are relative to ``reference``, whose response
    was held fixed: with two Gaussian responses, for example, only the lag
    difference and the difference of squared widths are determined by the
    data, so the reported width of the estimated modality depends on the
    width assumed for the reference.

    ``peak_delay``, ``squared_width_difference`` and ``relative_width`` map each
    estimated modality to a ``SpectralTiming``. The first two subtract the
    reference's peak delay and squared temporal spread, respectively.
    Spread is the standard deviation of the absolute kernel normalized as a
    density, zero for Identity. Relative width is the signed square root of
    the squared-width difference. A timing requires a settled final search
    and no response parameter of that modality in ``at_bounds``.

    With ``coupling="blocks"``, ``coupling_results`` maps each estimated modality
    to its ``CouplingResult`` against the reference. Only a peak delay can be
    established. It must agree with a supported block delay as described in
    ``estimate_responses``. Widths remain conditional on coupling.

    With ``jackknife=True``, ``jackknife`` counts usable and failed participant
    omissions. Among usable fits it also counts those with a response at a
    bound (``at_bounds``) and those whose final search did not settle
    (``unsettled``). Each timing's ``se`` is NaN when the jackknife was skipped
    or fewer than three fits were usable.

    ``coupling`` is reserved for the legacy surrogate test. For each estimated
    modality it gives ``p_value``, the share of phase-randomized surrogates
    that fit at least as well as the data, and ``z``, the data's objective in
    standard deviations of the surrogates' (negative is better than
    surrogates). A large ``p_value`` means no timing relation between that
    modality and the others was detected, and its kernel should not be
    interpreted.

    ``status`` is "untested" when the coupling test was skipped and "tested"
    when requested. Check individual timing statuses for evidence. An unsettled
    final search takes precedence with "not converged". ``search`` gives
    its stop reason, largest absolute gradient entry, whether the endpoint
    failed or settled, and the number of unsettled starts in that round.

    ``history`` lists the estimated parameters after each round, ``gains`` and
    ``noise`` are nuisance estimates (noise as log variance per frequency
    band), and ``notes`` lists limitations on the estimate.
    """

    kernels: dict
    reference: str
    coupling: dict | None
    history: tuple
    gains: dict
    noise: dict
    objective: float
    notes: tuple = field(default_factory=tuple)
    status: str = "untested"
    search: dict = field(default_factory=dict)
    peak_delay: dict[str, SpectralTiming] = field(default_factory=dict)
    squared_width_difference: dict[str, SpectralTiming] = field(default_factory=dict)
    relative_width: dict[str, SpectralTiming] = field(default_factory=dict)
    at_bounds: tuple[str, ...] = ()
    jackknife: dict[str, int] | None = field(default=None, repr=False)
    coupling_results: dict[str, CouplingResult] = field(default_factory=dict, repr=False)

    def summary(self):
        """Show the coupling tests, relative timing, response bounds and notes."""
        lines = [f"objective {self.objective:.2f}, reference modality {self.reference}"]
        if self.jackknife is not None:
            counts = self.jackknife
            lines.append(
                f"Participant jackknife: {counts['usable']} usable, {counts['failed']} failed "
                f"({counts['at_bounds']} at bounds, {counts['unsettled']} unsettled among usable)"
            )
        if self.jackknife is None or self.jackknife["usable"] < 3:
            lines.append("Timing standard errors are unavailable.")
        for m, delay in self.peak_delay.items():
            test = self.coupling[m] if self.coupling is not None else None
            tested = (
                f"p = {test['p_value']:.3f} ({test['surrogates']} surrogates)"
                if test
                else "not run"
            )
            if m in self.coupling_results:
                tested = _block_summary(self.coupling_results[m])
            lines.append(f"{m}: coupling test {tested}")
            lines.append(f"  peak delay                {delay}")
            lines.append(f"  squared-width difference  {self.squared_width_difference[m]}")
            lines.append(f"  relative width            {self.relative_width[m]}")
        if self.coupling_results:
            lines.append("The block test does not establish widths.")
        if self.at_bounds:
            lines.append("at bounds: " + ", ".join(self.at_bounds))
        lines.extend(f"note: {note}" for note in self.notes)
        return "\n".join(lines)

    def fixed_responses(self, responses):
        """``responses`` with every modality's kernel fixed at its estimate."""
        if not isinstance(responses, Mapping) or not all(
            isinstance(r, Response) for r in responses.values()
        ):
            raise ValueError("responses must map modality names to Response objects")
        return {
            m: replace(
                r, kernel=self.kernels.get(m, r.initial_kernel()), estimate=False, fixed=None
            )
            for m, r in responses.items()
        }


def _halves(data):
    """Two datasets holding the first and second half of every run."""
    folds = ({}, {})
    for run in dict.fromkeys(r for runs in data.values() for r in runs):
        series = [ts for runs in data.values() for ts in runs.get(run, {}).values()]
        cut = 0.5 * (min(ts.times[0] for ts in series) + max(ts.times[-1] for ts in series))
        for s, runs in data.items():
            for m, ts in runs.get(run, {}).items():
                first = ts.times < cut
                for fold, keep in zip(folds, (first, ~first)):
                    if keep.sum() < MINIMUM_SAMPLES:
                        raise ValueError(
                            f"half of run {run!r} has fewer than {MINIMUM_SAMPLES} samples of "
                            f"{s}/{m}: the recording is too short to cross-fit"
                        )
                    fold.setdefault(s, {}).setdefault(run, {})[m] = TimeSeries(
                        ts.values[keep], ts.times[keep], ts.mask[keep]
                    )
    return folds


def _delay(kernel):
    """Where a response puts the latent in time: its mean delay where that is closed form."""
    if type(kernel) is Gamma:
        return float(kernel.lag + kernel.shape * kernel.scale)
    return peak_delay(kernel)


class _Part:
    """Sufficient statistics of one held-out run half.

    At angular frequency w, the windowed transform of participant s's features in
    modality m is modelled as ``direction_m(w) * W_sm @ z(w) + noise``, with ``W_sm`` the
    fitted loadings, ``z(w)`` one latent vector shared by everyone, and noise of equal
    variance across a modality's standardized features. Nothing is inverted per
    modality, so a modality with fewer features than factors is one more set of
    equations. The statistics needed are, per modality, ``sum_s W_sm' y_sm(w)``
    (``weighted``), ``sum_s |y_sm(w)|^2`` (``power``) and ``sum_s W_sm' W_sm`` (``gram``).
    """

    def __init__(self, model, runs, run, modalities, bands, delays, window="tukey"):
        # Participants are taken per modality: the latent is shared, so someone recorded in
        # one modality only still informs that modality's statistics.
        self.delays = np.array([delays[m] for m in modalities], float)
        subjects = {m: [s for s in runs if m in runs[s].get(run, {})] for m in modalities}
        present = [m for m in modalities if subjects[m]]
        series = {(s, m): runs[s][run][m] for m in present for s in subjects[m]}
        steps = {
            m: float(np.median([np.median(np.diff(series[s, m].times)) for s in subjects[m]]))
            for m in present
        }
        start = max(ts.times[0] - delays[m] for (_, m), ts in series.items())
        stop = min(ts.times[-1] - delays[m] for (_, m), ts in series.items())
        if stop - start < MINIMUM_SAMPLES * max(steps.values()):
            raise ValueError(
                f"run {run!r} is too short for the response delays: after aligning the "
                "modalities, too little of each half is shared"
            )
        shape_grid = np.linspace(0, 1, 4097)
        shape = _window(window, shape_grid)
        # Frequencies are spaced by the window every series shares, not by the longest series:
        # a finer grid would only add frequencies the window cannot tell apart.
        duration = stop - start
        bins, self.kernel = _window_kernel(window)
        self.offsets = 2 * np.pi * bins / duration
        count = int(np.floor(NYQUIST_FRACTION * duration / (2 * min(steps.values()))))
        self.omega = 2 * np.pi * np.arange(1, count + 1) / duration
        self.available = np.array(
            [
                self.omega <= NYQUIST_FRACTION * np.pi / steps[m]
                if m in steps
                else np.zeros(count, bool)
                for m in modalities
            ],
            float,
        )
        self.irregular = tuple(
            m
            for m in present
            if any(np.ptp(np.diff(series[s, m].times)) > 0.01 * steps[m] for s in subjects[m])
        )
        factors = model.loadings_[subjects[present[0]][0]][present[0]].shape[1]
        n_modalities, n_frequencies = len(modalities), len(self.omega)
        self.count = np.zeros(n_modalities)
        self.gram = np.zeros((n_modalities, factors, factors))
        self.weighted = np.zeros((n_modalities, n_frequencies, factors), complex)
        self.power = np.zeros((n_modalities, n_frequencies))
        for i, m in enumerate(modalities):
            for s in subjects[m]:
                ts = series[s, m]
                stats = model.preprocessing_[s][m]
                loadings = np.asarray(model.loadings_[s][m], float)
                # Guards against a scale that is rounding error of a constant feature.
                usable = ~np.asarray(stats["constant_features"], bool) & (
                    stats["scale"] > 1e-10 * (1 + np.abs(stats["mean"]))
                )
                values = np.zeros(ts.values.shape)
                values[:, usable] = (ts.values[:, usable] - stats["mean"][usable]) / stats["scale"][
                    usable
                ]
                values = np.where(ts.mask, values, 0.0)
                loadings = np.where(usable[:, None], loadings, 0.0)
                # One window in latent time: each modality's copy is shifted by its delay, so
                # every modality weights the same stretch of latent. A window fixed in clock
                # time leaves delayed modalities seeing a different stretch at the edges, which
                # pulls lags toward zero by an amount that grows as the recording shortens.
                position = (ts.times - delays[m] - start) / (stop - start)
                window = np.interp(position, shape_grid, shape, left=0.0, right=0.0)
                window = window / np.sqrt(np.sum(window**2))
                basis = np.exp(-1j * np.outer(self.omega, ts.times))
                transformed = basis @ ((values - values.mean(axis=0)) * window[:, None])
                self.weighted[i] += transformed @ loadings
                self.power[i] += (np.abs(transformed) ** 2).sum(axis=1)
                self.gram[i] += loadings.T @ loadings
                self.count[i] += usable.sum()
        self.weighted *= self.available[:, :, None]
        self.power *= self.available
        self.band = np.zeros((n_modalities, n_frequencies), int)
        for i, m in enumerate(modalities):
            n = int(self.available[i].sum())
            if 0 < n < 4 * bands:
                raise ValueError(
                    f"noise_bands={bands} leaves fewer than four frequencies per band for "
                    f"{m!r} in run {run!r} ({n} frequencies): use fewer bands"
                )
            self.band[i, :n] = np.minimum((np.arange(n) * bands) // max(n, 1), bands - 1)

    def thinned(self, stride):
        """A copy keeping every ``stride``-th frequency, for the coupling test.

        A window makes neighbouring frequencies correlated. Surrogates with an
        independent phase at every frequency lack that correlation, so chance agreement
        in the data looks like a lag. The test therefore windows the data with a sine
        window: its square is a Hann window, whose transform vanishes two or more
        frequencies away, so for a flat spectrum every second frequency is uncorrelated
        with the others kept. With the Tukey window 7.9% of 2,400 uncoupled simulations
        reached p <= 0.05 and with the sine window 6.8% (nominal 4.9%); ``_coupling``
        explains the rest.
        """
        part = copy.copy(self)
        keep = slice(None, None, stride)
        part.omega = self.omega[keep]
        part.available = self.available[:, keep]
        part.weighted = self.weighted[:, keep].copy()
        part.power = self.power[:, keep]
        part.band = self.band[:, keep]
        return part

    def direction(self, i, family, parameters, template, spectrum):
        """Modality ``i``'s response at this part's frequencies.

        With ``spectrum`` None this is the transfer function. Otherwise it is the part of
        the modality's windowed coefficient that is coherent with the latent's own
        windowed coefficient. A window mixes neighbouring frequencies, so the coefficient
        at ``w`` is an average of the response near ``w``, weighted by the window's squared
        transform and the latent's power there, with the phase the modality's shifted
        window adds. For a response that changes within the window's bandwidth (a wide
        kernel on a short recording) the plain transfer function overstates the
        attenuation and widths come out too narrow. ``spectrum`` is ``"flat"`` or a
        function of angular frequency.
        """
        if spectrum is None:
            return _transfer(family, parameters, self.omega, template)
        omega = self.omega[:, None] + self.offsets[None, :]
        # Frequencies and offsets share a grid of fractions of a bin, so neighbouring
        # frequencies reuse most points: each distinct one is transformed once.
        step = self.offsets[1] - self.offsets[0]
        index, inverse = np.unique(np.rint(omega / step).astype(np.int64), return_inverse=True)
        transfer = _transfer(family, parameters, index * step, template)[inverse].reshape(
            omega.shape
        )
        weight = self.kernel[None, :] * (1.0 if spectrum == "flat" else spectrum(omega))
        phase = np.exp(1j * self.offsets * self.delays[i])[None, :]
        return (weight * phase * transfer).sum(axis=1) / weight.sum(axis=1)

    def latent_power(self, directions, noise):
        """Per frequency, the fitted latent's power and the part of it that noise contributes."""
        variance = np.exp(np.take_along_axis(noise, self.band, axis=1))
        directions = directions * self.available
        r = np.einsum("mf,mfk->fk", np.conj(directions) / variance, self.weighted)
        q = np.einsum("mf,mkl->fkl", np.abs(directions) ** 2 / variance, self.gram)
        values, vectors = np.linalg.eigh(q)
        coordinates = np.einsum("fkl,fk->fl", np.conj(vectors), r)
        keep = values > 1e-10 * values[:, -1:]
        inverse = keep / np.where(keep, values, 1.0)
        return (np.abs(coordinates) ** 2 * inverse**2).sum(axis=1), inverse.sum(axis=1)

    def objective(self, directions, noise):
        """Negative log likelihood with the latent profiled out at every frequency.

        The latent vector at a frequency has a free covariance. Its maximum-likelihood
        value has rank one, and the profiled objective depends on the data only through
        ``e = r^H Q^+ r``, the fitted latent's standardized energy: ``log e + 1 - e``
        where ``e > 1`` and zero otherwise.
        """
        variance = np.exp(np.take_along_axis(noise, self.band, axis=1))
        directions = directions * self.available
        r = np.einsum("mf,mfk->fk", np.conj(directions) / variance, self.weighted)
        q = np.einsum("mf,mkl->fkl", np.abs(directions) ** 2 / variance, self.gram)
        values, vectors = np.linalg.eigh(q)
        coordinates = np.einsum("fkl,fk->fl", np.conj(vectors), r)
        keep = values > 1e-10 * values[:, -1:]
        energy = (np.abs(coordinates) ** 2 / np.where(keep, values, 1.0) * keep).sum(axis=1)
        fitted = np.where(energy > 1, np.log(np.maximum(energy, 1.0)) + 1 - energy, 0.0)
        logdet = (self.count[:, None] * self.available * np.log(variance)).sum()
        return float(logdet + fitted.sum() + (self.power / variance).sum())


def _endpoint(result, start):
    """Use the Whittle stationarity thresholds even if L-BFGS-B stopped early.

    When its first line search finds no acceptable step, L-BFGS-B returns the
    start and reports the zero decrease as convergence. That is a failed line
    search unless the gradient there is small.
    """
    gradient = float(np.max(np.abs(result.jac)))
    failed = not (np.isfinite(result.fun) and np.isfinite(gradient))
    small = gradient <= max(1e-3, 1e-6 * abs(result.fun))
    converged = bool(result.success) and (small or not np.array_equal(result.x, start))
    if failed:
        stop = "non-finite"
    elif converged:
        stop = "converged"
    else:
        stop = "budget" if result.status == 1 else "line search"
    return dict(
        stop=stop,
        gradient=gradient,
        failed=failed,
        settled=not failed and (converged or small),
    )


def _better(run, other):
    """A usable endpoint beats a failed one, even if it has not settled."""
    if run.search["failed"] != other.search["failed"]:
        return other.search["failed"]
    return run.fun < other.fun


class _Problem:
    def __init__(self, parts, modalities, responses, kernels, reference, bands):
        self.parts, self.modalities, self.bands = parts, modalities, bands
        self.reference = modalities.index(reference)
        self.kernels = [kernels[m] for m in modalities]
        self.free = [responses[m].free_parameters for m in modalities]
        self.positive = [type(k).positive_parameters for k in self.kernels]
        self.bounds = []
        for m, free, positive in zip(modalities, self.free, self.positive):
            limits = responses[m].parameter_bounds()
            self.bounds += [
                tuple(np.log(limits[p])) if p in positive else tuple(limits[p]) for p in free
            ]
        self.n_kernel = len(self.bounds)
        self.n_gain = len(modalities) - 1
        self.gain_index = [i for i in range(len(modalities)) if i != self.reference]
        # Latent spectrum for coherent directions: None, "flat" or a function (see _Part.direction).
        self.spectrum = None

    def all_bounds(self):
        return (
            self.bounds
            + [GAIN_BOUNDS] * self.n_gain
            + [NOISE_BOUNDS] * (len(self.modalities) * self.bands)
        )

    def parameters(self, theta):
        """Kernel parameter dictionaries from the coordinate vector."""
        out, i = [], 0
        for kernel, free, positive in zip(self.kernels, self.free, self.positive):
            values = dict(kernel.parameters)
            for name in free:
                values[name] = float(np.exp(theta[i])) if name in positive else float(theta[i])
                i += 1
            out.append(values)
        return out

    def start(self):
        theta = []
        for kernel, free, positive in zip(self.kernels, self.free, self.positive):
            theta += [
                np.log(kernel.parameters[p]) if p in positive else kernel.parameters[p]
                for p in free
            ]
        theta = np.array(theta + [0.0] * self.n_gain, float)
        # Noise starts at each modality's mean projected power: correct when nothing is shared.
        count = sum(p.count * p.available.sum(axis=1) for p in self.parts)
        level = np.log(sum(p.power.sum(axis=1) for p in self.parts) / np.maximum(count, 1))
        return np.concatenate([theta, np.repeat(level, self.bands)])

    def _unpack(self, theta):
        gains = np.zeros(len(self.modalities))
        gains[self.gain_index] = theta[self.n_kernel : self.n_kernel + self.n_gain]
        noise = theta[self.n_kernel + self.n_gain :].reshape(len(self.modalities), self.bands)
        return self.parameters(theta), gains, noise

    def _directions(self, part, parameters, gains):
        return np.array(
            [
                np.exp(g) * part.direction(i, type(k), p, k, self.spectrum)
                for i, (g, k, p) in enumerate(zip(gains, self.kernels, parameters))
            ]
        )

    def objective(self, theta):
        try:
            parameters, gains, noise = self._unpack(theta)
            total = 0.0
            for part in self.parts:
                total += part.objective(self._directions(part, parameters, gains), noise)
        except ValueError:  # a parameter combination the family rejects
            return np.inf
        return total if np.isfinite(total) else np.inf

    def fit_spectrum(self, theta):
        """Scale and exponent of the latent's power ``(1 + (w * scale)^2)^-exponent``, or None.

        The power is the profiled latent's at ``theta``, with the noise it carries
        added to the model as a known floor.
        """
        parameters, gains, noise = self._unpack(theta)
        omega, raw, floor = [], [], []
        for part in self.parts:
            power, trace = part.latent_power(self._directions(part, parameters, gains), noise)
            used = part.available[self.reference] > 0
            omega.append(part.omega[used]), raw.append(power[used]), floor.append(trace[used])
        omega, raw, floor = map(np.concatenate, (omega, raw, floor))

        def loss(x):
            mean = np.exp(x[0]) * (1 + (omega * np.exp(x[1])) ** 2) ** (-x[2]) + floor
            return float(np.sum(np.log(mean) + raw / mean))

        # The floor grows without limit where the responses pass little, so the mean excess
        # over it can be negative with a strong latent; the largest excess cannot.
        amplitude = max(float(np.max(raw - floor)), 1e-12)
        best = None
        for scale in (1.0, 4.0, 15.0):
            x0 = np.array([np.log(amplitude), np.log(scale), 1.5])
            result = minimize(
                loss,
                x0,
                method="L-BFGS-B",
                bounds=[(-40, 40), (np.log(0.05), np.log(200.0)), (0.0, 6.0)],
            )
            if best is None or result.fun < best.fun:
                best = result
        # Without latent power above the noise floor the shape is not identified and the
        # optimizer returns its start: the caller then keeps a flat spectrum.
        without = float(np.sum(np.log(floor) + raw / floor))
        if not np.isfinite(best.fun) or without - best.fun < SPECTRUM_EVIDENCE:
            return None
        return float(np.exp(best.x[1])), float(best.x[2])

    def lag_coordinates(self):
        index, i = [], 0
        for free in self.free:
            for name in free:
                if name == "lag":
                    index.append(i)
                i += 1
        return index

    def solve(self, starts, initial=None):
        """Search across starting lags or refit from a single supplied estimate."""
        base = self.start() if initial is None else initial
        lag_index = self.lag_coordinates() if initial is None else []
        bounds, best = self.all_bounds(), None
        unsettled = 0
        for fraction in starts if lag_index else (None,):
            x0 = base.copy()
            for i in lag_index:
                lo, hi = bounds[i]
                x0[i] = lo + fraction * (hi - lo)
            result = minimize(self.objective, x0, method="L-BFGS-B", bounds=bounds)
            result.search = _endpoint(result, x0)
            unsettled += not result.search["settled"]
            if best is None or _better(result, best):
                best = result
        best.search["unsettled"] = unsettled
        return best


def _validated(model, responses, reference):
    if not isinstance(responses, Mapping) or not responses:
        raise ValueError("the model needs explicit responses to estimate")
    estimated = [m for m, r in responses.items() if r.free_parameters]
    if not estimated:
        raise ValueError("no response has parameters to estimate")
    for m in estimated:
        if responses[m].pooling != "shared":
            raise ValueError(
                f"frequency-domain estimation needs pooling='shared' for {m!r}; "
                "participant-specific responses are estimated by MultimodalSRM.fit"
            )
    fixed = [m for m in responses if m not in estimated]
    if reference is None:
        if not fixed:
            raise ValueError(
                "only responses relative to a reference are identified: hold one modality's "
                "response fixed with Response(kernel, estimate=False)"
            )
        reference = fixed[0]
    elif reference not in fixed:
        raise ValueError(f"reference {reference!r} must be a modality with a fixed response")
    return estimated, reference


def estimate_responses(
    model,
    data,
    *,
    reference=None,
    rounds=3,
    noise_bands=1,
    coupling=None,
    surrogates=0,
    jackknife=False,
    lag_starts=5,
    random_state=None,
    n_jobs=1,
):
    """Estimate shared response kernels of a ``MultimodalSRM`` in the frequency domain.

    ``model`` is an unfitted ``MultimodalSRM`` whose ``responses`` mark what to
    estimate, exactly as for ``fit``: free parameters, ``fixed`` values and
    ``bounds`` are all honoured. At least one modality must have a fixed
    response (``estimate=False``); ``reference`` names which one sets the
    scale, by default the first. The model itself is not modified or fitted.

    ``rounds`` is the number of times the loadings are refitted and the data
    re-windowed at the newly estimated responses. Each modality is windowed in
    latent time, shifted by its current delay, so the first round is biased
    toward the starting lags on short recordings and later rounds remove that;
    three is enough in simulations. Each response is also corrected for the
    window's mixing of neighbouring frequencies, which removes most of the bias
    toward narrow widths on short recordings; the correction assumes a flat
    latent spectrum in the first round and uses the spectrum fitted in the round
    before after that. ``noise_bands`` lets
    each modality's noise level differ across that many frequency bands, which
    matters when noise is autocorrelated. ``lag_starts`` is the number of
    starting lags tried across each lag's bounds.

    Request ``coupling="blocks"`` to run ``evaluate_coupling`` against the
    reference with times in seconds, rank ``min(3, model.n_factors)`` and seed 0.
    For Gaussian or identity responses an interior, settled peak delay needs
    p <= 0.05, a positive held-out effect interval, within-modality support
    and agreement with the diagnostic's delay interval inside ±6 s.
    For asymmetric responses ``"timing compatible"`` compares predicted
    block alignment with that interval, without establishing the peak.
    Double gammas contribute 5 s to the planned window centre, target
    minus reference. Slow clocks use shorter blocks and local line checks. Widths
    cannot be established by this test. Alternatively, ``surrogates`` requests
    the legacy phase-randomization test (at least 19 to reach p = 0.05).
    By default neither test runs.

    ``jackknife=True`` requires at least three participants. It refits all
    rounds once per omitted participant, starting from the full estimate
    without repeating the lag grid or coupling test. Timing standard errors
    use the usable refits, including those at bounds. They cannot capture
    recording-level variation shared by all participants. ``n_jobs`` runs surrogate
    and jackknife fits in that many worker processes (-1 for every core).

    Returns a ``SpectralResponses``. Inspect ``result.summary()`` before fitting
    with ``model.set_params(responses=result.fixed_responses(model.responses)).fit(data)``.

    Estimated responses must be shared across participants. A modality may have
    fewer features than the model has factors, and participants need not have
    every modality. Series are assumed regularly sampled within a run. Missing samples are set to the
    feature's mean, so heavy missingness biases the estimate toward no
    coupling. A family with three free parameters (onset, shape and scale)
    trades them against each other: compare ``peak_delay`` of the result, not
    the individual parameters.
    """
    responses = model.responses
    estimated, reference = _validated(model, responses, reference)
    counts = dict(
        rounds=rounds, noise_bands=noise_bands, surrogates=surrogates, lag_starts=lag_starts
    )
    for name, value in counts.items():
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
        if value < (0 if name == "surrogates" else 1):
            raise ValueError(
                "rounds, noise_bands and lag_starts must be positive and surrogates nonnegative"
            )
    _check_coupling(coupling, surrogates)
    worker_count(n_jobs, max(1, surrogates))
    data = normalize_data(data)
    if not isinstance(jackknife, (bool, np.bool_)):
        raise ValueError("jackknife must be Boolean")
    if jackknife and len(data) < 3:
        raise ValueError("jackknife requires at least 3 participants")
    present = {m for runs in data.values() for mods in runs.values() for m in mods}
    for m in responses:
        if m not in present:
            raise ValueError(f"no data for modality {m!r}")
    result, theta = _fit_responses(
        model,
        data,
        estimated,
        reference,
        rounds,
        noise_bands,
        lag_starts=lag_starts,
        blocks=coupling == "blocks",
        surrogates=surrogates,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    if not jackknife:
        return result
    tasks = [
        (model, data, s, estimated, reference, rounds, noise_bands, result.kernels, theta)
        for s in data
    ]
    return _jackknife(result, ordered_tasks(_leave_one_out, tasks, n_jobs))


def _fit_responses(
    model,
    data,
    estimated,
    reference,
    rounds,
    noise_bands,
    *,
    lag_starts=1,
    blocks=False,
    surrogates=0,
    random_state=None,
    n_jobs=1,
    warm_start=None,
):
    """Cross-fit the loadings and return the response fit and its final coordinates."""
    responses = model.responses
    notes = []
    modalities = list(responses)
    halves = _halves(data)
    if warm_start is None:
        kernels = {m: r.initial_kernel() for m, r in responses.items()}
        initial = None
    else:
        kernels, initial = warm_start
    fractions = np.linspace(0, 1, lag_starts + 2)[1:-1]
    history, problem, best, first = [], None, None, None
    # Directions are coherent with the windowed latent (see _Part.direction). The latent's
    # spectrum is taken flat in the first round and fitted to the previous round after that.
    spectrum, owns, tested = "flat", [], []
    for number in range(rounds):
        fixed = {
            m: replace(r, kernel=kernels[m], estimate=False, fixed=None)
            for m, r in responses.items()
        }
        parts, delays = [], {m: _delay(kernels[m]) for m in modalities}
        for fitted_on, held_out in ((0, 1), (1, 0)):
            half = clone(model).set_params(responses=fixed, lag_init=None).fit(halves[fitted_on])
            if surrogates and first is None:
                # The coupling test windows the data its own way (see _Part.thinned) and
                # also needs each fit with the half it was fitted on.
                own = []
                for fold, group in ((held_out, tested), (fitted_on, own)):
                    for run in dict.fromkeys(r for runs in halves[fold].values() for r in runs):
                        group.append(
                            _Part(half, halves[fold], run, modalities, noise_bands, delays, "sine")
                        )
                owns.append(own)
            for run in dict.fromkeys(r for runs in halves[held_out].values() for r in runs):
                parts.append(_Part(half, halves[held_out], run, modalities, noise_bands, delays))
        problem = _Problem(parts, modalities, responses, kernels, reference, noise_bands)
        problem.spectrum = spectrum
        if first is None:
            # The test uses plain transfer functions: coherent ones did not change its rates.
            first = _Problem(
                tested or parts, modalities, responses, kernels, reference, noise_bands
            )
        best = problem.solve(fractions, initial=initial)
        if best.search["failed"]:
            if warm_start is not None:
                # A failed endpoint may not even define a kernel for the next round.
                return None, None
            notes.append(
                f"all starts failed in round {number + 1} with a non-finite objective or gradient, "
                "so the round's estimate is unusable"
            )
        elif not best.search["settled"]:
            notes.append(f"round {number + 1} did not converge ({best.search['stop']})")
        if warm_start is not None:
            initial = best.x
        if number + 1 < rounds:
            fitted = problem.fit_spectrum(best.x)
            spectrum = "flat" if fitted is None else _matern_like(*fitted)
        parameters = problem.parameters(best.x)
        kernels = {
            **kernels,
            **{m: kernels[m].with_parameters(**p) for m, p in zip(modalities, parameters)},
        }
        history.append(
            {
                m: {p: kernels[m].parameters[p] for p in responses[m].free_parameters}
                for m in estimated
            }
        )
    at_bounds, bounded = [], set()
    for (lo, hi), value, (m, p) in zip(
        problem.bounds,
        best.x[: problem.n_kernel],
        [(m, p) for m, free in zip(modalities, problem.free) for p in free],
    ):
        if min(value - lo, hi - value) <= 1e-6 * max(1.0, hi - lo):
            at_bounds.append(f"{m}.{p}")
            bounded.add(m)
            notes.append(f"{m}.{p} at a bound")
    for m in sorted({m for part in problem.parts for m in part.irregular}):
        notes.append(f"{m} is not regularly sampled: its usable frequencies are approximate")
    coupling = None
    coupling_results = {}
    if blocks:
        coupling_results = _block_results(data, reference, estimated, model.n_factors, kernels)
        status = "tested"
    elif surrogates:
        # Tested on the first round, whose loadings were fitted under the starting responses.
        # Later rounds fit loadings under responses estimated from these same data, which
        # favours the data over surrogates.
        coupling, test_notes = _coupling(
            first, owns, modalities, estimated, fractions, surrogates, random_state, n_jobs
        )
        notes.extend(test_notes)
        status = "tested"
    else:
        status = "untested"
        notes.append("coupling test was not run, so estimates are conditional on coupling")
    if not best.search["settled"]:
        status = "not converged"
    peaks, differences, widths = {}, {}, {}
    reference_peak = peak_delay(kernels[reference])
    reference_variance = _spread(kernels[reference]) ** 2
    for m in estimated:
        delay = peak_delay(kernels[m]) - reference_peak
        delay_status = _timing_status(
            m, best.search["settled"], bounded, coupling, coupling_results, delay, kernels
        )
        peaks[m] = SpectralTiming(delay, status=delay_status)
        width_status = _width_status(delay_status, blocks)
        d = _spread(kernels[m]) ** 2 - reference_variance
        differences[m] = SpectralTiming(d, status=width_status)
        widths[m] = SpectralTiming(float(np.sign(d) * np.sqrt(abs(d))), status=width_status)
    gains = np.zeros(len(modalities))
    gains[problem.gain_index] = best.x[problem.n_kernel : problem.n_kernel + problem.n_gain]
    noise = best.x[problem.n_kernel + problem.n_gain :].reshape(len(modalities), noise_bands)
    result = SpectralResponses(
        kernels=kernels,
        reference=reference,
        coupling=coupling,
        coupling_results=coupling_results,
        history=tuple(history),
        gains={m: float(np.exp(g)) for m, g in zip(modalities, gains)},
        noise={m: tuple(float(v) for v in row) for m, row in zip(modalities, noise)},
        objective=float(best.fun),
        notes=tuple(notes),
        status=status,
        search=best.search,
        peak_delay=peaks,
        squared_width_difference=differences,
        relative_width=widths,
        at_bounds=tuple(at_bounds),
    )
    return result, best.x


def _leave_one_out(model, data, omitted, estimated, reference, rounds, noise_bands, kernels, theta):
    """Refit without one participant, keeping the original response bounds."""
    subset = {s: runs for s, runs in data.items() if s != omitted}
    present = {m for runs in subset.values() for mods in runs.values() for m in mods}
    if not model.responses.keys() <= present:
        # The omitted participant was the only one with a required modality.
        return None
    fit, _ = _fit_responses(
        model, subset, estimated, reference, rounds, noise_bands, warm_start=(kernels, theta)
    )
    return fit


def _jackknife(result, fits):
    """Compute each timing quantity's standard error across usable omissions."""
    usable = [fit for fit in fits if fit is not None]
    n = len(usable)
    counts = dict(
        usable=n,
        failed=len(fits) - n,
        at_bounds=sum(bool(fit.at_bounds) for fit in usable),
        unsettled=sum(not fit.search["settled"] for fit in usable),
    )
    if n < 3:
        return replace(result, jackknife=counts)

    def with_errors(name):
        timings = {}
        for m, timing in getattr(result, name).items():
            values = np.array([getattr(fit, name)[m].value for fit in usable])
            se = np.sqrt((n - 1) / n * np.sum((values - values.mean()) ** 2))
            timings[m] = replace(timing, se=float(se))
        return timings

    return replace(
        result,
        jackknife=counts,
        peak_delay=with_errors("peak_delay"),
        squared_width_difference=with_errors("squared_width_difference"),
        relative_width=with_errors("relative_width"),
    )


def _alignment(owns, i, kernels, phases):
    """Rotation that re-pairs modality ``i``'s factors with the others' under a surrogate.

    ``owns`` are one cross-fit direction's loadings with the run halves they were fitted
    on and ``phases`` the surrogate phases of those halves. The fit paired the modalities'
    factors by their in-sample cross-covariance; given the surrogate instead it would
    have paired them by the surrogate's. That refit is approximated by the orthogonal
    polar factor of the surrogate's cross-covariance ``C``: loadings ``W`` become
    ``W @ R`` with ``C @ R`` symmetric and positive semidefinite.
    """
    factors = owns[0].gram.shape[1]
    cross = np.zeros((factors, factors))
    for own, phase in zip(owns, phases):
        transfer = [_transfer(type(k), k.parameters, own.omega, k) for k in kernels]
        turned = np.conj(own.weighted[i] * np.exp(2j * np.pi * phase)[:, None])
        for m in range(len(kernels)):
            if m != i:
                # Both modalities estimate the latent as conj(response) times their projected
                # transform; this is the real part of the product of those two estimates.
                weight = np.conj(transfer[m]) * transfer[i] * own.available[m] * own.available[i]
                cross += np.real(np.einsum("f,fj,fl->jl", weight, own.weighted[m], turned))
    # Where the surrogate says nothing about a pairing (a cross-covariance of deficient rank),
    # the small multiple of the identity keeps the fitted pairing instead of an arbitrary one.
    scale = np.linalg.norm(cross, 2)
    u, _, vt = np.linalg.svd(cross + 1e-8 * scale * np.eye(factors))
    return vt.T @ u.T


def _surrogate_objective(problem, owns, i, phases, starts):
    """Best objective and search diagnostics of one surrogate of modality ``i``."""
    surrogate = copy.copy(problem)
    surrogate.parts = [copy.copy(part) for part in problem.parts]
    runs = len(surrogate.parts) // 2
    for d in (0, 1):
        rotation = _alignment(owns[d], i, problem.kernels, phases[d])
        for r in range(runs):
            part = surrogate.parts[d * runs + r]
            turn = np.exp(2j * np.pi * phases[1 - d][r][::TEST_STRIDE])[:, None]
            part.weighted, part.gram = part.weighted.copy(), part.gram.copy()
            part.weighted[i] = (part.weighted[i] * turn) @ rotation
            part.gram[i] = rotation.T @ part.gram[i] @ rotation
    best = surrogate.solve(starts)
    return float(best.fun), best.search


def _coupling(problem, owns, modalities, estimated, fractions, surrogates, random_state, n_jobs=1):
    """Phase-randomization test of each estimated modality's timing relation to the rest.

    A surrogate multiplies one modality's projected transform by an independent
    random phase at every frequency. That keeps the modality's spectrum and its
    agreement across participants and factors, removes any phase relation to the
    other modalities, and introduces no discontinuity in time. (Randomizing phases
    of the unwindowed series instead adds the wrap-around jump to every surrogate:
    182 of 400 uncoupled simulations then reached p <= 0.05.)

    Both halves of every run are randomized, and each cross-fit direction's loadings
    are re-paired to the surrogate of the half they were fitted on (``_alignment``).
    Loadings pair the modalities' factors by their half's chance cross-covariance,
    and the two directions exchange halves, so without coupling the two directions'
    statistics are positively correlated. Surrogates that randomize only the held-out
    halves leave the loadings as they are and lose that correlation, which made the
    test liberal: 6.8% of 2,400 uncoupled simulations at p <= 0.05, against 5.5% with
    re-pairing (nominal 4.9%).

    ``problem.parts`` holds the first direction's runs and then the second's;
    ``owns[d][r]`` is direction ``d``'s loadings with the half of run ``r`` they were
    fitted on, which is the half the other direction holds out, so the two share a
    frequency grid and a phase sequence. The data and every surrogate are refitted
    in full from the same starts.
    """
    rng = np.random.default_rng(random_state)
    starts = fractions[:: max(1, len(fractions) // 3)]
    problem = copy.copy(problem)
    problem.parts = [part.thinned(TEST_STRIDE) for part in problem.parts]
    observed = problem.solve(starts)
    result, notes = {}, []
    if observed.search["failed"]:
        notes.append(
            "all starts failed in the coupling search on the data, so p-values are undefined"
        )
    elif not observed.search["settled"]:
        notes.append(f"coupling search on the data did not converge ({observed.search['stop']})")
    for m in estimated:
        i = modalities.index(m)
        # Phases are drawn in order here, so the test does not depend on n_jobs.
        phases = [
            [[rng.random(len(own.omega)) for own in owns[d]] for d in (0, 1)]
            for _ in range(surrogates)
        ]
        tasks = [(problem, owns, i, drawn, starts) for drawn in phases]
        fits = ordered_tasks(_surrogate_objective, tasks, n_jobs)
        # Failed searches would otherwise count as evidence against the null.
        null = np.array([value for value, search in fits if not search["failed"]])
        omitted = len(fits) - len(null)
        if omitted:
            notes.append(f"{m} omitted {omitted} of {surrogates} non-finite surrogate fits")
        usable = not observed.search["failed"] and len(null) > 0
        spread = null.std() if usable else 0.0
        result[m] = dict(
            p_value=float((1 + (null <= observed.fun).sum()) / (len(null) + 1))
            if usable
            else np.nan,
            z=float((observed.fun - null.mean()) / spread) if spread > 0 else np.nan,
            surrogates=len(null),
            nonfinite=omitted,
            unsettled=sum(not search["settled"] for _, search in fits if not search["failed"]),
            search=observed.search,
        )
    return result, notes
