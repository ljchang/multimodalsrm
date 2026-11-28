"""Frequency-domain estimation of shared response kernels for R-MSRM.

A response delays and smooths the latent. In the frequency domain a delay is a
phase shift that grows with frequency and smoothing is an attenuation that
grows with frequency, so the response of one modality *relative to another* can
be read from how the two modalities' shared signals differ in phase and
amplitude across frequencies. Nothing about the latent prior enters:
the latent's power at every frequency is treated as unknown.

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


@dataclass(frozen=True)
class SpectralResponses:
    """Response kernels estimated in the frequency domain.

    ``kernels`` holds one kernel per modality; those that were not estimated
    are returned unchanged. They are relative to ``reference``, whose response
    was held fixed: with two Gaussian responses, for example, only the lag
    difference and the difference of squared widths are determined by the
    data, so the reported width of the estimated modality depends on the
    width assumed for the reference.

    ``coupling`` is present when surrogates were requested. For each estimated
    modality it gives ``p_value``, the share of phase-randomized surrogates
    that fit at least as well as the data, and ``z``, the data's objective in
    standard deviations of the surrogates' (negative is better than
    surrogates). A large ``p_value`` means no timing relation between that
    modality and the others was detected, and its kernel should not be
    interpreted.

    ``history`` lists the estimated parameters after each round, ``gains`` and
    ``noise`` are nuisance estimates (noise as log variance per frequency
    band), and ``notes`` lists parameters that ended at a bound and modalities
    that are not regularly sampled.
    """

    kernels: dict
    reference: str
    coupling: dict | None
    history: tuple
    gains: dict
    noise: dict
    objective: float
    notes: tuple = field(default_factory=tuple)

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

    def __init__(self, model, runs, run, modalities, bands, delays):
        # Participants are taken per modality: the latent is shared, so someone recorded in
        # one modality only still informs that modality's statistics.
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
        shape = tukey(len(shape_grid), TAPER)
        # Frequencies are spaced by the window every series shares, not by the longest series:
        # a finer grid would only add frequencies the window cannot tell apart.
        duration = stop - start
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
        in the data looks like a lag: uncoupled simulations reached p <= 0.05 in 9.5% of
        400 at every frequency and 16% with a full Hann window. At every second
        frequency the rate is 8.0% of 2,000 (nominal 4.9%); wider spacing does not lower
        it further (7.5% and 9.0% of 400 at every third and fourth), so the remainder has
        another cause that is not yet understood.
        """
        part = copy.copy(self)
        keep = slice(None, None, stride)
        part.omega = self.omega[keep]
        part.available = self.available[:, keep]
        part.weighted = self.weighted[:, keep].copy()
        part.power = self.power[:, keep]
        part.band = self.band[:, keep]
        return part

    def randomize(self, i, original, rng):
        """Set modality ``i`` to ``original`` with an independent random phase per frequency.

        That keeps the modality's spectrum and its agreement across participants and
        features, removes any phase relation to the other modalities, and introduces no
        discontinuity in time. (Randomizing phases of the unwindowed series instead adds
        the wrap-around jump to every surrogate: 182 of 400 uncoupled simulations then
        reached p <= 0.05.)
        """
        self.weighted[i] = original * np.exp(2j * np.pi * rng.random(len(self.omega)))[:, None]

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

    def objective(self, theta):
        try:
            parameters = self.parameters(theta)
            gains = np.zeros(len(self.modalities))
            gains[self.gain_index] = theta[self.n_kernel : self.n_kernel + self.n_gain]
            noise = theta[self.n_kernel + self.n_gain :].reshape(len(self.modalities), self.bands)
            total = 0.0
            for part in self.parts:
                directions = np.array(
                    [
                        np.exp(g) * _transfer(type(k), p, part.omega, k)
                        for g, k, p in zip(gains, self.kernels, parameters)
                    ]
                )
                total += part.objective(directions, noise)
        except ValueError:  # a parameter combination the family rejects
            return np.inf
        return total if np.isfinite(total) else np.inf

    def lag_coordinates(self):
        index, i = [], 0
        for free in self.free:
            for name in free:
                if name == "lag":
                    index.append(i)
                i += 1
        return index

    def solve(self, starts):
        """Best of several starts that differ in the free lags."""
        base, bounds = self.start(), self.all_bounds()
        lag_index, best = self.lag_coordinates(), None
        for fraction in starts if lag_index else (None,):
            x0 = base.copy()
            for i in lag_index:
                lo, hi = bounds[i]
                x0[i] = lo + fraction * (hi - lo)
            result = minimize(self.objective, x0, method="L-BFGS-B", bounds=bounds)
            if best is None or result.fun < best.fun:
                best = result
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
    surrogates=0,
    lag_starts=5,
    random_state=None,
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
    three is enough in simulations. ``noise_bands`` lets
    each modality's noise level differ across that many frequency bands, which
    matters when noise is autocorrelated. ``surrogates`` is the number of
    phase-randomized surrogates per estimated modality for the coupling test
    (0 skips it; 200 resolves ``p`` to 0.005). ``lag_starts`` is the number of
    starting lags tried across each lag's bounds.

    Returns a ``SpectralResponses``. To use the estimates, fit with
    ``MultimodalSRM(responses=result.fixed_responses(responses))``.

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
    data = normalize_data(data)
    notes = []
    present = {m for runs in data.values() for mods in runs.values() for m in mods}
    for m in responses:
        if m not in present:
            raise ValueError(f"no data for modality {m!r}")
    modalities = list(responses)
    halves = _halves(data)
    kernels = {m: r.initial_kernel() for m, r in responses.items()}
    fractions = np.linspace(0, 1, lag_starts + 2)[1:-1]
    history, problem, best, first = [], None, None, None
    for _ in range(rounds):
        fixed = {
            m: replace(r, kernel=kernels[m], estimate=False, fixed=None)
            for m, r in responses.items()
        }
        parts, delays = [], {m: _delay(kernels[m]) for m in modalities}
        for fitted_on, held_out in ((0, 1), (1, 0)):
            half = clone(model).set_params(responses=fixed, lag_init=None).fit(halves[fitted_on])
            for run in dict.fromkeys(r for runs in halves[held_out].values() for r in runs):
                parts.append(_Part(half, halves[held_out], run, modalities, noise_bands, delays))
        problem = _Problem(parts, modalities, responses, kernels, reference, noise_bands)
        first = first or problem
        best = problem.solve(fractions)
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
    for (lo, hi), value, name in zip(
        problem.bounds,
        best.x[: problem.n_kernel],
        [f"{m}.{p}" for m, free in zip(modalities, problem.free) for p in free],
    ):
        if min(value - lo, hi - value) <= 1e-6 * max(1.0, hi - lo):
            notes.append(f"{name} at a bound")
    for m in sorted({m for part in problem.parts for m in part.irregular}):
        notes.append(f"{m} is not regularly sampled: its usable frequencies are approximate")
    coupling = None
    if surrogates:
        # Tested on the first round, whose loadings were fitted under the starting responses.
        # Later rounds fit loadings under responses estimated from these same data, which
        # favours the data over surrogates.
        coupling = _coupling(first, modalities, estimated, fractions, surrogates, random_state)
    gains = np.zeros(len(modalities))
    gains[problem.gain_index] = best.x[problem.n_kernel : problem.n_kernel + problem.n_gain]
    noise = best.x[problem.n_kernel + problem.n_gain :].reshape(len(modalities), noise_bands)
    return SpectralResponses(
        kernels=kernels,
        reference=reference,
        coupling=coupling,
        history=tuple(history),
        gains={m: float(np.exp(g)) for m, g in zip(modalities, gains)},
        noise={m: tuple(float(v) for v in row) for m, row in zip(modalities, noise)},
        objective=float(best.fun),
        notes=tuple(notes),
    )


def _coupling(problem, modalities, estimated, fractions, surrogates, random_state):
    """Phase-randomization test of each estimated modality's timing relation to the rest.

    A surrogate multiplies one modality's projected transform by an independent
    random phase at every frequency. That keeps the modality's spectrum and its
    agreement across participants and factors, removes any phase relation to the
    other modalities, and introduces no discontinuity in time. The data and
    every surrogate are refitted in full from the same starts.
    """
    rng = np.random.default_rng(random_state)
    starts = fractions[:: max(1, len(fractions) // 3)]
    problem = copy.copy(problem)
    problem.parts = [part.thinned(TEST_STRIDE) for part in problem.parts]
    observed = problem.solve(starts).fun
    result = {}
    for m in estimated:
        i = modalities.index(m)
        originals = [part.weighted[i].copy() for part in problem.parts]
        null = []
        for _ in range(surrogates):
            for part, original in zip(problem.parts, originals):
                part.randomize(i, original, rng)
            null.append(problem.solve(starts).fun)
        for part, original in zip(problem.parts, originals):
            part.weighted[i] = original
        null = np.array(null)
        spread = null.std()
        result[m] = dict(
            p_value=float((1 + (null <= observed).sum()) / (surrogates + 1)),
            z=float((observed - null.mean()) / spread) if spread > 0 else float("nan"),
            surrogates=int(surrogates),
        )
    return result
