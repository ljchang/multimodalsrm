"""Fast frequency-domain estimation of shared response timing for the GP model.

``whittle_estimate`` takes what ``BayesianMultimodalSRM`` takes and maximises
the coherent debiased Whittle posterior density of
:mod:`multimodalsrm.bayesian.whittle_likelihood` instead of the exact one. The
cost grows linearly with the number of samples.

Procedure
    1. Every series is multiplied by a Tukey window that tapers 10% at each end.
       Without it, slowly varying private noise leaks across frequencies and
       biases the response width. On internally refined slow clocks, the
       taper is limited to about two GP length scales at each end.
    2. From the package's data-based start, each estimated response's timing
       parameter (its lag if free, otherwise its first free scale) is held at
       grid values across its bounds while everything else is fitted.
    3. Every parameter is released from the best grid fit. If the winning
       one-factor fit leaves the positive sign anchor near zero, restart
       with the other loadings reversed. Check each distinct reversal of one
       modality's shared loadings, releasing all parameters again.
    4. Standard errors come from the inverse Hessian, with the rotation of
       factors held fixed, and by the delta method for peak delays and widths.
       ``bootstrap`` adds parametric-bootstrap standard errors. Alternatively
       ``uncertainty="robust"`` gives participant-robust errors and t intervals.
    5. ``coupling="blocks"`` checks each estimated modality against the reference
       on the original observations. The legacy alternative, ``surrogates``, tests
       each estimated modality's coupling to the others:
       its Fourier coefficients, minus the fitted mean, get one random phase per
       frequency, steps 2 and 3 are repeated, and the p-value is the rank of the
       real objective. The test uses the untapered likelihood.

A shared latent identifies only relative timing: peak delays are reported
relative to a reference modality, and widths as the signed root of the
difference of squared widths.
"""

import hashlib
import secrets
import threading
import time
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from multiprocessing.connection import Client, Listener, wait

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg import norm as matrix_norm
from scipy.optimize import minimize
from scipy.stats import norm, t

from .._parallel import ordered_tasks, worker_count
from ..coupling import (
    CouplingResult,
    _block_results,
    _block_status,
    _block_summary,
    _check_coupling,
    _width_status,
)
from ..data import TimeSeries, normalize_data
from ..kernels import Gaussian, Identity
from ..lags import peak_delay
from ._backend import compiled, runtime, single_threaded
from ._curvature import Curvature, equilibrated
from .gp_hyperparameters import LENGTH_SCALE
from .whittle_likelihood import NOISE, CoherentWhittle

TAPER = 0.2
SCALE_LIKE = ("scale", "peak_scale", "decay", "width")
# Iteration budget of each pinned scan fit. None uses the optimizer's own.
SCAN_MAXITER = None
# From this many parameters, the pinned scan fits run their optimizers in
# separate processes. In threads of one process the optimizers wait on the
# interpreter lock. A smaller fit does not repay starting workers. On the CPU
# each worker evaluates its own copy of a plain likelihood. On an accelerator
# the parent evaluates every scan point in one batched call, which costs about
# as much there as one point, and the workers only run the optimizers.
SCAN_PROCESSES = 10_000
# Parameters above which the covariance is solved from Hessian-vector products.
DENSE_HESSIAN = 5_000
OPTIMIZER = dict(maxiter=3000, ftol=1e-12, gtol=1e-6, maxcor=50, maxls=40)
BOUND_TOLERANCE = 1e-3
ANCHOR_TOLERANCE = 1e-4  # fraction of the anchor's starting magnitude
LOG_TINY = np.log(np.finfo(float).tiny)
SIGN_TOLERANCE = np.sqrt(np.finfo(float).eps)  # relative tie between independent releases
# Apply the MAP fitter's gradient threshold even after a small objective decrease.
STATIONARY = dict(absolute=1e-3, relative=1e-6)
MISSING_NOTE = (
    "samples are missing: the inverse-Hessian standard errors are too small and a missing "
    "block biases response widths upward; use bootstrap standard errors and treat widths "
    "with caution"
)


def _spread(kernel):
    """Temporal spread of a response: standard deviation of its absolute value as a density."""
    if isinstance(kernel, Identity):
        return 0.0
    t = np.linspace(*kernel.support, 8193)
    h = np.abs(kernel.evaluate(t))
    mean = np.sum(t * h) / np.sum(h)
    return float(np.sqrt(np.sum((t - mean) ** 2 * h) / np.sum(h)))


def _matern32(rng, t, length_scale, count):
    """Unit-variance Matern-3/2 paths on a regular grid through their two-state Markov form."""
    rate = np.sqrt(3.0) / length_scale
    dt = t[1] - t[0]
    A = np.exp(-rate * dt) * np.array([[1 + rate * dt, dt], [-(rate**2) * dt, 1 - rate * dt]])
    P = np.diag([1.0, rate**2])
    L = np.linalg.cholesky(P - A @ P @ A.T + 1e-14 * np.eye(2))
    state = rng.normal(size=(count, 2)) * np.sqrt(np.diag(P))
    out = np.empty((len(t), count))
    innovations = rng.normal(size=(len(t), count, 2))
    for i in range(len(t)):
        out[i] = state[:, 0]
        state = state @ A.T + innovations[i] @ L.T
    return out


def _respond(kernel, latent, grid, times):
    """The latent passed through a response and read at ``times``, by quadrature on ``grid``."""
    columns = range(latent.shape[1])
    if isinstance(kernel, Identity):
        return np.stack([np.interp(times, grid, latent[:, j]) for j in columns], 1)
    dt = grid[1] - grid[0]
    lo, hi = kernel.support
    delays = np.arange(lo, hi + dt, dt)
    weights = kernel.evaluate(delays) * dt
    source = times[:, None] - delays[None, :]
    return np.stack([np.interp(source, grid, latent[:, j]) @ weights for j in columns], 1)


def _interior(problem, x):
    """Move parameters resting on a bound slightly inside it."""
    x = np.array(x, float)
    for j, (lo, hi) in enumerate(problem.bounds):
        if np.isfinite(lo) and np.isfinite(hi):
            x[j] = np.clip(x[j], lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
        elif np.isfinite(lo):
            x[j] = max(x[j], lo + 1e-10)
        elif np.isfinite(hi):
            x[j] = min(x[j], hi - 1e-10)
    return x


REJECTED = 1e300
# One estimator per worker process, rebuilt when a different one is asked for.
_WORKER = {}


def _worker_estimator(token, spec, kind=None):
    import jax

    jax.config.update("jax_enable_x64", True)
    if token not in _WORKER:
        _WORKER.clear()
        spec = dict(spec)
        data = spec.pop("data")
        _WORKER[token] = (kind or WhittleEstimator)(**spec)._compile(data)
    return _WORKER[token]


def _scan_task(token, spec, kind, which, d, start, index, value, maxiter):
    """One pinned scan fit, in a worker process."""
    estimator = _worker_estimator(token, spec, kind)
    lik = estimator._scan_likelihoods()[which]()
    pin = ([index], [value])
    return _plain(estimator._solve(lik, _device(d), np.asarray(start), pin=pin, maxiter=maxiter))


def _remote_scan_task(address, authkey, slot, start, anchor, maxiter):
    """One pinned scan fit in a worker process. The parent evaluates the objective."""
    with Client(address, authkey=authkey) as link:
        link.send(slot)
        if link.recv() != "go":
            raise RuntimeError("the batched scan was abandoned")

        def value_gradient(u):
            link.send(np.asarray(u, float))
            return link.recv()

        return _plain(_minimize(value_gradient, np.asarray(start), anchor, maxiter))


def _accelerated():
    """Whether JAX evaluates on an accelerator."""
    jax, _, _, _ = runtime()
    return jax.default_backend() != "cpu"


def _host(tree):
    """Copy the arrays of nested dicts, lists and tuples to NumPy, for another process."""
    if isinstance(tree, dict):
        return {key: _host(value) for key, value in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_host(value) for value in tree)
    return np.asarray(tree) if hasattr(tree, "__jax_array__") or hasattr(tree, "dtype") else tree


def _device(tree):
    """The inverse of _host inside the worker."""
    _, jnp, _, _ = runtime()
    if isinstance(tree, dict):
        return {key: _device(value) for key, value in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_device(value) for value in tree)
    return jnp.asarray(tree) if isinstance(tree, np.ndarray) else tree


def _surrogate_task(token, spec, coefficients, x0):
    """One surrogate's full search, in a worker process."""
    estimator = _worker_estimator(token, spec)
    _, jnp, _, _ = runtime()
    test = estimator._untapered()
    base = test.data_for(estimator.problem)
    d = {run: dict(base[run], J=jnp.asarray(J)) for run, J in coefficients.items()}
    best, _, runs = estimator._search(test, d, np.asarray(x0))
    return _plain(best), None, [_plain(r) for r in runs]


def _bootstrap_task(token, spec, simulated, u):
    """One bootstrap replicate's refit, in a worker process."""
    estimator = _worker_estimator(token, spec)
    return _plain(estimator._refit(simulated, np.asarray(u)))


def _plain(fit):
    return {k: np.asarray(v) if k == "u" else v for k, v in fit.items()}


def _uncertainty(choice, choices=("hessian", "robust", "none")):
    """Whether to compute the Hessian and whether to use participant-robust errors."""
    if choice not in choices:
        raise ValueError("uncertainty must be " + " or ".join(f'"{c}"' for c in choices))
    return choice != "none", choice == "robust"


def _minimize(value_gradient, u0, anchor=None, maxiter=None):
    """One L-BFGS-B run. Reject non-finite evaluations and sign-anchor underflow."""
    count, bad = [0], [0]

    def evaluate(u):
        count[0] += 1
        # JAX flushes subnormals to zero. Such a step leaves the positive
        # anchor's support and can still return a spuriously low finite loss.
        if anchor is not None and u[anchor] < LOG_TINY:
            bad[0] += 1
            return REJECTED, np.zeros(len(u))
        value, gradient = value_gradient(u)
        value, gradient = float(value), np.asarray(gradient, float)
        if not (np.isfinite(value) and np.isfinite(gradient).all()):
            bad[0] += 1
            return REJECTED, np.zeros(len(u))
        return value, gradient

    result = minimize(
        evaluate,
        u0,
        jac=True,
        method="L-BFGS-B",
        options=dict(OPTIMIZER, maxiter=maxiter or OPTIMIZER["maxiter"]),
    )
    stop = {0: "converged", 1: "budget"}.get(int(result.status), "line search")
    gradient = float(np.max(np.abs(result.jac)))
    return _ended(result.x, float(result.fun), gradient, stop, count[0], bad[0])


def _ended(u, objective, gradient, stop, evaluations, nonfinite):
    """One search's endpoint and how far it can be used.

    ``stop`` is why the optimizer ended: ``"converged"`` (its gradient or decrease
    tolerance), ``"budget"`` (iterations ran out), ``"line search"`` (no acceptable
    step) or ``"non-finite"``. ``failed`` marks an endpoint with no usable objective.
    ``settled`` requires a usable endpoint whose largest absolute gradient entry
    in the search coordinates passes ``STATIONARY``. A concentrated prior can
    make the objective decrease tiny while other coordinates are still steep.
    """
    # A rejected evaluation has a zero gradient, so a search can stop on one.
    failed = not (np.isfinite(objective) and np.isfinite(gradient)) or objective >= REJECTED
    small = gradient <= max(STATIONARY["absolute"], STATIONARY["relative"] * abs(objective))
    return dict(
        u=u,
        objective=objective,
        gradient=gradient,
        stop="non-finite" if failed else stop,
        evaluations=evaluations,
        nonfinite=nonfinite,
        failed=failed,
        settled=not failed and small,
    )


def _better(run, other):
    """Whether ``run`` is the better endpoint: a usable one beats a failed one."""
    if run["failed"] != other["failed"]:
        return other["failed"]
    return run["objective"] < other["objective"]


def _cholesky_covariance(H, indices, rtol):
    """Selected inverse columns, or None if an eigenvalue might need truncating."""
    n = len(H)
    # If H - shift*I is positive definite, lambda_min(H) > shift and
    # lambda_max(H) <= ||H||_1. Double the larger of the cutoff and the
    # Cholesky roundoff scale n*eps*trace(H), using trace(H) <= n*||H||_1.
    margin = max(rtol, n**2 * np.finfo(H.dtype).eps)
    shift = 2 * margin * matrix_norm(H, 1, check_finite=False)
    if not np.isfinite(shift):
        return None
    work = H.copy(order="F")
    work[np.diag_indices(n)] -= shift
    try:
        cho_factor(work, lower=True, overwrite_a=True, check_finite=False)
        # The shift only tests the spectrum. Solve with the original Hessian.
        work[:] = H
        factor = cho_factor(work, lower=True, overwrite_a=True, check_finite=False)
    except np.linalg.LinAlgError:
        return None
    rhs = np.zeros((n, len(indices)), order="F")
    rhs[indices, np.arange(len(indices))] = 1
    return cho_solve(factor, rhs, check_finite=False)


def _count(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def _replicates(value, name):
    if _count(value, name) == 1:
        raise ValueError(f"{name} must be 0 or at least 2")
    return int(value)


@dataclass
class Timing:
    """One relative timing quantity with its standard error and status.

    ``status`` reports convergence, bounds and evidence for the estimate.
    With ``coupling="blocks"``, only a peak delay can be established. The
    standard error describes the fitted model conditional on coupling.
    ``df`` gives the degrees of freedom for a participant-robust t interval.
    It is None for normal intervals.
    """

    value: float
    se: float
    status: str = "untested"
    se_bootstrap: float | None = None
    df: int | None = None

    @property
    def established(self):
        return self.status == "established"

    def interval(self, level=0.90):
        """Two-sided interval, using Student t for participant-robust errors and normal otherwise."""
        se = self.se if self.se_bootstrap is None else self.se_bootstrap
        distribution = norm if self.df is None else t(self.df)
        half = distribution.ppf(0.5 + level / 2) * se
        return self.value - half, self.value + half

    def __str__(self):
        se = self.se if self.se_bootstrap is None else self.se_bootstrap
        if self.established:
            return f"{self.value:.3f} (SE {se:.3f})"
        if self.status == "conditional on coupling":
            return f"[{self.value:.3f}] {self.status} (SE {se:.3f})"
        return f"[{self.value:.3f}] {self.status}; SE {se:.3f} is conditional on coupling"


@dataclass
class WhittleResult:
    """Estimate returned by ``whittle_estimate``.

    Attributes
    ----------
    kernels : dict
        Modality to fitted response kernel.
    parameters : dict
        ``(modality, parameter)`` to ``(value, standard error)`` for free response
        parameters. ``covariance`` holds their joint covariance in the same order.
    participant_df : int or None
        Degrees of freedom for participant-robust intervals. When set,
        ``covariance`` and all response standard errors use participant influence.
    peak_delay, relative_width : dict
        Estimated modality to ``Timing``, relative to ``reference``. The relative
        width is the signed root of the difference of squared widths.
    coupling_results : dict
        Each estimated modality other than the reference to its ``CouplingResult``
        when the block diagnostic was requested.
    coupling : dict
        Estimated modality to the legacy surrogate test: ``p``, ``z``, the surrogates'
        objectives and lags.
    at_bounds : list of str
        Response and noise parameters resting on a bound, and a one-factor
        sign anchor that remained near zero after restarting.
    noise : dict
        Modality to fitted noise components, medians over participants.
        For ``"lowrank_ou"``, ``private_variance`` sums the private latent's
        variance over features before taking the median.
    loadings : ndarray
        One row per entry of ``keys`` (participant, modality, feature).
    nonfinite : int
        Evaluations rejected for non-finite values or sign-anchor underflow.
    search : dict
        How the search ended: ``stop`` (``"converged"``, ``"budget"``, ``"line search"``
        or ``"non-finite"``), the largest ``gradient`` entry in the search coordinates,
        whether the estimate is ``settled`` (usable with a largest absolute gradient
        entry at most ``max(0.001, 1e-6 * abs(objective))``), and the number of
        ``unsettled`` runs among the scans and releases. A small objective decrease
        can give ``stop="converged"`` even when the gradient is still large.
        For one factor, ``anchor_restarts`` and ``relative_restarts`` count
        extra releases for the positive anchor and relative signs in the main
        search. ``relative_updates`` lists the modalities whose reversal starts
        improved the fit, in order. An anchor at or below 0.01% of its starting
        magnitude after the retries or a failed final sign check also gives
        ``settled=False``.
    notes : list of str
        Conditions that limit how far the estimate can be trusted.
    """

    kernels: dict
    parameters: dict
    covariance: np.ndarray
    peak_delay: dict
    relative_width: dict
    reference: str
    scan: dict
    at_bounds: list
    noise: dict
    loadings: np.ndarray
    keys: list
    objective: float
    evaluations: int
    nonfinite: int
    hessian: dict
    x: np.ndarray
    search: dict = field(default_factory=dict)
    seconds: dict = field(default_factory=dict)
    coupling: dict = field(default_factory=dict)
    bootstrap: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    coupling_results: dict[str, CouplingResult] = field(default_factory=dict, repr=False)
    participant_df: int | None = None

    def summary(self):
        lines = [
            f"objective {self.objective:.2f}; reference modality {self.reference}; "
            f"{self.seconds['total']:.1f} s"
        ]
        if self.participant_df is not None:
            lines.append(
                f"Participant-robust errors, t({self.participant_df}), conditional on this recording."
            )
        for m in self.peak_delay:
            test = self.coupling.get(m)
            tested = f"p = {test['p']:.3f} ({test['surrogates']} surrogates)" if test else "not run"
            if self.coupling_results:
                tested = _block_summary(self.coupling_results.get(m))
            lines.append(f"{m}: coupling test {tested}")
            delay = self.peak_delay[m]
            label = " established" if self.coupling_results and delay.established else ""
            lines.append(f"  peak delay     {delay}{label}")
            lines.append(f"  relative width {self.relative_width[m]}")
        if self.coupling_results:
            lines.append("The block test does not establish widths.")
        if self.at_bounds:
            lines.append("at bounds: " + ", ".join(self.at_bounds))
        lines += [f"note: {note}" for note in self.notes]
        return "\n".join(lines)


def _signature(data):
    """What a compiled model is tied to, and a digest of the observations.

    The layout lists participants, runs, modalities, feature counts, sample
    times and any missing samples. The digest changes when any value or mask
    does, including data edited in place.
    """
    layout, content = [], hashlib.blake2b(digest_size=16)
    for s, runs in normalize_data(data).items():
        for run, views in runs.items():
            for m, y in views.items():
                mask = np.ascontiguousarray(y.mask).tobytes()
                gaps = None if np.all(y.mask) else hashlib.blake2b(mask, digest_size=16).digest()
                layout.append((s, run, m, y.values.shape[1], y.times.tobytes(), gaps))
                content.update(np.ascontiguousarray(y.values).tobytes())
                content.update(mask)
    return layout, content.digest()


class _WhittleFit:
    """Problem, likelihood, optimization and response uncertainty common to both estimators."""

    _signed = None  # layout and digest of the data the model was compiled with
    _same = False  # whether the latest data are those observations
    problem = None
    likelihood = None

    def _ready(self, data):
        """Compile for ``data``, or reuse the compiled model when its layout is the same.

        Returns the problem and the likelihood data for ``data``.
        """
        if data is None:
            raise ValueError("data is required")
        layout, content = _signature(data)
        if self._signed is None or layout != self._signed[0]:
            self._compile(data)
        self._same = content == self._signed[1]
        if self._same:
            return self.problem, self.likelihood.data
        problem = self._problem(data)
        return problem, self.likelihood.data_for(problem)

    def _setup(
        self,
        data,
        n_factors,
        responses,
        priors,
        noise,
        length_scale,
        reference,
        response_quadrature_order,
        latent,
        spectrum="single",
        ranges=None,
    ):
        self._spec = dict(
            n_factors=n_factors,
            responses=responses,
            priors=priors,
            length_scale=length_scale,
            response_quadrature_order=response_quadrature_order,
        )
        self.problem = p = self._problem(data)
        self.noise = noise
        self.likelihood = CoherentWhittle(
            p,
            noise,
            taper=TAPER,
            latent=latent,
            spectrum=spectrum,
            ranges=ranges,
        )
        self.free = {
            (m, q): p.indices["filter", m, q]
            for m, r in p.responses.items()
            for q in r.free_parameters
        }
        self.estimated = [m for m, r in p.responses.items() if r.free_parameters]
        if not self.estimated and len(p.modalities) > 1:
            raise ValueError("no response has free parameters to estimate")
        fixed = [m for m in p.modalities if m not in self.estimated]
        if reference is not None and reference not in p.modalities:
            raise ValueError("reference must name a modality")
        self.reference = reference or (fixed[0] if fixed else p.modalities[0])

    def _problem(self, data):
        """The package's own problem (parameter vector, priors, transforms) for ``data``."""
        from .model import BayesianMultimodalSRM
        from .persistence import _prepare

        spec = self._spec
        closed_form = all(
            type(r.initial_kernel()) in (Identity, Gaussian) for r in spec["responses"].values()
        )
        model = BayesianMultimodalSRM(
            n_factors=spec["n_factors"],
            anchor=None,
            factor_anchors=None,
            responses=spec["responses"],
            priors=spec["priors"],
            length_scale=spec["length_scale"],
            inference="map",
            linear_algebra="grouped",
            response_quadrature_order=None if closed_form else spec["response_quadrature_order"],
            max_observations=np.iinfo(np.int64).max,
            random_state=0,
        )
        model._config()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _prepare(model, data)[1]

    def _scan_grid(self, scan_step, scan_points):
        scans = {}
        p = self.problem
        for m in self.estimated:
            names = p.responses[m].free_parameters
            q = "lag" if "lag" in names else next((s for s in SCALE_LIKE if s in names), None)
            if q is None:
                continue
            lo, hi = p.bounds[self.free[m, q]]
            if q == "lag":
                count = max(3, int(np.ceil((hi - lo) / scan_step)))
                grid = lo + (np.arange(count) + 0.5) * (hi - lo) / count
            else:
                steps = (np.arange(scan_points) + 0.5) / scan_points
                grid = np.exp(np.log(lo) + steps * np.log(hi / lo))
            scans[m, q] = grid
        return scans

    def _search(self, lik, d, x0):
        """Pinned scans and releases. Returns the best released run, the scans and all runs."""
        p = self.problem
        runs, profiles, best = [], {}, None
        start = np.concatenate([p.to_unconstrained(_interior(p, x0)), lik.start_extras()])
        _, jnp, _, _ = runtime()
        if not self.scans:
            best = self._solve(lik, d, start)
            runs.append(best)
        for (m, q), grid in self.scans.items():
            index = self.free[m, q]

            # The scan points are independent fits of one compiled function.
            # Small fits compile it once and run in threads that share it:
            # the compiled evaluations release the interpreter lock. Inside a
            # worker process the scan stays serial, like any nested request.
            def pin(value, index=index):
                return self._solve(lik, d, start, pin=([index], [value]))

            workers = worker_count(-1, len(grid))
            if workers > 1 and len(start) >= SCAN_PROCESSES and _accelerated():
                # One optimizer per scan point, also on a host with fewer
                # cores: they must all be waiting for the same batch.
                pinned = self._scan_batched(lik, d, start, index, grid)
            elif workers > 1 and self._scan_in_processes(lik, start):
                # Large fits: each optimizer in its own process, so that they
                # do not take turns on the interpreter lock.
                shared = (self._token, self._init, type(self), self._scanned(lik), _host(d))
                tasks = [
                    (*shared, np.asarray(start), int(index), float(value), SCAN_MAXITER)
                    for value in grid
                ]
                pinned = ordered_tasks(_scan_task, tasks, workers)
            elif workers > 1:
                first = jnp.asarray(np.asarray([grid[0]], float))
                lik.pinned_value_gradient([index])(jnp.asarray(start), first, d)
                with ThreadPoolExecutor(workers) as pool:
                    pinned = list(pool.map(pin, grid))
            else:
                pinned = [pin(value) for value in grid]
            # A failed scan point has no objective to compare.
            k = int(np.argmin([np.inf if r["failed"] else r["objective"] for r in pinned]))
            u = np.array(pinned[k]["u"])
            v = lik.physical(u)
            v[index] = grid[k]
            u[: lik.n] = p.to_unconstrained(_interior(p, v[: lik.n]))
            released = self._solve(lik, d, u)
            runs += pinned + [released]
            profiles[m, q] = dict(grid=grid.tolist(), objective=[r["objective"] for r in pinned])
            if best is None or _better(released, best):
                best = released
            start = best["u"]
        best = self._orient(lik, d, x0, best, runs)
        return best, profiles, runs

    def _scan_likelihoods(self):
        """How a worker process finds each likelihood that a scan can use."""
        return dict(fit=lambda: self.likelihood, test=lambda: self._untapered())

    def _scanned(self, lik):
        """The name of a likelihood in _scan_likelihoods, or None."""
        if lik is self.likelihood:
            return "fit"
        return "test" if lik is getattr(self, "_test_likelihood", None) else None

    def _scan_in_processes(self, lik, start):
        """Whether the pinned scan fits are large and plain enough for worker processes."""
        return (
            len(start) >= SCAN_PROCESSES
            and type(lik) is CoherentWhittle
            and self._scanned(lik) is not None
            and not _accelerated()
        )

    def _scan_batched(self, lik, d, start, index, grid):
        """The pinned scan fits with one batched evaluation per step.

        Each fit's optimizer runs in a worker process and asks this process
        for values and gradients. This process waits until every unfinished
        fit has asked, then evaluates all of them in one call. A finished
        fit's row is evaluated again at its last point, so that the batch
        keeps one shape.
        """
        jax, jnp, _, _ = runtime()
        p = self.problem
        function = lik.pinned_batch_value_gradient([index])
        values = jnp.asarray(np.asarray(grid, float)[:, None])
        points = np.tile(np.asarray(start, float), (len(grid), 1))
        jax.block_until_ready(function(jnp.asarray(points), values, d))
        anchor = p.indices["loading", *p.anchor] if lik.K == 1 else None
        authkey = secrets.token_bytes(32)
        state = dict(stop=False, error=None)

        def serve(listener):
            links = {}
            try:
                while len(links) < len(grid):
                    link = listener.accept()
                    if state["stop"]:
                        link.close()
                        return
                    links[link.recv()] = link
                for link in links.values():
                    link.send("go")
                active, asked = set(links), set()
                while active and not state["stop"]:
                    for link in wait([links[i] for i in active - asked], timeout=1.0):
                        i = next(k for k in active if links[k] is link)
                        try:
                            points[i] = link.recv()
                            asked.add(i)
                        except (EOFError, OSError):  # the fit ended and its worker hung up
                            active.discard(i)
                    if active and asked == active:
                        value, gradient = function(jnp.asarray(points), values, d)
                        value, gradient = np.asarray(value), np.asarray(gradient)
                        for i in asked:
                            links[i].send((value[i], gradient[i]))
                        asked = set()
            except Exception as error:  # reported by the caller, after the workers
                state["error"] = error
            finally:
                # A worker still waiting for an answer fails on the closed link.
                for link in links.values():
                    link.close()

        # Every worker can connect at the same moment, and a connection beyond
        # the backlog (one by default) can be refused. One more wakes the server.
        with Listener(authkey=authkey, backlog=len(grid) + 1) as listener:
            server = threading.Thread(target=serve, args=(listener,), daemon=True)
            server.start()
            tasks = [
                (listener.address, authkey, slot, np.asarray(start), anchor, SCAN_MAXITER)
                for slot in range(len(grid))
            ]
            try:
                pinned = ordered_tasks(_remote_scan_task, tasks, len(grid))
            except Exception:
                if state["error"] is not None:
                    raise state["error"] from None
                raise
            finally:
                state["stop"] = True
                if server.is_alive():
                    # A server still waiting for a worker to connect wakes on
                    # this connection. One past that point never accepts it,
                    # and the attempt ends when the listener closes.
                    def wake():
                        try:
                            Client(listener.address, authkey=authkey).close()
                        except Exception:
                            pass

                    threading.Thread(target=wake, daemon=True).start()
                    server.join()
        if state["error"] is not None:
            raise state["error"]
        return pinned

    def _solve(self, lik, d, u0, pin=None, maxiter=None):
        _, jnp, _, _ = runtime()
        p = self.problem
        anchor = p.indices["loading", *p.anchor] if lik.K == 1 else None
        if pin is None:
            return _minimize(lambda u: lik.value_gradient(jnp.asarray(u), d), u0, anchor)
        function = lik.pinned_value_gradient(pin[0])
        values = jnp.asarray(np.asarray(pin[1], float))
        budget = maxiter or SCAN_MAXITER
        return _minimize(lambda u: function(jnp.asarray(u), values, d), u0, anchor, budget)

    def _orient_anchor(self, lik, d, x0, best, runs):
        """Retry a one-factor fit whose positive sign anchor collapsed."""
        p = self.problem
        anchor = p.indices["loading", *p.anchor]
        limit = ANCHOR_TOLERANCE * x0[anchor]
        x = lik.physical(best["u"])
        # Near zero the anchor's exponential transform hides its physical
        # gradient. Reset it and reverse the other loadings together.
        sign, restarts = -1, 0
        while x[anchor] <= limit:
            best["settled"] = False
            best["anchor_at_bound"] = True
            if restarts == 2:
                break
            start = x[: lik.n].copy()
            start[: lik.nk] *= sign
            start[anchor] = x0[anchor]
            start = p.to_unconstrained(_interior(p, start))
            trial = self._solve(lik, d, np.concatenate([start, x[lik.n :]]))
            runs.append(trial)
            restarts += 1
            # A better fit can still sacrifice the anchor. Retry from that
            # fit, or try the original signs if the first restart lost.
            if _better(trial, best):
                best = trial
                x = lik.physical(best["u"])
            else:
                sign = 1
        best["anchor_restarts"] = restarts
        return best

    def _orient(self, lik, d, x0, best, runs, *, screen=False):
        """Check the global sign anchor and each distinct single-modality reversal."""
        if lik.K != 1 or best["failed"]:
            return best
        p = self.problem
        best = self._orient_anchor(lik, d, x0, best, runs)
        anchors = best["anchor_restarts"]
        # With two modalities the two reversals differ only by a global sign.
        # Reverse the complement when necessary to keep the anchor positive.
        flips = {}
        for m in p.modalities:
            if lik.M == 1 or (lik.M == 2 and m == self.reference):
                continue
            flips[m] = [i for i, key in enumerate(p.keys) if (key[1] == m) != (p.anchor[1] == m)]
        filters = list(self.free.values())
        restarts, checks, updates = 0, 0, []
        while flips:
            incumbent = best
            x = lik.physical(incumbent["u"])
            failed = False
            for m, rows in flips.items():
                start = x[: lik.n].copy()
                start[rows] *= -1
                # A shifted response can compensate for the wrong sign. Check
                # both the fitted filters and the original prior medians.
                for reset in (False, True):
                    if reset:
                        start[filters] = p.initial[filters]
                    u = p.to_unconstrained(_interior(p, start))
                    u = np.concatenate([u, x[lik.n :]])
                    if screen:
                        # GPAlign releases only flips already better before optimization.
                        checks += 1
                        if not float(lik.value_gradient(u, d)[0]) < incumbent["objective"]:
                            continue
                    trial = self._solve(lik, d, u)
                    runs.append(trial)
                    restarts += 1
                    failed |= trial["failed"]
                    if _better(trial, best):
                        best, winner = trial, m
            # Keep the original Hessian evaluation point on numerical ties,
            # unless the lower endpoint also resolves a convergence failure.
            tolerance = SIGN_TOLERANCE * max(1.0, abs(incumbent["objective"]))
            settles = best["settled"] and not incumbent["settled"]
            if incumbent["objective"] - best["objective"] <= tolerance and not settles:
                best = incumbent
                if failed:
                    best["settled"] = False
                    best["relative_failed"] = True
                break
            updates.append(winner)
            # A new optimum changes the sign comparisons, including for other modalities.
            best = self._orient_anchor(lik, d, x0, best, runs)
            anchors += best["anchor_restarts"]
        if screen:
            best["relative_checks"] = checks
        best.update(anchor_restarts=anchors, relative_restarts=restarts, relative_updates=updates)
        return best

    def _hessian(self, v, d):
        lik = self.likelihood
        return lik.hessian(v, d), "autodiff"

    def _loading_groups(self):
        return [slice(None)]

    def _rotations(self, v):
        """Orthonormal basis of the factor rotations, which leave the objective unchanged."""
        lik = self.likelihood
        K, nk, vectors = lik.K, lik.nk, []
        W = v[: nk * K].reshape(nk, K)
        for rows in self._loading_groups():
            for a in range(K):
                for b in range(a + 1, K):
                    direction = np.zeros(len(v))
                    block = direction[: nk * K].reshape(nk, K)
                    block[rows, a], block[rows, b] = W[rows, b], -W[rows, a]
                    vectors.append(direction)
        if not vectors:
            return None
        # Only the directions the loadings actually span: a factor with no loadings has none.
        basis, size, _ = np.linalg.svd(np.array(vectors).T, full_matrices=False)
        basis = basis[:, size > 1e-10 * max(size.max(), 1e-300)]
        return basis if basis.shape[1] else None

    def _curvature(self, v, d, fixed=()):
        held = [*self._held(v), *fixed]
        return Curvature(self.likelihood, v, d, held=held, rotations=self._rotations(v))

    def _covariance(self, v, d, rtol=1e-9, *, robust=False, fixed=()):
        """Inverse-Hessian or participant covariance of the free response parameters.

        ``fixed`` has the positions of parameters to hold at their values.
        """
        indices = np.array(list(self.free.values()))
        held = [*self._held(v), *fixed]
        if len(v) > DENSE_HESSIAN:
            curvature = self._curvature(v, d, fixed)
            lowest = curvature.lowest()[0]
            info = dict(method="conjugate gradients", dropped=0, negative=int(lowest < 0))
            columns = None if info["negative"] else curvature.solve(indices)
            if columns is None:
                return np.full((len(indices), len(indices)), np.nan), info
        else:
            H, method = self._hessian(v, d)
            H = (H + H.T) / 2
            if len(held):
                scale = np.trace(H) / len(H)
                H[held], H[:, held] = 0.0, 0.0
                H[held, held] = scale
            # Parameters differ in scale by up to 1e10 (a nearly noiseless recording),
            # so eigenvalues are only comparable after scaling to a unit diagonal.
            H, size = equilibrated(H)
            Q = self._rotations(v)
            if Q is not None:
                Q = np.linalg.qr(Q * size[:, None])[0]
                H = H + Q @ Q.T
            columns = _cholesky_covariance(H, indices, rtol)
            info = dict(method=method, dropped=0, negative=0)
            if columns is None:
                values, vectors = np.linalg.eigh(H)
                keep = values > rtol * values[-1]
                info.update(dropped=int((~keep).sum()), negative=int((values < 0).sum()))
                rows = vectors[indices][:, keep]
                if robust and info["dropped"]:
                    return np.full((len(indices), len(indices)), np.nan), info
                columns = (vectors[:, keep] / values[keep]) @ rows.T
            columns = columns / size[:, None] / size[indices]
        if not robust:
            return columns[indices], info
        influence = self.likelihood.participant_influence(v, d, columns)
        centered = influence - influence.mean(axis=0)
        n = len(centered)
        return n / (n - 1) * (centered.T @ centered), info

    def _held(self, v):
        """Position of a learned length that ended at its range's edge.

        The objective still falls towards the edge there, so its curvature
        says nothing about the length. The other intervals hold it fixed.
        """
        names = self.problem.names
        if LENGTH_SCALE not in names:
            return []
        i = names.index(LENGTH_SCALE)
        lo, hi = self.problem.bounds[i]
        return [i] if min(v[i] - lo, hi - v[i]) < BOUND_TOLERANCE * (hi - lo) else []

    def _kernel(self, m, x):
        r = self.problem.responses[m]
        return r.initial_kernel().with_parameters(
            **{q: float(x[self.free[m, q]]) for q in r.free_parameters}
        )

    def _derived(self, x, cov):
        """Peak delay and relative width of each estimated modality, delta-method errors."""
        names = list(self.free)

        def quantities(xx):
            kernels = {m: self._kernel(m, xx) for m in self.problem.modalities}
            reference = kernels[self.reference]
            out = []
            for m in self.estimated:
                d2 = _spread(kernels[m]) ** 2 - _spread(reference) ** 2
                out += [peak_delay(kernels[m]) - peak_delay(reference), d2]
            return np.array(out)

        base = quantities(x)
        G = np.zeros((len(base), len(names)))
        for j, key in enumerate(names):
            i = self.free[key]
            lo, hi = self.problem.bounds[i]
            h = min(1e-4 * max(1.0, abs(x[i])), 0.49 * (hi - lo))
            a, b = min(x[i] + h, hi), max(x[i] - h, lo)
            xa, xb = np.array(x), np.array(x)
            xa[i], xb[i] = a, b
            G[:, j] = (quantities(xa) - quantities(xb)) / (a - b)
        se = np.sqrt(np.clip(np.einsum("qi,ij,qj->q", G, cov, G), 0, None))
        # The relative width is the signed root of the difference of squared spreads. Its
        # slope is unbounded where the spreads are equal, so its error comes from the
        # difference's own error, and is not defined at zero.
        indistinct = []
        for j, m in enumerate(self.estimated):
            d2, d2_se = base[2 * j + 1], se[2 * j + 1]
            base[2 * j + 1] = np.sign(d2) * np.sqrt(abs(d2))
            defined = abs(d2) > 1e-6 * d2_se
            se[2 * j + 1] = d2_se / (2 * np.sqrt(abs(d2))) if defined else np.nan
            if abs(d2) <= 1.96 * d2_se:
                indistinct.append(m)
        return base, se, indistinct

    def _bounds(self, x, extras):
        """Parameters resting on a bound, and the estimated modalities whose responses do."""
        hits, modalities = [], set()
        response = {i: key for key, i in self.free.items()}
        for i, (lo, hi) in enumerate(self.problem.bounds):
            if not (np.isfinite(lo) and np.isfinite(hi)):
                continue
            if min(x[i] - lo, hi - x[i]) < BOUND_TOLERANCE * (hi - lo):
                if i in response:
                    modalities.add(response[i][0])
                    hits.append(f"{response[i][0]}.{response[i][1]}={x[i]:.4g}")
                elif self.problem.names[i] == LENGTH_SCALE:
                    hits.append(f"spectrum length[latent]={x[i]:.3g}")
                else:
                    hits.append(f"{self.problem.names[i]}={x[i]:.4g}")
        ranges = self.likelihood.length_ranges()
        if ranges is not None:
            labels = self.likelihood.spectrum_parts
            for label, length, (lo, hi) in zip(labels, extras["lengths"], ranges):
                if min(length / lo, hi / length) < 1.02:
                    hits.append(f"spectrum length[{label}]={length:.3g}")
        for name, label in (("ell", "noise"), ("private_ell", "private")):
            if name not in extras:
                continue
            lo, hi = np.exp(self.likelihood.ell_lo), np.exp(self.likelihood.ell_hi)
            for j, m in enumerate(self.problem.modalities):
                length = extras[name][j]
                if min(length / lo[j], hi[j] / length) < 1.02:
                    hits.append(f"{label} length scale[{m}]={length:.3g}")
        return hits, modalities

    def _extras(self, lik, v):
        _, jnp, _, _ = runtime()
        return {k: np.asarray(a) for k, a in lik.extras(jnp.asarray(v[lik.n :])).items()}


class WhittleEstimator(_WhittleFit):
    """Frequency-domain estimator of shared response timing.

    Describe the model here and pass the recordings to ``fit``. Fits of
    datasets with the same participants, modalities, features and sample times
    reuse one compiled model; ``whittle_estimate`` builds and fits in one call.
    See the module documentation for the procedure.

    Parameters
    ----------
    n_factors, responses, priors, length_scale
        As for ``BayesianMultimodalSRM``. Responses with free parameters are
        estimated; a response that has none stays fixed.
    noise : {"diag_ou", "white", "lowrank_ou"}
        Private noise. ``"diag_ou"`` adds one Ornstein-Uhlenbeck process per
        feature to white noise. ``"lowrank_ou"`` also adds a Matern-3/2 latent
        per participant and modality, with a loading per feature and a length
        scale per modality. Within each run the group's features must share
        one missing-sample pattern.
    reference : str, optional
        Modality that timing is reported against. Defaults to the first modality
        with a fixed response, or the first modality.
    scan_step : float
        Largest spacing of the lag grid, in timestamp units.
    scan_points : int
        Number of grid values for a scale parameter, spaced by ratio.
    response_quadrature_order : int
        Quadrature order for response families without a closed form.
    """

    def __init__(
        self,
        *,
        n_factors,
        responses,
        priors,
        noise="diag_ou",
        length_scale=3.0,
        reference=None,
        scan_step=2.5,
        scan_points=4,
        response_quadrature_order=16,
    ):
        if noise not in NOISE:
            raise ValueError(f"noise must be one of {NOISE}")
        if not np.isfinite(scan_step) or scan_step <= 0:
            raise ValueError("scan_step must be positive")
        if _count(scan_points, "scan_points") < 2:
            raise ValueError("scan_points must be at least 2")
        self._fitted = None
        self._options = dict(
            n_factors=n_factors,
            responses=responses,
            priors=priors,
            noise=noise,
            length_scale=length_scale,
            reference=reference,
            scan_step=scan_step,
            scan_points=scan_points,
            response_quadrature_order=response_quadrature_order,
        )

    def _compile(self, data):
        """Build the problem and likelihood for these participants, features and clocks."""
        o = self._options
        self._data = data
        self._signed = _signature(data)
        # What a worker process needs to rebuild this estimator.
        self._token = uuid.uuid4().hex
        self._init = dict(o, data=data)
        self._setup(
            data,
            o["n_factors"],
            o["responses"],
            o["priors"],
            o["noise"],
            o["length_scale"],
            o["reference"],
            o["response_quadrature_order"],
            "shared",
        )
        self._test_likelihood = None
        self.scans = self._scan_grid(o["scan_step"], o["scan_points"])
        return self

    # ---- pieces --------------------------------------------------------------------------
    def _untapered(self):
        if self._test_likelihood is None:
            self._test_likelihood = CoherentWhittle(self.problem, self.noise, taper=0.0)
        return self._test_likelihood

    def _noise(self, x, extras):
        p = self.problem
        white = np.array([x[p.indices["noise", s, m]] for s, m in p.groups])
        if "V" in extras:
            groups = {group: i for i, group in enumerate(p.groups)}
            private = np.bincount([groups[key[:2]] for key in p.keys], weights=extras["V"] ** 2)
        out = {}
        for j, m in enumerate(p.modalities):
            g = self.likelihood.group_modality == j
            out[m] = dict(white_variance=float(np.median(white[g])))
            if "tau2" in extras:
                out[m].update(
                    ou_variance=float(np.median(extras["tau2"][g])),
                    ou_length_scale=float(extras["ell"][j]),
                )
            if "V" in extras:
                out[m].update(
                    private_variance=float(np.median(private[g])),
                    private_length_scale=float(extras["private_ell"][j]),
                )
        return out

    def _surrogate(self, lik, d, modality, rng, offsets):
        """Phase-randomise one modality's coefficients about its fitted mean.

        One phase per frequency is shared by all its participants and features,
        so its spectra and its own cross-spectra are kept and only its relation
        to the other modalities is destroyed. The fitted offsets' contribution
        (offset times the window's transform) is left in place: with a taper or a
        mask the mean is spread over all frequencies, and scrambling it would give
        every surrogate a component that no model can fit.
        """
        _, jnp, _, _ = runtime()
        j = self.problem.modalities.index(modality)
        out = {}
        for run, st in lik.struct.items():
            J = np.array(d[run]["J"])
            nf = int(st.nf[j])
            phase = rng.uniform(0, 2 * np.pi, nf)
            phase[0] = 0.0
            if st.n[j] % 2 == 0:
                phase[-1] = np.pi * rng.integers(0, 2)
            rows = np.flatnonzero(st.key_modality == j)
            mean = (offsets[st.keys][:, None] * np.asarray(d[run]["window"]))[rows, :nf]
            J[rows, :nf] = mean + (J[rows, :nf] - mean) * np.exp(1j * phase)[None, :]
            out[run] = dict(d[run], J=jnp.asarray(J))
        return out

    def simulate(self, v, rng, *, data=None, fine_dt=0.05):
        """One dataset drawn from the model at parameters ``v`` and the sample times of ``data``.

        Generated in the time domain: a fresh Matern-3/2 latent per run passed
        through the responses, plus the fitted private noise components.
        Samples masked in ``data`` are masked in the result.
        """
        data = self._data if data is None else data
        p, lik = self.problem, self.likelihood
        K = lik.K
        x = np.asarray(v[: lik.n])
        extras = self._extras(lik, np.asarray(v))
        W = x[: lik.nk * K].reshape(lik.nk, K)
        kernels = {m: self._kernel(m, x) for m in p.modalities}
        reach = 5.0 + max(
            [abs(e) for k in kernels.values() if not isinstance(k, Identity) for e in k.support]
            + [0.0]
        )
        rows = {}
        for i, (s, m, _) in enumerate(p.keys):
            rows.setdefault((s, m), []).append(i)
        latent, out = {}, {}
        for s, runs in data.items():
            for run, modalities in runs.items():
                if run not in latent:
                    every = np.concatenate(
                        [
                            np.asarray(series.times)
                            for q in data.values()
                            for series in q.get(run, {}).values()
                        ]
                    )
                    grid = np.arange(every.min() - reach, every.max() + reach, fine_dt)
                    latent[run] = (grid, _matern32(rng, grid, float(p.gp_length_scale(x)), K))
                for m, series in modalities.items():
                    t = np.asarray(series.times, float)
                    index, g, j = rows[s, m], p.groups.index((s, m)), p.modalities.index(m)
                    offsets = x[[p.indices["offset", s, m, p.keys[i][2]] for i in index]]
                    signal = _respond(kernels[m], latent[run][1], latent[run][0], t)
                    values = signal @ W[index].T + offsets
                    white = np.sqrt(x[p.indices["noise", s, m]])
                    values = values + white * rng.normal(size=values.shape)
                    if "tau2" in extras:
                        rho = np.exp(-np.diff(t) / extras["ell"][j])
                        e = np.empty_like(values)
                        e[0] = rng.normal(size=len(index))
                        for i in range(1, len(t)):
                            innovation = rng.normal(size=len(index))
                            e[i] = rho[i - 1] * e[i - 1] + np.sqrt(1 - rho[i - 1] ** 2) * innovation
                        values = values + np.sqrt(extras["tau2"][g]) * e
                    if "V" in extras:
                        # Draw through gaps, even when missing rows were omitted.
                        step = lik.struct[run].steps[j]
                        slots = np.rint((t - t[0]) / step).astype(int)
                        times = np.arange(max(2, slots[-1] + 1)) * step
                        path = _matern32(rng, times, extras["private_ell"][j], 1)
                        values = values + path[slots] * extras["V"][index]
                    # Keep the recording's layout: its feature columns and its mask, so a
                    # replicate has the same missing samples as the data.
                    columns = [p.keys[i][2] for i in index]
                    full = np.zeros(np.asarray(series.values).shape)
                    full[:, columns] = values
                    out.setdefault(s, {}).setdefault(run, {})[m] = TimeSeries(
                        full, t, np.asarray(series.mask, bool)
                    )
        return out

    def _refit(self, simulated, u):
        """Bootstrap from the fitted optimum, without repeating the scan."""
        lik = self.likelihood
        d = lik.data_for(self._problem(simulated))
        fit = self._solve(lik, d, u)
        if lik.K == 1:
            runs = [fit]
            fit = self._orient(lik, d, lik.physical(u), fit, runs)
            fit["nonfinite"] = sum(r["nonfinite"] for r in runs)
        return fit

    def _bootstrap(self, data, u, replicates, seed, n_jobs=1):
        """Parametric bootstrap: simulated datasets, each refitted from the estimate."""
        lik = self.likelihood
        v = lik.physical(u)
        rng = np.random.default_rng([seed, 11])
        zero = np.zeros((len(self.free), len(self.free)))
        draws, nonfinite = [], 0
        if worker_count(n_jobs, replicates) > 1:
            # Simulate in order here, so the replicates do not depend on n_jobs.
            datasets = [self.simulate(v, rng, data=data) for _ in range(replicates)]
            tasks = [(self._token, self._init, simulated, np.asarray(u)) for simulated in datasets]
            fits = ordered_tasks(_bootstrap_task, tasks, n_jobs)
        else:
            fits = (self._refit(self.simulate(v, rng, data=data), u) for _ in range(replicates))
        for fit in fits:
            nonfinite += fit["nonfinite"]
            xb = lik.physical(fit["u"])[: lik.n]
            free = [xb[i] for i in self.free.values()]
            if not fit["failed"]:
                draws.append(np.concatenate([free, self._derived(xb, zero)[0]]))
        return np.array(draws), nonfinite

    # ---- the procedure -------------------------------------------------------------------
    def fit(
        self,
        data,
        *,
        coupling=None,
        surrogates=0,
        bootstrap=0,
        alpha=0.05,
        random_state=0,
        n_jobs=1,
        uncertainty="hessian",
    ):
        """Estimate one dataset.

        The model is compiled on the first call and reused for every later
        dataset with the same participants, modalities, features and sample
        times. A different layout compiles again.

        Parameters
        ----------
        data : nested mapping
            Participant to run to modality to ``TimeSeries``. Each modality's samples
            must lie on a regular grid within a run; missing samples are simply absent.
        coupling : {None, "blocks"}
            Request ``"blocks"`` to run ``evaluate_coupling`` on the observations
            against the reference, with times in seconds, rank ``min(3, n_factors)``
            and seed 0. For Gaussian or identity responses an interior, settled
            peak delay needs p <= 0.05, a positive held-out effect interval,
            within-modality support and agreement with the diagnostic's delay
            interval inside ±6 s. Asymmetric responses can be "timing compatible"
            when predicted block alignment agrees, without establishing the peak.
            Double gammas contribute 5 s to the planned window centre, target
            minus reference. Slow clocks use shorter blocks and local line checks.
            Widths remain conditional. By default no
            test runs. Choose either blocks or positive ``surrogates``.
        surrogates : int
            Phase-randomised surrogates per estimated modality for the legacy
            test. Zero skips it. The smallest attainable p-value is
            ``1 / (surrogates + 1)``, so at least 19 are needed for ``alpha=0.05``.
            Each surrogate repeats the whole search.
        bootstrap : int
            Parametric-bootstrap replicates for standard errors; 0 skips them.
        alpha : float
            Level for the legacy test. The block test always uses 0.05.
        random_state : int
            Seed of the start, the surrogates and the bootstrap.
        n_jobs : int
            Worker processes for the surrogate searches and bootstrap refits; -1
            uses every core. Results do not depend on it. Each worker builds and
            compiles its own copy of the model, so it pays off when a search takes
            longer than that. Leave it at 1 on a GPU: the workers would compete for
            the device's memory, and a search there is fast already.
        uncertainty : {"hessian", "robust", "none"}
            ``"hessian"`` gives inverse-Hessian standard errors. ``"robust"`` uses
            a participant sandwich covariance and t intervals with one fewer
            degree of freedom than participants. This measures roster variation
            conditional on the shared recording. It cannot capture variation
            across recordings, and it excludes the bootstrap. ``"none"`` skips the
            Hessian: the standard errors and ``covariance`` are nan, and nothing
            checks that the estimate is a minimum; the estimate, the bootstrap and
            the coupling test are the same. The Hessian's cost grows with the
            square of the number of parameters.
        """
        _, jnp, _, _ = runtime()
        from .fitting import initial_points

        surrogates = _replicates(surrogates, "surrogates")
        _check_coupling(coupling, surrogates)
        bootstrap = _replicates(bootstrap, "bootstrap")
        hessian, robust = _uncertainty(uncertainty)
        problem, d = self._ready(data)
        df = None
        if robust:
            if bootstrap:
                raise ValueError('uncertainty="robust" requires bootstrap=0')
            df = len({s for s, _ in self.problem.groups}) - 1
            if df < 1:
                raise ValueError('uncertainty="robust" requires at least two participants')
        seed = _count(random_state, "random_state")
        if not 0 < alpha < 1:
            raise ValueError("alpha must lie strictly between 0 and 1")
        started = time.perf_counter()
        lik, p = self.likelihood, self.problem
        x0 = initial_points(problem, 1, seed)[0]
        with single_threaded():
            best, profiles, runs = self._search(lik, d, x0)
        searched = time.perf_counter()
        v = lik.physical(best["u"])
        x = v[: lik.n]
        extras = self._extras(lik, v)
        names = list(self.free)
        if best["failed"] or not hessian:
            # Not asked for, or there is no objective to differentiate at an unusable endpoint.
            cov = np.full((len(names), len(names)), np.nan)
            info = dict(method="none", dropped=0, negative=0)
        else:
            cov, info = self._covariance(v, d, robust=robust)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
        values, derived_se, indistinct = self._derived(x, cov)
        at_bounds, bounded = self._bounds(x, extras)
        notes = []
        if lik.missing:
            notes.append(MISSING_NOTE)
            warnings.warn(MISSING_NOTE, UserWarning, stacklevel=2)
        if info["negative"] or info["dropped"]:
            notes.append(
                "the Hessian is not positive definite at the estimate; standard errors are "
                "unreliable"
            )
        if info["negative"]:
            # Not a minimum: an error computed from the remaining directions would be too small.
            se = np.full(len(se), np.nan)
            derived_se = np.full(len(derived_se), np.nan)
        for m in indistinct:
            notes.append(
                f"{m}: the spread is not distinguishable from the reference's, where the "
                "relative width's standard error is unreliable"
            )
        if best["failed"]:
            notes.append(
                "the search ended on a non-finite objective or gradient; the estimate is unusable"
            )
        elif best.get("anchor_at_bound"):
            at_bounds.append(f"sign anchor {p.anchor} near zero")
            notes.append("the sign anchor remained near zero after restarting the search")
        elif best.get("relative_failed"):
            notes.append("a relative sign check ended without a usable objective or gradient")
        elif not best["settled"]:
            reason = {
                "converged": "stopped on a small objective decrease",
                "budget": "ran out of iterations before converging",
                "line search": "found no acceptable step before converging",
            }[best["stop"]]
            notes.append(
                f"the search {reason} (largest gradient entry "
                f"{best['gradient']:.2g}); the estimate may not be a minimum"
            )
        result = WhittleResult(
            kernels={m: self._kernel(m, x) for m in p.modalities},
            parameters={k: (float(x[self.free[k]]), float(se[i])) for i, k in enumerate(names)},
            covariance=cov,
            participant_df=df,
            peak_delay={},
            relative_width={},
            reference=self.reference,
            scan={
                k: dict(
                    grid=s["grid"],
                    objective=(np.array(s["objective"]) - best["objective"]).tolist(),
                )
                for k, s in profiles.items()
            },
            at_bounds=at_bounds,
            noise=self._noise(x, extras),
            loadings=x[: lik.nk * lik.K].reshape(lik.nk, lik.K),
            keys=list(p.keys),
            objective=best["objective"],
            evaluations=sum(r["evaluations"] for r in runs),
            nonfinite=sum(r["nonfinite"] for r in runs),
            search=dict(
                stop=best["stop"],
                gradient=best["gradient"],
                settled=best["settled"],
                unsettled=sum(not r["settled"] for r in runs),
            ),
            hessian=info,
            x=v,
            notes=notes,
        )
        if lik.K == 1:
            result.search["anchor_restarts"] = best.get("anchor_restarts", 0)
            result.search["relative_restarts"] = best.get("relative_restarts", 0)
            result.search["relative_updates"] = best.get("relative_updates", [])
        measured = time.perf_counter()
        spread = np.full(len(names) + 2 * len(self.estimated), np.nan)
        if bootstrap:
            draws, bad = self._bootstrap(data, best["u"], bootstrap, seed, n_jobs)
            if len(draws) >= 2:
                spread = draws.std(axis=0, ddof=1)
            if len(draws) < bootstrap:
                result.notes.append(
                    f"{bootstrap - len(draws)} of {bootstrap} bootstrap refits ended on a "
                    "non-finite objective and were left out"
                )
            result.bootstrap = dict(
                replicates=bootstrap,
                used=len(draws),
                nonfinite=bad,
                se={k: float(spread[i]) for i, k in enumerate(names)},
                mean={
                    k: float(draws[:, i].mean()) if len(draws) else float("nan")
                    for i, k in enumerate(names)
                },
            )
        resampled = time.perf_counter()
        coupling_unsettled = False
        if coupling == "blocks":
            result.coupling_results = _block_results(
                data, self.reference, self.estimated, lik.K, result.kernels
            )
        elif surrogates:
            test = self._untapered()
            dt = test.data_for(problem)
            real, _, extra = self._search(test, dt, x0)
            if real["failed"]:
                result.notes.append(
                    "the coupling test's search on the data ended on a non-finite objective or "
                    "gradient; its p-values are undefined"
                )
            elif not real["settled"]:
                coupling_unsettled = True
                result.notes.append(
                    "the coupling test's search on the data did not settle "
                    f"(largest gradient entry {real['gradient']:.2g}); timing is not established"
                )
            xt = test.physical(real["u"])[: test.n]
            offsets = np.asarray(p.arrays(jnp.asarray(xt))[1])
            for m in self.estimated:
                rng = np.random.default_rng([seed, 7, p.modalities.index(m)])
                if worker_count(n_jobs, surrogates) > 1:
                    # Draw the phases in order here, so the test does not depend on n_jobs.
                    drawn = [self._surrogate(test, dt, m, rng, offsets) for _ in range(surrogates)]
                    tasks = [
                        (
                            self._token,
                            self._init,
                            {run: np.asarray(d[run]["J"]) for run in d},
                            np.asarray(x0),
                        )
                        for d in drawn
                    ]
                    fits = ordered_tasks(_surrogate_task, tasks, n_jobs)
                else:
                    fits = [
                        self._search(test, self._surrogate(test, dt, m, rng, offsets), x0)
                        for _ in range(surrogates)
                    ]
                # A surrogate whose search failed would count as worse than the data.
                unusable = sum(f[0]["failed"] for f in fits)
                fits = [f for f in fits if not f[0]["failed"]]
                if unusable:
                    result.notes.append(
                        f"{m}: {unusable} of {surrogates} surrogate searches ended on a "
                        "non-finite objective and were left out"
                    )
                objectives = np.array([f[0]["objective"] for f in fits])
                index = self.free.get((m, "lag"))
                scatter = objectives.std() if len(fits) else 0.0
                every = [r for f in fits for r in f[2]] + list(extra)
                result.coupling[m] = dict(
                    # Without the data's own objective there is nothing to rank.
                    p=np.nan
                    if real["failed"]
                    else float((1 + np.sum(objectives <= real["objective"])) / (len(fits) + 1)),
                    z=float((real["objective"] - objectives.mean()) / scatter)
                    if scatter
                    else np.nan,
                    surrogates=len(fits),
                    unsettled=sum(not f[0]["settled"] for f in fits) + (not real["settled"]),
                    objective=real["objective"],
                    objectives=objectives.tolist(),
                    lags=None
                    if index is None
                    else [float(test.physical(f[0]["u"])[index]) for f in fits],
                    nonfinite=sum(r["nonfinite"] for r in every),
                    evaluations=sum(r["evaluations"] for r in every),
                )
        for j, m in enumerate(self.estimated):
            # Timing is relative to the reference, so an estimated reference must pass too.
            tested = [m] + [r for r in (self.reference,) if r in self.estimated and r != m]
            # An undefined p-value has not passed.
            failed = [
                q for q in tested if q in result.coupling and not result.coupling[q]["p"] <= alpha
            ]
            if not best["settled"] or coupling_unsettled:
                status = "not converged"
            elif bounded.intersection(tested):
                status = "at bound"
            elif coupling == "blocks":
                status = _block_status(
                    result.coupling_results.get(m), values[2 * j], result.kernels
                )
            elif m not in result.coupling:
                status = "untested"
            elif failed:
                p_value = result.coupling[failed[0]]["p"]
                status = f"not established ({failed[0]} coupling test p = {p_value:.2f})"
            else:
                status = "established"
            width_status = _width_status(status, coupling == "blocks")
            extra_se = spread[len(names) + 2 * j :][:2] if bootstrap else (None, None)
            for k, target in enumerate((result.peak_delay, result.relative_width)):
                target[m] = Timing(
                    float(values[2 * j + k]),
                    float(derived_se[2 * j + k]),
                    status if k == 0 else width_status,
                    None if extra_se[k] is None else float(extra_se[k]),
                    df,
                )
        self._fitted = (result, problem)
        finished = time.perf_counter()
        result.seconds = dict(
            search=searched - started,
            hessian=measured - searched,
            bootstrap=resampled - measured,
            coupling=finished - resampled,
            total=finished - started,
        )
        return result

    def infer_latent(
        self, result, data=None, *, times=None, participants="all", modalities=None, shrink=True
    ):
        """Latent time courses at a frequency-domain estimate.

        The estimator integrates the latent out, so ``fit`` does not return it.
        This reconstructs its posterior mean at the fitted loadings, responses
        and noise: a linear solve per frequency, then an inverse transform. It
        is conditional on those parameters and uses the untapered likelihood, so
        the ends of a run are not weighted down.

        Parameters
        ----------
        result : WhittleResult
            An estimate from this estimator.
        data : nested mapping, optional
            The data ``result`` was fitted to; may be omitted only for the
            result of this estimator's latest ``fit``.
        times : array-like or mapping of run to array-like, optional
            Where to evaluate the latent, in timestamp units. By default each
            run's own grid at the finest sampling interval among its
            modalities. The latent grid may be finer internally when all
            observation clocks are slow. Requested times evaluate that
            band-limited reconstruction without adding information.
        participants : "all", "each" or a sequence of participant names
            ``"all"`` gives the group latent, conditioned on every
            participant. ``"each"`` gives one latent per participant,
            conditioned on that participant's data alone. A sequence conditions
            on those participants together (leave one out, for example). Every
            version is in the same latent space.
        modalities : sequence of str, optional
            Condition on these modalities only. By default all of them.
        shrink : bool
            ``True`` (default) is the posterior mean, which the prior pulls
            toward zero where the selected data say little. ``False`` is the
            noise-weighted projection of the data through the loadings without
            the prior, the analogue of a shared response model's
            ``W.T @ X``. It is unstable where the selected data barely
            constrain a factor; frequencies they do not determine are set to
            zero and counted in ``metadata["undetermined_frequencies"]``.

        Returns
        -------
        dict
            Run to ``PosteriorSeriesResult`` (time by factor), or participant to
            such a dict for ``participants="each"``. The latent is on the clock
            of the model: a modality sees it delayed by its fitted response.
            ``std`` is one value per factor, the posterior standard deviation
            averaged over the run. ``valid`` is False outside the run.

        Notes
        -----
        The group latent is not the mean of the per-participant latents: each of
        those is shrunk by the prior on its own. The transform treats a run as
        periodic, so the first and last few length scales of a run also carry
        information from its other end.
        """
        from ..posterior_results import PosteriorSeriesResult

        if data is not None:
            problem = self._problem(data)
        elif self._fitted is not None and self._fitted[0] is result:
            problem = self._fitted[1]
        else:
            raise ValueError(
                "pass the data this result was fitted to: it is not the latest result of this "
                "estimator's fit"
            )
        lik = self._untapered()
        d = lik.data_for(problem)
        p = self.problem
        names = list(dict.fromkeys(s for s, _ in p.groups))
        chosen = list(p.modalities) if modalities is None else list(modalities)
        if not chosen or not set(chosen) <= set(p.modalities):
            raise ValueError(f"modalities must be among {list(p.modalities)}")
        if isinstance(participants, str):
            if participants not in ("all", "each"):
                raise ValueError('participants must be "all", "each" or a sequence of names')
            subsets = {"all": [names]} if participants == "all" else {s: [s] for s in names}
            subsets = {k: (v[0] if participants == "all" else v) for k, v in subsets.items()}
        else:
            listed = list(participants)
            if not listed or not set(listed) <= set(names):
                raise ValueError("participants names someone who is not in the fitted data")
            subsets = {"all": listed}
        v = np.asarray(result.x, float)

        def series(run, who):
            st = lik.struct[run]
            select = np.array([s in who and m in chosen for s, m in p.groups])
            Z, variance, determined = lik.latent_coefficients(v, d[run], run, select, shrink)
            N = st.N
            requested = times.get(run) if isinstance(times, dict) else times
            grid = st.origin + st.dt0 * np.arange(0, N, st.refinement)
            if requested is None:
                at, values = grid, np.real(np.fft.ifft(Z, axis=0))[:: st.refinement] * np.sqrt(N)
            else:
                at = np.asarray(requested, float)
                index = np.fft.fftfreq(N) * N
                phase = np.exp(2j * np.pi * np.outer((at - st.origin) / st.dt0, index) / N)
                values = np.real(phase @ Z) / np.sqrt(N)
            tolerance = 1e-9 * max(1.0, abs(grid[-1]))
            valid = (at >= grid[0] - tolerance) & (at <= grid[-1] + tolerance)
            std = np.sqrt(np.maximum(variance.sum(0) / N, 0.0))[None, :] * np.ones_like(values)
            values = np.where(valid[:, None], values, np.nan)
            return PosteriorSeriesResult(
                values,
                at,
                valid,
                metadata=dict(
                    conditioned_on=dict(participants=list(who), modalities=chosen),
                    shrink=bool(shrink),
                    undetermined_frequencies=int((~determined).sum()),
                ),
                std=std,
            )

        out = {key: {run: series(run, who) for run in lik.struct} for key, who in subsets.items()}
        return out["all"] if "all" in out and not (participants == "each") else out

    def exact_map(self, result, data=None):
        """Maximise the exact posterior density from a frequency-domain estimate.

        The exact model has white private noise only. Its MAP search starts
        from ``result`` and drops any coloured private noise components.
        Its cost grows with the cube of a run's observations per participant
        group. Returns the fitted kernels, the exact objective, the parameter
        vector, the evaluation counts and how the search ended (``stop``,
        ``gradient``, ``settled``). ``data`` may be omitted only for the
        result of this estimator's latest ``fit``.
        """
        jax, jnp, _, _ = runtime()
        if data is not None:
            problem = self._problem(data)
        elif self._fitted is not None and self._fitted[0] is result:
            problem = self._fitted[1]
        else:
            raise ValueError(
                "pass the data this result was fitted to: it is not the latest result of this "
                "estimator's fit"
            )
        n = self.likelihood.n
        value_gradient = compiled(
            jax.value_and_grad(lambda u: problem.objective(problem.from_unconstrained(u)[0]))
        )
        start = problem.to_unconstrained(_interior(problem, result.x[:n]))
        fit = _minimize(lambda u: value_gradient(jnp.asarray(u)), start)
        x = np.asarray(problem.from_unconstrained(jnp.asarray(fit["u"]))[0])
        return dict(
            kernels={m: self._kernel(m, x) for m in problem.modalities},
            objective=fit["objective"],
            x=x,
            evaluations=fit["evaluations"],
            nonfinite=fit["nonfinite"],
            stop=fit["stop"],
            gradient=fit["gradient"],
            settled=fit["settled"],
        )


def whittle_estimate(
    data,
    *,
    n_factors,
    responses,
    priors,
    noise="diag_ou",
    length_scale=3.0,
    reference=None,
    coupling=None,
    surrogates=0,
    bootstrap=0,
    alpha=0.05,
    random_state=0,
    n_jobs=1,
    uncertainty="hessian",
    **options,
):
    """Estimate shared response timing of the GP model in the frequency domain.

    A fast alternative to the exact MAP fit of ``BayesianMultimodalSRM`` for
    shared responses on regularly sampled data. See ``WhittleEstimator`` for the
    arguments, ``WhittleEstimator.fit`` for ``coupling``, ``surrogates``, ``bootstrap``,
    ``alpha`` and ``uncertainty``, and ``WhittleResult`` for what is returned.

    What it does not provide: absolute lags or widths, intervals with guaranteed
    coverage, reliable widths or standard errors when a block of samples is
    missing, or evidence of no coupling from a test that does not reject.
    """
    estimator = WhittleEstimator(
        n_factors=n_factors,
        responses=responses,
        priors=priors,
        noise=noise,
        length_scale=length_scale,
        reference=reference,
        **options,
    )
    return estimator.fit(
        data,
        coupling=coupling,
        surrogates=surrogates,
        bootstrap=bootstrap,
        alpha=alpha,
        random_state=random_state,
        n_jobs=n_jobs,
        uncertainty=uncertainty,
    )
