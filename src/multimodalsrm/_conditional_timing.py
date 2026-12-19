"""Reference-conditioned timing with Gaussian random target loadings."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .bayesian.whittle import BOUND_TOLERANCE, Timing
from .bayesian.whittle_likelihood import GRID_TOLERANCE
from .kernels import DilatedDoubleGamma, Identity
from .lags import peak_delay


@dataclass
class ConditionalTiming:
    """Experimental timing estimate. A zero loading weight leaves the peak unavailable."""

    kernel: DilatedDoubleGamma | None
    peak_delay: Timing
    loading_weight: float


def _ar1(x):
    # Pooled across channels within a person. The biased autocovariance
    # keeps the fitted AR coefficient strictly inside the stationary region.
    return (x[:, 1:] * x[:, :-1]).sum((1, 2)) / (x**2).sum((1, 2))


def _reference_spectrum(x, dt, length, omega):
    """Wiener estimate of one drive from the fast view alone."""
    samples = x.shape[1]
    values, vectors = np.linalg.eigh(x.transpose(0, 2, 1) @ x / samples)
    direction = vectors[:, :, -1:]
    score = x @ direction
    residual = x - score @ direction.transpose(0, 2, 1)
    noise = values[:, :-1].mean(1, keepdims=True)
    signal = values[:, -1:] - noise
    if np.any(noise <= 0) or np.any(signal <= 0):
        raise ValueError("need a leading reference direction and residual variance")
    phi = _ar1(residual)[:, None]
    sensor = noise * dt * (1 - phi**2) / abs(1 - phi * np.exp(-1j * omega * dt)) ** 2
    scale = length / np.sqrt(3)
    power = signal * 4 * scale / (1 + (omega * scale) ** 2) ** 2
    return np.fft.rfft(score[:, :, 0], n=2 * samples) * power / (power + sensor)


def _predictors(x, y, fast, slow, length, kernel):
    """Return standardized predictors and their lag and log-scale derivatives."""
    dt = fast[1] - fast[0]
    step = round((slow[1] - slow[0]) / dt)
    margin = (step + GRID_TOLERANCE) * dt
    if step <= 1 or fast[0] - slow[0] > margin or slow[-1] - fast[-1] > margin:
        raise ValueError("need a faster reference covering the same time span")
    omega = 2 * np.pi * np.fft.rfftfreq(2 * len(fast), dt)
    drive = _reference_spectrum(x, dt, length, omega)
    s = 1j * omega
    drive *= np.exp(s * (slow[0] - fast[0]))
    phi = _ar1(y)[:, None, None]

    def whiten(series):
        v = series[:, 1:] - phi * series[:, :-1]
        return v - v.mean(axis=1, keepdims=True)

    target = whiten(y)
    target /= np.sqrt(np.mean(target**2, axis=(1, 2), keepdims=True))

    def predictors(theta):
        lag, log_scale = theta
        # Both lobes dilate together. A common gain cancels on normalization.
        z = s * np.exp(log_scale)
        peak = (1 + z) ** -kernel.peak_shape
        tail = kernel.undershoot_ratio * (1 + z) ** -kernel.undershoot_shape
        change = (kernel.undershoot_shape * tail - kernel.peak_shape * peak) * z / (1 + z)
        h = peak - tail
        filters = np.exp(-s * lag) * np.stack([h, -s * h, change])
        series = np.fft.irfft(drive[:, None] * filters)
        r = whiten(series[:, :, : step * len(slow) : step].transpose(0, 2, 1))
        r /= np.linalg.norm(r[:, :, :1], axis=1, keepdims=True)
        # Differentiate the unit vector by projecting away its radial component.
        r[:, :, 1:] -= r[:, :, :1] * (r[:, :, :1] * r[:, :, 1:]).sum(1, keepdims=True)
        return r.transpose(0, 2, 1) @ target

    return predictors


def _marginal(projections):
    """Profile the common variance after integrating independent target slopes.

    For unit predictor r and slope variance v, each column has covariance
    I + v rr'. Its eigenvalue in direction r is estimated by the mean
    squared projection, constrained to be at least one.
    """
    n, _, p = projections.shape
    score = projections[:, 0]
    power = np.mean(score**2, axis=1)
    level = power.mean()
    if level <= 1:
        return 0.0, np.zeros(2), np.zeros((n, 2)), 0.0
    weight = 1 - 1 / level
    loss = 0.5 * n * p * (np.log(level) - (level - 1))
    slopes = -np.einsum("np,ndp->nd", score, projections[:, 1:])
    # Participant influences include re-estimation of the profiled variance.
    influence = weight * slopes + (power - level)[:, None] * slopes.mean(0) / level**2
    return loss, weight * slopes.sum(0), influence, weight


def _conditional_timing(model, data, robust):
    """Fit the conditional model on the configured two-view design."""
    problem = model.problem
    ref = model.reference
    if model.latent != "idiosyncratic" or problem.features != 1 or model.noise != "diag_ou":
        raise ValueError("conditional timing requires one idiosyncratic factor and diag_ou noise")
    if len(problem.modalities) != 2 or len(problem.systems) != 1:
        raise ValueError("conditional timing requires two modalities and one run")
    other = next(m for m in problem.modalities if m != ref)
    kernel = problem.responses[other].initial_kernel()
    if not (
        isinstance(problem.responses[ref].initial_kernel(), Identity)
        and isinstance(kernel, DilatedDoubleGamma)
        and set(model.free) == {(other, "lag"), (other, "peak_scale")}
    ):
        raise ValueError("expected an Identity reference and Response.hrf() with fixed ratio")
    if robust and len(data) < 2:
        raise ValueError("robust intervals require at least two participants")
    if model.likelihood.missing:
        raise ValueError("conditional timing requires complete regular grids")
    run = next(iter(problem.systems))

    def view(m):
        times = next(iter(model._data.values()))[run][m].times
        for person, runs in data.items():
            if runs.keys() != {run} or not np.array_equal(runs[run][m].times, times):
                raise ValueError("expected matching participant clocks and run")
            if runs[run][m].values.shape != model._data[person][run][m].values.shape:
                raise ValueError("expected matching feature counts")
        series = [runs[run][m].values for runs in data.values()]
        if len({a.shape[1] for a in series}) != 1 or series[0].shape[1] < 2:
            raise ValueError("need matching multichannel data in each modality")
        if len(times) < 4 or not np.allclose(
            np.diff(times), times[1] - times[0], rtol=GRID_TOLERANCE, atol=0
        ):
            raise ValueError("need at least four regular samples")
        a = np.stack(series)
        a -= a.mean(1, keepdims=True)
        if np.any((a**2).sum((1, 2)) == 0):
            raise ValueError("conditional timing requires varying observations")
        return a, times

    x, fast = view(ref)
    y, slow = view(other)
    projections = _predictors(x, y, fast, slow, problem.length_scale, kernel)
    lag, scale = [problem.parameter_priors[model.free[other, key]] for key in ("lag", "peak_scale")]
    if lag.family != "normal" or scale.family != "lognormal":
        raise ValueError("conditional timing requires normal lag and lognormal scale priors")
    center = np.array([lag.loc, scale.loc])
    precision = np.array([lag.scale, scale.scale], float) ** -2
    bounds = np.array([[lag.lower, lag.upper], np.log([scale.lower, scale.upper])])

    def objective(theta):
        value, grad, _, _ = _marginal(projections(theta))
        delta = theta - center
        # The prior density is defined in physical scale, as in the Whittle fit.
        return value + 0.5 * (delta**2 @ precision) + theta[1], grad + delta * precision + [0, 1]

    fit = minimize(objective, center, jac=True, method="L-BFGS-B", bounds=bounds)
    theta = fit.x
    _, _, influence, weight = _marginal(projections(theta))
    if weight == 0:
        return ConditionalTiming(None, Timing(np.nan, np.nan, "no loading variance"), 0.0)
    result = kernel.with_parameters(lag=theta[0], peak_scale=np.exp(theta[1]))
    peak = peak_delay(result)
    direction = np.array([1, peak - theta[0]])
    # Differentiate the two analytic scores, including the profiled loading variance.
    eps = 1e-5
    hessian = np.column_stack(
        [(objective(theta + d)[1] - objective(theta - d)[1]) / (2 * eps) for d in np.eye(2) * eps]
    )
    hessian = (hessian + hessian.T) / 2
    se = np.nan
    status = "untested"
    low, high = bounds.T
    if not fit.success or np.linalg.eigvalsh(hessian)[0] <= 0:
        status = "not converged"
    elif np.any(np.minimum(theta - low, high - theta) < BOUND_TOLERANCE * (high - low)):
        status = "at bound"
    else:
        u = np.linalg.solve(hessian, direction)
        if robust:
            se = np.std(influence @ u, ddof=1) * np.sqrt(len(data))
        else:
            se = np.sqrt(direction @ u)
    timing = Timing(peak, se, status, df=len(data) - 1 if robust else None)
    return ConditionalTiming(result, timing, weight)
