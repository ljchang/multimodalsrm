"""Conditional random effects for a lag and a positive response scale."""

from itertools import product

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ndtr, softmax

from .bayesian._backend import compiled, runtime
from .kernels import DilatedDoubleGamma, Gaussian

_LAG_SD = np.array([0, 0.125, 0.25, 0.375, 0.5, 0.7, 1, 1.4])
_LOG_SD = np.array([0, 0.03125, 0.0625, 0.10, 0.14, 0.20, 0.28, 0.40])


def _weights(x):
    w = np.ones_like(x)
    w[[0, -1]] = 0.5
    return w


def _transitions(x, sd, scale):
    """P(person | group) and spread prior with a point mass at exact pooling."""
    edges = np.r_[0, (sd[1:-1] + sd[2:]) / 2, np.inf]
    mass = np.r_[0.65, 0.35 * np.diff(2 * ndtr(edges / scale))]
    kernels = [np.eye(len(x))]
    for s in sd[1:]:
        k = np.exp(-0.5 * ((x[:, None] - x) / s) ** 2) * _weights(x)
        kernels.append(k / k.sum(axis=1, keepdims=True))
    return kernels, np.log(mass)


def _integrate(ll, lag, log_scale, prior, robust):
    """Sum over both spreads, both means and each person's bounded deviations."""
    n = len(ll)
    left, lp = _transitions(lag, _LAG_SD, 0.6)
    right, rp = _transitions(log_scale, _LOG_SD, 0.22)
    # Rescaling each person's likelihood by a constant cancels in all posteriors.
    density = np.exp(np.maximum(ll - ll.max((1, 2), keepdims=True), -600))
    pairs = list(product(range(len(left)), range(len(right))))
    logp = np.empty((len(pairs), len(lag), len(log_scale)))
    for j, (a, b) in enumerate(pairs):
        marginal = left[a] @ density @ right[b].T
        logp[j] = prior + lp[a] + rp[b] + np.log(marginal).sum(0)
    posterior = softmax(logp)
    means = posterior.sum(0)
    mass = posterior.sum((1, 2)).reshape(len(left), len(right))
    spreads = (mass.sum(1), mass.sum(0))
    sd = [p @ grid for p, grid in zip(spreads, (_LAG_SD, _LOG_SD))]
    zero = [p[0] for p in spreads]

    # Reverse the same contractions for marginal personal posteriors.
    theta = np.stack(np.meshgrid(lag, log_scale, indexing="ij"), -1).reshape(-1, 2)
    delta = theta - means.ravel() @ theta
    influence = np.zeros((n, 2))
    personal = np.zeros_like(density)
    for (a, b), weight in zip(pairs, posterior):
        marginal = left[a] @ density @ right[b].T
        personal += left[a].T @ (weight / marginal) @ right[b]
        if robust:
            # Derivative of the posterior mean w.r.t. one person's log-likelihood weight.
            influence += np.log(marginal).reshape(n, -1) @ (weight.reshape(-1, 1) * delta)
    prob = np.vstack([means.ravel(), (personal * density).reshape(n, -1)])
    center = prob @ theta
    diff = theta - center[:, None, :]
    cov = (diff.swapaxes(1, 2) * prob[:, None, :]) @ diff
    if robust:
        cov[0] = np.cov(influence.T) * n
    center[:, 1] = np.exp(center[:, 1])
    cov[:, 1, :] *= center[:, 1, None]
    cov[:, :, 1] *= center[:, 1, None]
    return center, cov, sd, zero


class ResponsePool:
    """Integrate random effects conditional on the native common fit's nuisance estimates."""

    def __init__(self, model):
        lik = model.likelihood
        if model.latent != "idiosyncratic" or lik.people < 2:
            raise ValueError(
                "response_delay='partial' needs idiosyncratic latents and at least two people"
            )
        m = model.estimated[0]
        kernel = model.problem.responses[m].kernel
        scale = "width" if isinstance(kernel, Gaussian) else "peak_scale"
        keys = [(m, "lag"), (m, scale)]
        if (
            not isinstance(kernel, (Gaussian, DilatedDoubleGamma))
            or m == model.reference
            or set(model.free) != set(keys)
        ):
            raise ValueError(
                "response_delay='partial' needs one Gaussian or dilated HRF target with only lag and scale free"
            )
        self.order = [keys.index(k) for k in model.free]
        indices = np.array([model.free[k] for k in keys])
        lag, width = [model.problem.parameter_priors[i] for i in indices]
        if (
            width.lower <= 0
            or not np.isfinite([lag.lower, lag.upper, width.lower, width.upper]).all()
        ):
            raise ValueError(
                "response_delay='partial' needs finite bounds and a positive minimum scale"
            )

        jax, jnp, _, _ = runtime()
        # Apart from a constant, the independent-drive log likelihood is
        # linear in person weights. Its gradient gives all log surfaces.
        scores = jax.grad(lik._weighted_nll, argnums=2)

        def surface(x, data, grid):
            def point(z):
                return -scores(x.at[indices].set(z), data, jnp.ones(lik.people))

            return jax.lax.map(point, grid, batch_size=4)

        self.surface = compiled(surface)

        self.coarse = []
        self.fine = []
        prior = []
        for p, log, step in [(lag, False, 0.125), (width, True, 0.04)]:
            bounds = np.array([p.lower, p.upper])
            if log:
                bounds = np.log(bounds)
            count = max(8, int(np.ceil((bounds[1] - bounds[0]) / step)))
            self.coarse.append(np.linspace(*bounds, count + 1))
            x = np.linspace(*bounds, 2 * count + 1)
            self.fine.append(x)
            values = np.exp(x) if log else x
            values = np.clip(values, p.lower, p.upper)
            lp = np.asarray(p.distribution().log_prob(jnp.asarray(values)))
            prior.append(lp + np.log(_weights(x)) + (x if log else 0))
        self.prior = prior[0][:, None] + prior[1]
        self.grid = np.stack(
            np.meshgrid(self.coarse[0], np.exp(self.coarse[1]), indexing="ij"), -1
        ).reshape(-1, 2)

    def fit(self, v, data, robust):
        raw = np.asarray(self.surface(v, data, self.grid))
        ll = raw.T.reshape(-1, *map(len, self.coarse))
        for axis, (x, y) in enumerate(zip(self.coarse, self.fine), 1):
            ll = CubicSpline(x, ll, axis=axis)(y)
        centers, cov, sd, zero = _integrate(ll, *self.fine, self.prior, robust)
        return centers[:, self.order], cov[:, self.order][:, :, self.order], sd, zero
