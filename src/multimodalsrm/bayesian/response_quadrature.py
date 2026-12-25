"""Differentiable finite response functionals, with shared quadrature rules.

Every covariance is a weighted Matérn Gram block. This preserves positive
semidefiniteness without discretizing the latent trajectory or observation clock.
Quadrature order controls an approximation, not a certified entrywise bound.
"""

from functools import lru_cache

import numpy as np
from scipy.stats import gamma, norm

from .. import _bateman
from ..kernels import BatemanSCR, DilatedDoubleGamma, DoubleGamma, Gamma, Gaussian, Identity
from ._backend import runtime

FAMILIES = (Identity, Gaussian, Gamma, DoubleGamma, DilatedDoubleGamma, BatemanSCR)


def validate_order(order):
    if (
        isinstance(order, (bool, np.bool_))
        or not isinstance(order, (int, np.integer))
        or not 8 <= order <= 1024
    ):
        raise ValueError("response_quadrature_order must be an integer from 8 to 1024")


# Decay lengths across a response's support. Half of it is an exponent in
# weighted_matern, which overflows beyond 709 and is accurate to 1e-12 up to here.
MAX_DECAY = 1000
_TAIL = 1e-8
_LOG_TAIL, _TAIL_NORMAL = np.log(_TAIL), norm.isf(_TAIL)


@lru_cache(None)
def gamma_tail():
    """Unit-scale gamma 1-1e-8 quantile, with its implicit shape derivative.

    With survival function Q(a, x) and density f, the derivative at x = q(a) is

        (dQ/da) / f = integral over s > 0 of (1 + s/x)^(a-1) e^-s (log(x + s) - digamma(a)),

    a smooth function of a and x. It is written out because JAX's own
    derivative of the incomplete gamma function cannot be differentiated again.
    """
    jax, jnp, jsp, _ = runtime()
    # Far in the tail (1 + s/x)^(a-1) grows slower than e^s decays.
    nodes, weights = np.polynomial.laguerre.laggauss(64)

    @jax.custom_jvp
    def quantile(shape):
        # Newton steps on log Q, which is concave, from the Wilson-Hilferty
        # approximation. Q = f times the integral above without its bracket.
        # A search with the incomplete gamma function runs loops inside a
        # loop, which took 0.3 s for each evaluation on a graphics card.
        c = 1 / (9 * shape)
        x = shape * (1 - c + _TAIL_NORMAL * jnp.sqrt(c)) ** 3
        for _ in range(6):
            ratio = jnp.sum(weights * jnp.exp((shape - 1) * jnp.log1p(nodes / x)))
            log_f = (shape - 1) * jnp.log(x) - x - jsp.special.gammaln(shape)
            x = x + (log_f + jnp.log(ratio) - _LOG_TAIL) * ratio
        return x

    @quantile.defjvp
    def derivative(primals, tangents):
        (shape,), (tangent,) = primals, tangents
        value = quantile(shape)
        ratio = jnp.exp((shape - 1) * jnp.log1p(nodes / value))
        slope = jnp.sum(weights * ratio * (jnp.log(value + nodes) - jsp.special.digamma(shape)))
        return value, slope * tangent

    return quantile


@lru_cache(None)
def _pair_map(batch):
    """Weighted Matérn sums over a vector of time differences, compiled once per batch size.

    ``RuleSet.pair`` is called outside compiled functions by prediction and latent
    inference, once per posterior draw; mapping a new closure there would compile it
    again on every call.
    """
    jax, jnp, _, _ = runtime()

    @jax.jit
    def run(flat, u, wa, v, wb, length):
        def one(d):
            return jnp.sum(wa * weighted_matern(d - u, -v[::-1], wb[::-1], length))

        return jax.lax.map(one, flat, batch_size=batch)

    return run


def rule(order, edges):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    a, b = np.asarray(edges[:-1]), np.asarray(edges[1:])
    return ((a[:, None] + b[:, None]) / 2 + (b - a)[:, None] * nodes / 2).ravel(), (
        (b - a)[:, None] * weights / 2
    ).ravel()


def weighted_matern(y, nodes, weights, length):
    """Sum weighted Matérn values in O(Q) preprocessing and O(log Q) per query.

    Prefix and suffix exponential moments avoid a Q by Q tensor integral.
    Nodes are increasing. Clamping exponential coordinates at the node endpoints
    keeps very distant queries finite while retaining their exact decay.
    """
    _, jnp, _, _ = runtime()
    rate = np.sqrt(3.0) / length
    center = (nodes[0] + nodes[-1]) / 2
    b = nodes - center
    plus = weights * jnp.exp(rate * b)
    minus = weights * jnp.exp(-rate * b)
    zero = jnp.zeros(1)
    p0 = jnp.concatenate((zero, jnp.cumsum(plus)))
    p1 = jnp.concatenate((zero, jnp.cumsum(plus * b)))
    s0 = jnp.concatenate((jnp.cumsum(minus[::-1])[::-1], zero))
    s1 = jnp.concatenate((jnp.cumsum((minus * b)[::-1])[::-1], zero))
    index = jnp.searchsorted(nodes, y)
    # At an endpoint use the interior derivative. The prefix/suffix partition
    # includes a boundary atom on exactly one side; clip's half derivative at
    # ties would give that atom a spurious Matérn slope.
    bounded = jnp.where(y < nodes[0], nodes[0], jnp.where(y > nodes[-1], nodes[-1], y))
    z = bounded - center
    d = y - center
    outside = jnp.abs(y - bounded)
    left = jnp.exp(-rate * z - rate * outside) * ((1 + rate * d) * p0[index] - rate * p1[index])
    right = jnp.exp(rate * z - rate * outside) * ((1 - rate * d) * s0[index] + rate * s1[index])
    return left + right


class ResponseQuadrature:
    def __init__(self, responses, indices, length_scale, order, *, minimum_length_scale=None):
        validate_order(order)
        self.responses = list(responses.values())
        self.names = list(responses)
        self.indices = indices
        self.length = length_scale
        self.order = int(order)
        self.positive_rule = rule(order, [0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0])
        self.gaussian_rule = rule(order, [-6, -4, -2, -1, 0, 1, 2, 4, 6])
        self.scr_rule = rule(order, [0, 1, 2, 3, 4, 6, 10, 20, 40, 60, 90])
        for response in self.responses:
            kernel = response.initial_kernel()
            if type(kernel) not in FAMILIES:
                raise ValueError("unsupported quadrature response family")
            if type(kernel) is DoubleGamma:
                bounds = response.parameter_bounds()

                def extreme(name, side):
                    return (
                        bounds[name][side]
                        if name in response.free_parameters
                        else kernel.parameters[name]
                    )

                if extreme("undershoot_shape", 0) * extreme("undershoot_scale", 0) <= extreme(
                    "peak_shape", 1
                ) * extreme("peak_scale", 1):
                    raise ValueError(
                        "DoubleGamma bounds must preserve peak/undershoot ordering throughout"
                    )
            lo, hi = response.support_envelope()
            shortest = length_scale if minimum_length_scale is None else minimum_length_scale
            if np.sqrt(3.0) * (hi - lo) / shortest > MAX_DECAY:
                raise ValueError("response support/GP timescale exceeds stable quadrature range")

    def metadata(self):
        return dict(
            method="finite_response_gauss_legendre",
            order_per_panel=self.order,
            normalization="quadrature_l2",
            latent_time_grid=False,
            error_bound=None,
            accuracy_requires_order_comparison=True,
        )

    def nodes(self, x, modality):
        _, jnp, jsp, _ = runtime()
        if modality == -1:
            return jnp.zeros(1), jnp.ones(1)
        response = self.responses[modality]
        kernel = response.initial_kernel()
        if type(kernel) is Identity:
            return jnp.zeros(1), jnp.ones(1)
        p = {
            name: x[self.indices["filter", self.names[modality], name]]
            if ("filter", self.names[modality], name) in self.indices
            else jnp.asarray(value)
            for name, value in kernel.parameters.items()
        }
        if type(kernel) is Gaussian:
            u, q = map(jnp.asarray, self.gaussian_rule)
            u, q = u * p["width"], q * p["width"]
            raw = jnp.exp(-0.5 * (u / p["width"]) ** 2)
        elif type(kernel) in (Gamma, DoubleGamma, DilatedDoubleGamma):
            if type(kernel) is DilatedDoubleGamma:
                p.update(
                    peak_shape=jnp.asarray(kernel.peak_shape),
                    undershoot_shape=jnp.asarray(kernel.undershoot_shape),
                    undershoot_scale=p["peak_scale"],
                )

            def component(prefix, u):
                a, s = p[prefix + "shape"], p[prefix + "scale"]
                return jnp.exp((a - 1) * jnp.log(u / s) - u / s - jsp.special.gammaln(a)) / s

            def tail(prefix):
                name = prefix + "shape"
                if ("filter", self.names[modality], name) in self.indices:
                    return gamma_tail()(p[name]) * p[prefix + "scale"]
                # A shape that is not learned is a constant of the model.
                return float(gamma.isf(_TAIL, float(getattr(kernel, name)))) * p[prefix + "scale"]

            if type(kernel) is Gamma:
                end = tail("")
            else:
                end = jnp.maximum(tail("peak_"), tail("undershoot_"))
            u, q = map(jnp.asarray, self.positive_rule)
            u, q = u * end, q * end
            raw = (
                component("", u)
                if type(kernel) is Gamma
                else component("peak_", u) - p["undershoot_ratio"] * component("undershoot_", u)
            )
        else:  # BatemanSCR; supported families were validated at construction.
            u, q = map(jnp.asarray, self.scr_rule)
            raw = _bateman.raw(u, p["rise"], p["decay"], jnp)
        coefficients = q * raw / jnp.sqrt(jnp.sum(q * raw**2))
        return u + p["lag"], coefficients

    def pair(self, delta, left, right, length_scale=None):
        jax, jnp, _, _ = runtime()
        u, wa = left
        v, wb = right
        flat = jnp.asarray(delta).reshape(-1)
        length = self.length if length_scale is None else length_scale

        # jaxlib 0.11's CPU fusion runtime puts intermediates of at most 64 KiB on
        # the 544 KiB stack of an XLA worker thread, several deep. Batch-by-node
        # float64 buffers just under that limit (32 x 256 nodes) overflow it and
        # kill the process, so keep every such buffer above the limit.
        sizes = [n for n in (len(u), len(v)) if n > 1]
        rows = 65536 // (8 * min(sizes)) + 1 if sizes else 1
        batch = max(32, rows)
        # lax.map evaluates a final partial batch on its own, and with fewer
        # rows than that its buffers fall back under the limit (14 x 576 nodes
        # is 63 KiB). Repeat the last difference until the partial batch is
        # large enough and drop the repeats.
        count = len(flat)
        if jax.default_backend() != "cpu":
            # The stack limit is the CPU's. A card runs batches one after
            # another, so give it as many separations as fit in 256 MiB.
            batch = rows = max(1, min(count, 2**28 // (8 * len(u))))
        if 0 < count % batch < rows:
            repeats = jnp.broadcast_to(flat[-1], (rows - count % batch,))
            flat = jnp.concatenate([flat, repeats])
        result = _pair_map(batch)(flat, u, wa, v, wb, length)[:count]
        return result.reshape(delta.shape)

    def covariance(self, x, times_a, modalities_a, times_b, modalities_b, *, length_scale=None):
        _, jnp, _, _ = runtime()
        a, b = jnp.asarray(times_a), jnp.asarray(times_b)
        ma, mb = np.asarray(modalities_a), np.asarray(modalities_b)
        static = isinstance(times_a, np.ndarray) and isinstance(times_b, np.ndarray)
        symmetric = static and np.array_equal(times_a, times_b) and np.array_equal(ma, mb)
        result = jnp.zeros((len(a), len(b)))
        nodes = {int(m): self.nodes(x, int(m)) for m in np.union1d(ma, mb)}
        for m in np.unique(ma):
            ia = np.flatnonzero(ma == m)
            for n in np.unique(mb):
                if symmetric and n < m:
                    continue
                ib = np.flatnonzero(mb == n)
                delta = a[ia, None] - b[ib][None, :]
                if static:
                    # Static native clocks: reuse exact differences, never bins.
                    differences = times_a[ia, None] - times_b[ib][None, :]
                    if symmetric and m == n:
                        # The same finite Gram block is even in the time difference.
                        differences = np.abs(differences)
                    unique, inverse = np.unique(differences, return_inverse=True)
                    values = self.pair(
                        jnp.asarray(unique), nodes[int(m)], nodes[int(n)], length_scale
                    )
                    block = values[inverse].reshape(delta.shape)
                else:
                    block = self.pair(delta, nodes[int(m)], nodes[int(n)], length_scale)
                result = result.at[np.ix_(ia, ib)].set(block)
                if symmetric and m != n:
                    result = result.at[np.ix_(ib, ia)].set(block.T)
        return result
