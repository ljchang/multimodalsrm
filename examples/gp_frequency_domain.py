"""Estimate GP response timing in the frequency domain, on synthetic data.

Two modalities share a latent signal. The slow one sees it through a Gaussian
response of width 2.2 s that leads the fast one by 1.5 s. ``whittle_estimate``
reports the slow modality's peak delay and width relative to the fast one, with
standard errors. The block diagnostic checks the delay. The width is conditional.

Run after installing multimodalsrm[bayesian] with JAX_ENABLE_X64=true.
"""

import numpy as np

from multimodalsrm import Gaussian, Identity, Response, TimeSeries
from multimodalsrm.bayesian import BayesianPriors, Prior, whittle_estimate

STEP = 0.05  # the latent is simulated on this finer clock, in seconds
LENGTH_SCALE = 3.0


def matern_latent(rng, times, factors):
    """Exact draws of a Matern-3/2 process, the latent prior of GP-MSRM."""
    rate = np.sqrt(3.0) / LENGTH_SCALE
    decay = np.exp(-rate * STEP)
    transition = decay * np.array([[1 + rate * STEP, STEP], [-(rate**2) * STEP, 1 - rate * STEP]])
    stationary = np.diag([1.0, rate**2])
    noise = np.linalg.cholesky(stationary - transition @ stationary @ transition.T)
    state = rng.normal(size=(factors, 2)) * np.sqrt(np.diag(stationary))
    path = np.empty((len(times), factors))
    for i in range(len(times)):
        path[i] = state[:, 0]
        state = state @ transition.T + rng.normal(size=(factors, 2)) @ noise.T
    return path


def respond(kernel, fine_times, path, times):
    """The latent seen through a response, sampled at ``times``."""
    if isinstance(kernel, Identity):
        return np.stack([np.interp(times, fine_times, column) for column in path.T], axis=1)
    lo, hi = kernel.support
    lags = np.arange(lo, hi + STEP, STEP)
    weights = kernel.evaluate(lags) * STEP
    source = times[:, None] - lags[None, :]
    return np.stack([np.interp(source, fine_times, column) @ weights for column in path.T], axis=1)


def simulate(seed, participants=4, duration=600.0, factors=2):
    """Each modality: (true response, features, share of variance that is shared)."""
    design = {"fast": (Identity(), 5, 0.30), "slow": (Gaussian(2.2, -1.5), 4, 0.35)}
    rng = np.random.default_rng(seed)
    fine_times = np.arange(-40.0, duration + 40.0, STEP)
    latent = matern_latent(rng, fine_times, factors)
    times = np.arange(0.0, duration, 1.0)
    data = {}
    for modality, (kernel, features, share) in design.items():
        signal = respond(kernel, fine_times, latent, times)
        signal = signal / signal.std(0)
        for index in range(participants):
            loadings = rng.normal(size=(features, factors)) * np.sqrt(share / factors)
            noise = np.sqrt(1 - share) * rng.normal(size=(len(times), features))
            values = signal @ loadings.T + 0.3 * rng.normal(size=features) + noise
            data.setdefault(f"p{index}", {}).setdefault("run", {})[modality] = TimeSeries(
                values, times
            )
    return data


def main():
    responses = {
        # The reference: timing is reported relative to this modality.
        "fast": Response(Identity(), estimate=False),
        "slow": Response(
            Gaussian(1.65, 0.0), estimate=True, bounds={"width": (0.5, 6.0), "lag": (-8.0, 12.0)}
        ),
    }
    priors = BayesianPriors(
        noise=Prior.lognormal(np.log(0.5), 1.0),
        loading_sd=1.0,
        offset_sd=1.0,
        filters={"slow": {"width": Prior.lognormal(0.5, 1.0), "lag": Prior.normal(0.0, 5.0)}},
    )
    result = whittle_estimate(
        simulate(1),
        n_factors=2,
        responses=responses,
        priors=priors,
        length_scale=LENGTH_SCALE,
        noise="white",  # the simulated private noise is white
        coupling="blocks",
        random_state=0,
    )
    print(result.summary())
    delay, width = result.peak_delay["slow"], result.relative_width["slow"]
    # The Gaussian delay can be established. An asymmetric response would
    # be checked for compatible alignment and its peak would stay conditional.
    low, high = delay.interval(0.90)
    print(f"Peak delay {delay.value:.2f} s, 90% interval {low:.2f} to {high:.2f} (true -1.50)")
    print(f"Relative width {width.value:.2f} s (true 2.20), {width.status}")


if __name__ == "__main__":
    main()
