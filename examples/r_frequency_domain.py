"""Estimate a shared response in the frequency domain with R-MSRM, on synthetic data.

Two modalities share a latent signal. The slow one sees it through a Gaussian
response of width 3 s that lags the fast one by 2 s. ``estimate_responses``
recovers that width and lag relative to the fast modality, and its coupling
test says whether the two modalities share any timing relation at all. A second
dataset in which the modalities share nothing shows what the test returns then.

Run after installing multimodalsrm. Takes about half a minute.
"""

import numpy as np

from multimodalsrm import (
    Gaussian,
    Identity,
    MultimodalSRM,
    Response,
    TimeSeries,
    estimate_responses,
)

STEP = 0.1  # the latent is simulated on this finer clock, in seconds


def smooth_latent(rng, duration, factors, timescale=4.0, margin=40.0):
    """A smooth random signal per factor, with a correlation time of ``timescale``."""
    times = np.arange(-margin, duration + margin, STEP)
    keep = np.exp(-STEP / timescale)
    path = rng.normal(size=(len(times), factors))
    for _ in range(2):  # two passes make the path differentiable
        for i in range(1, len(times)):
            path[i] = keep * path[i - 1] + (1 - keep) * path[i]
    return times, (path - path.mean(0)) / path.std(0)


def respond(kernel, fine_times, path, times):
    """The latent seen through a response, sampled at ``times``."""
    if isinstance(kernel, Identity):
        return np.stack([np.interp(times, fine_times, column) for column in path.T], axis=1)
    lo, hi = kernel.support
    lags = np.arange(lo, hi + STEP, STEP)
    weights = kernel.evaluate(lags) * STEP
    source = times[:, None] - lags[None, :]
    return np.stack([np.interp(source, fine_times, column) @ weights for column in path.T], axis=1)


def simulate(seed, *, coupled, participants=8, duration=300.0, factors=2):
    """Each modality: (true response, features, share of variance that is shared)."""
    design = {"fast": (Identity(), 12, 0.4), "slow": (Gaussian(3.0, 2.0), 10, 0.6)}
    rng = np.random.default_rng(seed)
    fine_times, shared = smooth_latent(rng, duration, factors)
    times = np.arange(0.5, duration, 1.0)
    data = {}
    for modality, (kernel, features, share) in design.items():
        # Without coupling each modality follows a latent of its own.
        path = shared if coupled else smooth_latent(rng, duration, factors)[1]
        signal = respond(kernel, fine_times, path, times)
        for index in range(participants):
            mixed = signal @ rng.normal(size=(features, factors)).T
            values = np.sqrt(share) * mixed / mixed.std(0)
            values += np.sqrt(1 - share) * rng.normal(size=mixed.shape)
            data.setdefault(f"p{index}", {}).setdefault("run", {})[modality] = TimeSeries(
                values, times
            )
    return data


def main():
    responses = {
        # The reference: its response is held fixed and the other is read relative to it.
        "fast": Response(Identity(), estimate=False),
        "slow": Response(Gaussian(1.5, 0.0), bounds={"lag": (-10.0, 10.0), "width": (0.2, 15.0)}),
    }
    model = MultimodalSRM(features=2, latent_dt=1.0, responses=responses, random_state=0)
    for label, coupled in (("coupled", True), ("uncoupled", False)):
        data = simulate(1, coupled=coupled)
        result = estimate_responses(model, data, surrogates=39, random_state=0)
        kernel, test = result.kernels["slow"], result.coupling["slow"]
        print(
            f"{label}: width {kernel.width:.2f} s, lag {kernel.lag:.2f} s, "
            f"coupling test p = {test['p_value']:.3f} (z = {test['z']:.1f})"
        )
    print("True response: width 3.00 s, lag 2.00 s. Read the estimate only where p is small.")
    # To use the estimate, fit with the responses fixed at it.
    data = simulate(1, coupled=True)
    result = estimate_responses(model, data)
    fitted = model.set_params(responses=result.fixed_responses(responses)).fit(data)
    print("Fit at the estimated responses converged:", bool(fitted.converged_))


if __name__ == "__main__":
    main()
