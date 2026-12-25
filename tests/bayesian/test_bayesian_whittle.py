"""Frequency-domain estimation of shared response timing for the GP model."""

import warnings
from unittest.mock import patch

import numpy as np
import pytest

from multimodalsrm import (
    BatemanSCR,
    Gamma,
    Gaussian,
    Identity,
    Response,
    TimeSeries,
    evaluate_coupling,
)
from multimodalsrm.bayesian import (
    BayesianPriors,
    Prior,
    WhittleEstimator,
    WhittleResult,
    whittle_estimate,
)
from multimodalsrm.bayesian.whittle import MISSING_NOTE, _matern32, _respond
from multimodalsrm.bayesian.whittle_likelihood import CoherentWhittle, tukey
from multimodalsrm.lags import peak_delay

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
jnp = jax.numpy

LENGTH_SCALE = 3.0
GAUSSIAN = {
    "width": ((0.5, 6.0), Prior.lognormal(0.5, 1.0), 1.65),
    "lag": ((-8.0, 12.0), Prior.normal(0.0, 5.0), 0.0),
}
GAMMA = {
    "shape": ((1.5, 14.0), Prior.lognormal(np.log(4.0), 0.7), 4.0),
    "scale": ((0.25, 4.0), Prior.lognormal(0.0, 0.7), 1.0),
}
BATEMAN = {
    "decay": ((1.0, 10.0), Prior.lognormal(np.log(3.0), 0.7), 3.0),
    "lag": ((-6.0, 8.0), Prior.normal(0.0, 5.0), 0.0),
}


def modality(kernel, features, shared, *, free=None, dt=1.0, start=0.0, coupled=True, offset=0.3):
    return dict(
        kernel=kernel,
        features=features,
        shared=shared,
        free=free or {},
        dt=dt,
        start=start,
        coupled=coupled,
        offset=offset,
    )


def simulate(modalities, seed, *, participants=4, duration=200.0, factors=2):
    """Time-domain data: a Matern-3/2 latent through each response plus white noise."""
    rng = np.random.default_rng(seed)
    grid = np.arange(-40.0, duration + 40.0, 0.05)
    latent = _matern32(rng, grid, LENGTH_SCALE, factors)
    signals = {}
    for name, m in modalities.items():
        source = latent if m["coupled"] else _matern32(rng, grid, LENGTH_SCALE, factors)
        times = m["start"] + np.arange(int((duration - m["start"]) / m["dt"] + 1e-9)) * m["dt"]
        signal = _respond(m["kernel"], source, grid, times)
        signals[name] = (times, signal / signal.std(axis=0))
    data = {}
    for s in range(participants):
        for name, m in modalities.items():
            times, signal = signals[name]
            loadings = rng.normal(size=(m["features"], factors)) * np.sqrt(m["shared"] / factors)
            noise = np.sqrt(1 - m["shared"]) * rng.normal(size=(len(times), m["features"]))
            values = signal @ loadings.T + m["offset"] * rng.normal(size=m["features"]) + noise
            data.setdefault(f"s{s}", {}).setdefault("run", {})[name] = TimeSeries(values, times)
    return data


def spec(modalities, factors=2):
    responses, filters = {}, {}
    for name, m in modalities.items():
        if not m["free"]:
            responses[name] = Response(m["kernel"], estimate=False)
            continue
        start = m["kernel"].with_parameters(**{q: s[2] for q, s in m["free"].items()})
        fixed = {q: v for q, v in m["kernel"].parameters.items() if q not in m["free"]}
        bounds = {q: s[0] for q, s in m["free"].items()}
        responses[name] = Response(start, estimate=True, fixed=fixed, bounds=bounds)
        filters[name] = {q: s[1] for q, s in m["free"].items()}
    priors = BayesianPriors(
        noise=Prior.lognormal(np.log(0.5), 1.0), loading_sd=1.0, offset_sd=1.0, filters=filters
    )
    return dict(n_factors=factors, responses=responses, priors=priors, length_scale=LENGTH_SCALE)


def drop(data, name, keep):
    """Remove one modality's samples where ``keep`` is false, for every participant."""
    out = {}
    for s, runs in data.items():
        out[s] = {"run": dict(runs["run"])}
        series = runs["run"][name]
        out[s]["run"][name] = TimeSeries(
            np.asarray(series.values)[keep], np.asarray(series.times)[keep]
        )
    return out


def gaussian_design(**changes):
    slow = modality(Gaussian(2.2, -1.5), 4, 0.35, free=GAUSSIAN, **changes)
    return dict(fast=modality(Identity(), 5, 0.30), slow=slow)


@pytest.fixture(scope="module")
def gaussian():
    design = gaussian_design()
    data = simulate(design, 11)
    estimator = WhittleEstimator(noise="white", **spec(design))._compile(data)
    return design, data, estimator, estimator.fit(data)


def test_tukey_window_has_unit_mean_square_and_tapers_both_ends():
    window = tukey(0.2, 200)
    assert np.mean(window**2) == pytest.approx(1.0)
    assert window[0] < 0.01 and window[-1] < 0.01
    assert np.allclose(window[20:180], window[100])
    assert np.allclose(tukey(0.0, 50), 1.0)


def test_expected_periodogram_is_the_transformed_time_domain_covariance():
    """Mixed rates, a start offset, missing samples and a taper cost no bias in the moments."""
    design = dict(
        fast=modality(Identity(), 2, 0.4),
        slow=modality(Gamma(4.0, 1.0, 0.0), 2, 0.5, free=GAMMA, dt=2.0, start=0.7),
    )
    data = simulate(design, 3, participants=2, duration=48.0)
    keep = np.ones(len(data["s0"]["run"]["slow"].times), bool)
    keep[[5, 6, 13]] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator = WhittleEstimator(noise="white", **spec(design))._compile(
            drop(data, "slow", keep)
        )
    problem, likelihood = estimator.problem, estimator.likelihood
    st = likelihood.struct["run"]
    x = jnp.asarray(problem.initial)
    quadrature = problem.response_quadrature
    modelled = np.asarray(likelihood.expected_periodogram(st, x))
    times, transforms = [], []
    for b in range(st.B):
        m = st.block_modality[b]
        n = st.n[m]
        times.append(st.starts[m] + np.arange(n) * st.steps[m])
        phases = np.exp(-2j * np.pi * np.outer(np.arange(st.N), np.arange(n)) / n)
        transforms.append(phases / np.sqrt(n) * st.g[st.members[b][0], :n][None, :])
    worst, full = 0.0, {}
    for a in range(st.B):
        for b in range(st.B):
            nodes = [quadrature.nodes(x, int(st.block_modality[i])) for i in (a, b)]
            delta = jnp.asarray(times[a][:, None] - times[b][None, :])
            covariance = np.asarray(quadrature.pair(delta, *nodes)).reshape(delta.shape)
            full[a, b] = transforms[a] @ covariance @ transforms[b].conj().T
            worst = max(worst, np.abs(np.diag(full[a, b]) - modelled[:, a, b]).max())
    # Inside an alias set, a fast and a slow coefficient covary as the full transform says.
    plain = CoherentWhittle(problem, "white", coherent=False)
    moments = np.asarray(plain._set_moments(st, x))
    kappa = (st.set_sgn * st.set_idx) % st.N
    compared = 0
    for s, e, f in zip(*np.nonzero(st.set_mask)):
        direct = full[st.set_blk[s, e], st.set_blk[s, f]][kappa[s, e], kappa[s, f]]
        worst = max(worst, abs(direct - moments[s, e, f]))
        compared += e != f
    assert compared == 48
    assert st.missing == 12 and st.R.tolist() == [1, 2]
    assert worst < 1e-10 * np.abs(modelled).max()


def test_coherent_projection_uses_the_blocks_taper_for_a_slow_latent():
    """The projection reproduces the exact fast power and fast-slow phase at each frequency.

    With an untapered latent reference the latent's low-frequency power leaked into
    neighbouring bins that the tapered blocks do not see. For a latent that is slow
    relative to the record the rank-one moments then lost up to a fifth of the fast
    power and gained 0.04 rad of cross-modal phase, and a fitted response absorbed
    both as an earlier delay.
    """
    design = dict(
        fast=modality(Identity(), 1, 0.4, dt=0.3),
        slow=modality(Gamma(4.0, 1.0, 0.0), 1, 0.4, free=GAMMA, dt=2.1),
    )
    data = simulate(design, 3, participants=2, duration=252.0, factors=1)
    config = spec(design, 1)
    config["length_scale"] = 10.0
    problem = WhittleEstimator(noise="white", **config)._compile(data).problem
    likelihood = CoherentWhittle(problem, "white")
    st = likelihood.struct["run"]
    x = jnp.asarray(problem.initial)

    def errors():
        projected = np.asarray(likelihood._set_moments(st, x))
        exact = np.asarray(likelihood.expected_periodogram(st, x))
        slow = int(np.argmax(st.R[st.block_modality]))
        power, phase = [], []
        for s in range(st.S):
            lower = np.flatnonzero(st.set_present[s] & (st.set_blk[s] == slow))
            upper = np.flatnonzero(st.set_present[s] & (st.set_blk[s] != slow))
            if not (len(lower) and len(upper)):
                continue
            e = int(lower[0])
            f = int(upper[np.argmin(np.abs(st.set_idx[s, upper] - st.set_idx[s, e]))])
            fast = st.set_blk[s, f]
            power.append(projected[s, f, f].real / exact[st.set_k[s, f, f], fast, fast].real - 1)
            phase.append(np.angle(projected[s, f, e] / exact[st.set_k[s, f, e], fast, slow]))
        return np.abs(power).max(), np.abs(phase).max()

    assert st.refinement == 1 and likelihood.taper == 0.2
    power, phase = errors()
    assert power < 1e-9 and phase < 1e-6
    # The rectangular reference that this replaced.
    flat = np.fft.fft(np.ones(st.N), n=2 * st.N)
    samples = st.n[st.block_modality].astype(float)
    st.r_latent = np.real(np.fft.ifft(st._transformed * np.conj(flat)[None, :], axis=1)) / np.sqrt(
        samples[:, None] * st.N
    )
    st.r_latent_own = np.real(np.fft.ifft(flat * np.conj(flat))) / st.N
    power, phase = errors()
    assert power > 0.15 and phase > 0.02


def moments(data, design, x=None, *, coherent=True, taper=0.0, width=None):
    problem = WhittleEstimator(noise="white", **spec(design))._compile(data).problem
    x = np.array(problem.initial)
    x[problem.indices["filter", "b", "lag"]] = 0.0
    if width is not None:
        x[problem.indices["filter", "b", "width"]] = width
    likelihood = CoherentWhittle(problem, "white", taper=taper, coherent=coherent)
    return np.asarray(likelihood._set_moments(likelihood.struct["run"], jnp.asarray(x)))


def test_coherent_moments_approach_the_full_ones_as_responses_become_impulses():
    """Nothing is incoherent when every response is an impulse and the record is whole."""
    design = dict(a=modality(Identity(), 2, 0.4), b=modality(Identity(), 2, 0.4))
    data = simulate(design, 4, participants=2, duration=40.0)
    bounds = {**GAUSSIAN, "width": ((0.01, 6.0), GAUSSIAN["width"][1], 1.65)}
    free = dict(a=design["a"], b=modality(Gaussian(1.0, 0.0), 2, 0.4, free=bounds))
    gap = {}
    for width in (0.01, 1.65):
        full = moments(data, free, coherent=False, width=width)
        gap[width] = np.abs(moments(data, free, width=width) - full).max() / np.abs(full).max()
    assert gap[0.01] < 1e-4
    # A wider response leaves an incoherent part, so the comparison can fail.
    assert gap[1.65] > 20 * gap[0.01]


@pytest.mark.parametrize("shift", [1000.25, 1.0e6])
def test_likelihood_does_not_depend_on_the_clock_origin(shift):
    design = dict(
        a=modality(Identity(), 2, 0.4),
        b=modality(Gaussian(2.0, 1.0), 2, 0.4, free=GAUSSIAN, start=0.5),
    )
    data = simulate(design, 5, participants=2, duration=60.0)
    moved = {
        s: {"run": {m: TimeSeries(ts.values, ts.times + shift) for m, ts in runs["run"].items()}}
        for s, runs in data.items()
    }
    reference = moments(data, design, taper=0.2)
    assert np.abs(reference).max() > 1.0
    assert np.allclose(moments(moved, design, taper=0.2), reference, rtol=1e-9, atol=1e-9)


def test_relative_width_error_is_undefined_where_the_spreads_are_equal():
    design = dict(
        a=modality(Gaussian(2.0, 0.0), 2, 0.4),
        b=modality(Gaussian(2.0, 1.0), 2, 0.4, free=GAUSSIAN),
    )
    estimator = WhittleEstimator(noise="white", **spec(design))._compile(
        simulate(design, 6, participants=2, duration=40.0)
    )
    problem = estimator.problem
    x = np.array(problem.initial)
    covariance = 0.01 * np.eye(len(estimator.free))
    x[problem.indices["filter", "b", "width"]] = 2.0
    values, errors, indistinct = estimator._derived(x, covariance)
    assert abs(values[1]) < 1e-6 and np.isnan(errors[1]) and indistinct == ["b"]
    x[problem.indices["filter", "b", "width"]] = 4.0
    values, errors, indistinct = estimator._derived(x, covariance)
    # d(width_rel)/d(width) = width / width_rel, so the error is 0.1 * 4 / sqrt(12).
    assert values[1] == pytest.approx(np.sqrt(12.0))
    assert errors[1] == pytest.approx(0.4 / np.sqrt(12.0), rel=1e-6) and indistinct == []
    assert estimator._rotations(np.zeros(len(problem.initial))) is None


def test_estimate_recovers_the_generating_timing(gaussian):
    design, _, estimator, result = gaussian
    assert isinstance(result, WhittleResult)
    assert result.reference == "fast" and estimator.estimated == ["slow"]
    assert result.nonfinite == 0 and not result.at_bounds and not result.notes
    assert result.hessian == dict(method="autodiff", dropped=0, negative=0)
    delay, width = result.peak_delay["slow"], result.relative_width["slow"]
    assert abs(delay.value + 1.5) < 4 * delay.se < 0.6
    assert abs(width.value - 2.2) < 4 * width.se < 1.0
    assert result.kernels["slow"].lag == pytest.approx(result.parameters["slow", "lag"][0])
    assert isinstance(result.kernels["fast"], Identity)
    assert result.loadings.shape == (len(result.keys), 2)
    assert (
        set(result.scan) == {("slow", "lag")} and min(result.scan["slow", "lag"]["objective"]) >= 0
    )
    assert "peak delay" in result.summary()


def test_estimate_agrees_with_the_exact_map(gaussian):
    design, _, estimator, result = gaussian
    exact = estimator.exact_map(result)
    other = estimator.fit(simulate(design, 2))
    with pytest.raises(ValueError, match="pass the data"):
        estimator.exact_map(result)
    assert estimator.exact_map(other)["objective"] != exact["objective"]
    assert exact["nonfinite"] == 0
    for (m, q), (value, se) in result.parameters.items():
        assert abs(value - getattr(exact["kernels"][m], q)) < 1.5 * se


def test_estimate_is_deterministic_and_untested_timing_is_not_established(gaussian):
    design, data, estimator, result = gaussian
    again = estimator.fit(data)
    fresh = whittle_estimate(data, noise="white", **spec(design))
    assert again.objective == result.objective == fresh.objective
    assert np.array_equal(again.x, result.x) and np.array_equal(fresh.x, result.x)
    timing = result.peak_delay["slow"]
    assert timing.status == "untested" and not timing.established
    assert "conditional on coupling" in str(timing)
    low, high = timing.interval(0.90)
    assert high - low == pytest.approx(2 * 1.6448536 * timing.se)


def test_whittle_blocks_use_stored_data_once_even_with_bootstrap():
    design = gaussian_design()
    data = simulate(design, 1, duration=600)
    with patch("multimodalsrm.coupling.evaluate_coupling", wraps=evaluate_coupling) as check:
        result = whittle_estimate(
            data, noise="white", coupling="blocks", bootstrap=2, **spec(design)
        )
    check.assert_called_once()
    assert result.coupling_results == {"slow": evaluate_coupling(data, "fast", "slow", rank=2)}
    assert not result.coupling and result.bootstrap["used"] == 2
    assert result.peak_delay["slow"].established
    assert result.relative_width["slow"].status == "conditional on coupling"
    assert not result.relative_width["slow"].established
    summary = result.summary()
    assert "blocks p =" in summary and "established" in summary
    assert "does not establish widths" in summary


def test_whittle_blocks_use_replacement_observations(gaussian):
    design, _, estimator, _ = gaussian
    data = simulate(design, 5)
    plain = estimator.fit(data, uncertainty="none")
    result = estimator.fit(data, coupling="blocks", uncertainty="none")
    assert np.array_equal(plain.x, result.x)
    assert not plain.coupling_results
    assert result.coupling_results == {"slow": evaluate_coupling(data, "fast", "slow", rank=2)}
    assert not result.peak_delay["slow"].established  # too short for a delay interval


def test_too_few_surrogates_cannot_establish_a_lag(gaussian):
    _, data, estimator, _ = gaussian
    result = estimator.fit(data, surrogates=3, random_state=0)
    test = result.coupling["slow"]
    assert test["p"] == pytest.approx(0.25) and test["surrogates"] == 3
    assert test["z"] < -5 and len(test["lags"]) == 3
    assert result.peak_delay["slow"].status.startswith("not established")


def test_coupling_test_establishes_coupled_timing():
    design = gaussian_design()
    data = simulate(design, 12, participants=3, duration=160.0)
    result = whittle_estimate(data, noise="white", surrogates=19, **spec(design))
    assert result.coupling["slow"]["p"] == pytest.approx(0.05)
    assert result.peak_delay["slow"].established and result.relative_width["slow"].established
    assert "SE" in str(result.peak_delay["slow"])


def test_surrogates_keep_the_fitted_mean_under_a_mask():
    """Scrambling the mean of masked series made every surrogate fit worse than the data.

    With large offsets and a missing block the mean is spread over all
    frequencies. Uncoupled data must then sit inside its surrogates' range.
    """
    design = gaussian_design(coupled=False, offset=20.0)
    data = simulate(design, 13, participants=3, duration=160.0)
    keep = np.ones(160, bool)
    keep[60:100] = False
    priors = spec(design)
    priors["priors"] = BayesianPriors(
        noise=Prior.lognormal(np.log(0.5), 1.0),
        loading_sd=1.0,
        offset_sd=30.0,
        filters=priors["priors"].filters,
    )
    with pytest.warns(UserWarning, match="samples are missing"):
        result = whittle_estimate(drop(data, "slow", keep), noise="white", surrogates=5, **priors)
    test = result.coupling["slow"]
    assert test["z"] > -3
    assert MISSING_NOTE in result.notes


def generating_latent(seed, times, *, factors=2, duration=200.0):
    """The latent that ``simulate`` drew first for this seed, at ``times``."""
    grid = np.arange(-40.0, duration + 40.0, 0.05)
    latent = _matern32(np.random.default_rng(seed), grid, LENGTH_SCALE, factors)
    return np.column_stack([np.interp(times, grid, latent[:, k]) for k in range(factors)])


def agreement(estimate, truth, inner=slice(12, -12)):
    """Correlation per factor after the one rotation the latent space is free up to."""
    a, b = estimate[inner], truth[inner]
    u, _, vt = np.linalg.svd(a.T @ b)
    rotated = a @ (u @ vt)
    return np.array([np.corrcoef(rotated[:, k], b[:, k])[0, 1] for k in range(a.shape[1])])


def test_infer_latent_recovers_the_generating_latent(gaussian):
    design, data, estimator, result = gaussian
    group = estimator.infer_latent(result, data)["run"]
    truth = generating_latent(11, group.times)
    assert group.values.shape == truth.shape and group.valid.all()
    assert agreement(group.values, truth).min() > 0.85
    assert np.all(group.std > 0) and np.all(group.std < 1) and np.ptp(group.std, axis=0).max() == 0
    assert group.metadata["conditioned_on"]["participants"] == list(data)
    # the same reconstruction at explicit times, between samples and outside the run
    again = estimator.infer_latent(result, data, times=group.times)["run"]
    assert np.allclose(again.values, group.values, atol=1e-9)
    between = estimator.infer_latent(result, data, times={"run": group.times[:-1] + 0.5})["run"]
    assert agreement(between.values, generating_latent(11, between.times)).min() > 0.85
    outside = estimator.infer_latent(result, data, times=[-5.0, 10.0, 1e4])["run"]
    assert outside.valid.tolist() == [False, True, False]
    assert np.isnan(outside.values[0]).all() and np.isfinite(outside.values[1]).all()


def test_infer_latent_per_participant_and_without_shrinkage(gaussian):
    design, data, estimator, result = gaussian
    group = estimator.infer_latent(result, data)["run"]
    each = estimator.infer_latent(result, data, participants="each")
    raw = estimator.infer_latent(result, data, participants="each", shrink=False)
    assert list(each) == list(data) and all(list(runs) == ["run"] for runs in each.values())
    truth = generating_latent(11, group.times)

    def spread(series):
        return series.values[12:-12].std(axis=0)

    for s in data:
        own, unshrunk = each[s]["run"], raw[s]["run"]
        assert own.metadata["conditioned_on"]["participants"] == [s]
        # one participant says less than four: a noisier, more strongly shrunk latent in the same space
        assert np.all(spread(own) < spread(group)) and np.all(own.std > group.std)
        assert np.all(spread(unshrunk) > spread(own)) and not unshrunk.metadata["shrink"]
        assert unshrunk.metadata["undetermined_frequencies"] == 0
    rotation = np.linalg.svd(group.values[12:-12].T @ truth[12:-12])
    rotation = rotation[0] @ rotation[2]
    own = np.mean([each[s]["run"].values for s in data], axis=0)
    for k in range(2):
        assert np.corrcoef((own @ rotation)[12:-12, k], truth[12:-12, k])[0, 1] > 0.75
    # the group latent is not the mean of the separately shrunk participant latents
    assert np.all(spread(type(group)(own, group.times, group.valid, std=group.std)) < spread(group))
    subset = estimator.infer_latent(result, data, participants=list(data)[:2])["run"]
    assert np.all(spread(subset) < spread(group)) and np.all(subset.std > group.std)
    fast = estimator.infer_latent(result, data, modalities=["fast"])["run"]
    assert fast.metadata["conditioned_on"]["modalities"] == ["fast"]
    assert agreement(fast.values, truth).min() > 0.6


def test_infer_latent_with_mixed_sampling_rates():
    design = dict(
        fast=modality(Identity(), 5, 0.35),
        slow=modality(Gaussian(2.2, 1.0), 4, 0.40, free=GAUSSIAN, dt=2.0),
    )
    data = simulate(design, 21, participants=5, duration=240.0)
    estimator = WhittleEstimator(noise="white", **spec(design))._compile(data)
    result = estimator.fit(data)
    latent = estimator.infer_latent(result)["run"]
    assert np.allclose(np.diff(latent.times), 1.0) and len(latent.times) == 240
    assert (
        agreement(latent.values, generating_latent(21, latent.times, duration=240.0)).min() > 0.85
    )
    slow = estimator.infer_latent(result, modalities=["slow"])["run"]
    assert np.isfinite(slow.values).all()
    assert agreement(slow.values, generating_latent(21, slow.times, duration=240.0)).min() > 0.5


def test_infer_latent_arguments_are_validated(gaussian):
    design, data, estimator, result = gaussian
    with pytest.raises(ValueError, match="participants must be"):
        estimator.infer_latent(result, data, participants="some")
    with pytest.raises(ValueError, match="not in the fitted data"):
        estimator.infer_latent(result, data, participants=["nobody"])
    with pytest.raises(ValueError, match="modalities must be among"):
        estimator.infer_latent(result, data, modalities=["absent"])
    estimator.fit(simulate(design, 3))
    with pytest.raises(ValueError, match="pass the data"):
        estimator.infer_latent(result)


def test_one_feature_modality_with_two_factors():
    design = dict(
        fast=modality(Identity(), 5, 0.30),
        scr=modality(BatemanSCR(0.7, 4.0, 1.5), 1, 0.40, free=BATEMAN),
    )
    data = simulate(design, 14, participants=5, duration=240.0)
    result = whittle_estimate(data, noise="white", **spec(design))
    delay = result.peak_delay["scr"]
    truth = peak_delay(design["scr"]["kernel"])
    assert result.nonfinite == 0 and np.isfinite(delay.se) and delay.se > 0
    assert abs(delay.value - truth) < 4 * delay.se


def test_gamma_tail_derivatives_match_finite_differences():
    import jax
    from scipy.stats import gamma

    from multimodalsrm.bayesian.response_quadrature import gamma_tail

    tail = gamma_tail()
    for shape in (1.1, 2.0, 5.0, 11.1, 40.0):
        h = 1e-3 * shape
        q = [gamma.isf(1e-8, shape + i * h) for i in (-2, -1, 0, 1, 2)]
        first = (q[0] - 8 * q[1] + 8 * q[3] - q[4]) / (12 * h)
        second = (-q[0] + 16 * q[1] - 30 * q[2] + 16 * q[3] - q[4]) / (12 * h**2)
        assert float(tail(shape)) == pytest.approx(q[2], rel=1e-9)
        assert float(jax.grad(tail)(shape)) == pytest.approx(first, rel=1e-6)
        assert float(jax.grad(jax.grad(tail))(shape)) == pytest.approx(second, rel=1e-2)


def test_gamma_tail_runs_without_a_loop():
    """A loop here ran at every evaluation, 0.3 s each on a graphics card."""
    import jax
    from scipy.stats import gamma

    from multimodalsrm.bayesian.response_quadrature import gamma_tail

    shapes = np.r_[np.linspace(1.0, 3.0, 9), 5.0, 11.1, 40.0, 300.0, 2000.0]
    actual = [float(gamma_tail()(a)) for a in shapes]
    np.testing.assert_allclose(actual, gamma.isf(1e-8, shapes), rtol=1e-12)
    design = dict(
        fast=modality(Identity(), 2, 0.30),
        slow=modality(Gamma(4.0, 1.0, 0.0), 2, 0.40, free=GAMMA, dt=2.0),
    )
    data = simulate(design, 1, participants=2, duration=40.0)
    lik = WhittleEstimator(noise="white", **spec(design))._compile(data).likelihood
    program = str(
        jax.make_jaxpr(lambda x: [lik.rq.nodes(x, m) for m in range(lik.M)])(
            jnp.asarray(lik.problem.initial)
        )
    )
    assert "while" not in program and "scan" not in program


def test_mixed_rate_gamma_with_coloured_noise_model_and_bootstrap():
    design = dict(
        fast=modality(Identity(), 5, 0.30),
        bold=modality(Gamma(5.0, 1.1, 0.0), 4, 0.40, free=GAMMA, dt=2.0, start=0.7),
    )
    data = simulate(design, 15, participants=4, duration=240.0)
    result = whittle_estimate(data, noise="diag_ou", bootstrap=3, **spec(design))
    assert result.hessian["method"] == "autodiff" and result.hessian["negative"] == 0
    delay = result.peak_delay["bold"]
    assert abs(delay.value - 4.4) < 4 * delay.se
    assert set(result.noise["bold"]) == {"white_variance", "ou_variance", "ou_length_scale"}
    assert result.bootstrap["replicates"] == 3 and result.bootstrap["nonfinite"] == 0
    assert delay.se_bootstrap > 0 and set(result.bootstrap["se"]) == set(result.parameters)
    low, high = delay.interval()
    assert high - low == pytest.approx(2 * 1.6448536 * delay.se_bootstrap)


def test_bootstrap_replicates_keep_masked_samples():
    design = gaussian_design()
    data = simulate(design, 3, participants=3, duration=80.0)
    series = data["s0"]["run"]["fast"]
    mask = np.ones(series.values.shape, bool)
    mask[10:20, 1] = False  # one feature missing for a stretch
    mask[40:45, :] = False  # every feature missing for a stretch
    mask[:3, :] = False  # and at the start of the run
    data["s0"]["run"]["fast"] = TimeSeries(series.values, series.times, mask)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator = WhittleEstimator(noise="white", **spec(design))._compile(data)
        result = estimator.fit(data, bootstrap=2)
    replicate = estimator.simulate(result.x, np.random.default_rng(0))
    assert np.array_equal(replicate["s0"]["run"]["fast"].mask, mask)
    assert replicate["s0"]["run"]["fast"].values.shape == series.values.shape
    assert result.bootstrap["used"] == 2 and result.peak_delay["slow"].se_bootstrap > 0


def test_hessian_in_blocks_equals_the_hessian_in_one_piece(gaussian, monkeypatch):
    import multimodalsrm.bayesian.whittle_likelihood as module

    _, _, estimator, result = gaussian
    likelihood = estimator.likelihood
    whole = np.asarray(
        jax.hessian(likelihood.objective_physical)(jnp.asarray(result.x), likelihood.data)
    )
    # A block size that does not divide the number of parameters exercises the padding.
    monkeypatch.setattr(module, "HESSIAN_CHUNK", 7)
    assert len(result.x) % 7
    blocks = likelihood.hessian(result.x, likelihood.data)
    assert np.allclose(blocks, whole, rtol=1e-9, atol=1e-9 * np.abs(whole).max())


def test_cholesky_covariance_and_errors_match_eigen_solution(gaussian, monkeypatch):
    from multimodalsrm.bayesian import whittle

    _, _, estimator, result = gaussian
    x, data = result.x, estimator.likelihood.data
    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, "eigh", lambda H: pytest.fail("unexpected eigen fallback"))
        cov, info = estimator._covariance(x, data)
    monkeypatch.setattr(whittle, "_cholesky_covariance", lambda H, indices, rtol: None)
    reference, expected = estimator._covariance(x, data)
    assert info == expected == result.hessian
    np.testing.assert_allclose(cov, reference, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(np.sqrt(cov.diagonal()), np.sqrt(reference.diagonal()), rtol=1e-10)
    np.testing.assert_allclose(
        estimator._derived(x, cov)[1], estimator._derived(x, reference)[1], rtol=1e-10
    )


@pytest.mark.parametrize(
    "smallest,dropped,negative",
    [(2.02e-9, 0, 0), (1.98e-9, 1, 0), (0.0, 1, 0), (-0.1, 1, 1)],
)
def test_covariance_uses_eigen_cutoff_and_counts(
    gaussian, monkeypatch, smallest, dropped, negative
):
    from multimodalsrm.bayesian import whittle

    _, _, estimator, result = gaussian
    H = np.eye(len(result.x))
    first, second = estimator.free.values()
    # A pair with eigenvalues smallest and 2 - smallest, against a cutoff of
    # 1e-9 of the largest. One small scale alone must not count as singular.
    other = next(i for i in range(len(H)) if i not in (first, second))
    H[first, other] = H[other, first] = 1 - smallest
    H[second, second] = 1e-10
    monkeypatch.setattr(estimator, "_hessian", lambda v, d: (H, "autodiff"))
    monkeypatch.setattr(estimator, "_rotations", lambda v: None)
    monkeypatch.setattr(whittle, "cho_solve", lambda *a, **kw: pytest.fail("expected eigen path"))
    cov, info = estimator._covariance(result.x, None)
    assert info == dict(method="autodiff", dropped=dropped, negative=negative)
    kept = 0.5 / (2 - smallest) + (0.0 if dropped else 0.5 / smallest)
    np.testing.assert_allclose(cov, np.diag([kept, 1e10]), rtol=1e-6)


def test_worker_processes_reproduce_the_serial_surrogates_and_bootstrap():
    design = gaussian_design()
    data = simulate(design, 3, participants=3, duration=80.0)
    estimator = WhittleEstimator(noise="white", **spec(design))._compile(data)
    serial = estimator.fit(data, surrogates=3, bootstrap=3)
    parallel = estimator.fit(data, surrogates=3, bootstrap=3, n_jobs=2)
    assert serial.coupling["slow"]["objectives"] == parallel.coupling["slow"]["objectives"]
    assert serial.coupling["slow"]["lags"] == parallel.coupling["slow"]["lags"]
    assert serial.bootstrap["se"] == parallel.bootstrap["se"]
    assert serial.peak_delay["slow"].se_bootstrap == parallel.peak_delay["slow"].se_bootstrap
    with pytest.raises(ValueError, match="n_jobs"):
        estimator.fit(data, surrogates=3, n_jobs=0)


def test_fit_reuses_one_layout_and_compiles_again_for_another():
    design = gaussian_design()
    data = simulate(design, 11, participants=2, duration=120.0)
    estimator = WhittleEstimator(noise="white", **spec(design))
    assert estimator.problem is None
    first = estimator.fit(data, uncertainty="none")
    compiled = estimator.likelihood
    again = simulate(design, 12, participants=2, duration=120.0)
    assert estimator.fit(again, uncertainty="none").objective != first.objective
    assert estimator.likelihood is compiled
    # Values edited in place are new observations, not the compiled ones.
    series = data["s0"]["run"]["slow"]
    data["s0"]["run"]["slow"] = TimeSeries(series.values[::-1].copy(), series.times)
    assert estimator.fit(data, uncertainty="none").objective != first.objective
    assert estimator.likelihood is compiled
    shorter = simulate(design, 11, participants=2, duration=90.0)
    result = estimator.fit(shorter, uncertainty="none")
    assert estimator.likelihood is not compiled
    fresh = whittle_estimate(shorter, noise="white", uncertainty="none", **spec(design))
    assert result.objective == fresh.objective
    with pytest.raises(ValueError, match="data is required"):
        estimator.fit(None)


def test_irregular_sample_times_are_rejected():
    design = gaussian_design()
    data = simulate(design, 16, participants=2, duration=60.0)
    series = data["s0"]["run"]["slow"]
    times = np.asarray(series.times).copy()
    times[7] += 0.3
    data["s0"]["run"]["slow"] = TimeSeries(np.asarray(series.values), times)
    with pytest.raises(ValueError, match="regular grid"):
        WhittleEstimator(**spec(design))._compile(data)


def test_sampling_intervals_must_be_nested():
    design = dict(
        fast=modality(Identity(), 2, 0.4, dt=2.0),
        slow=modality(Gaussian(2.0, 1.0), 2, 0.4, free=GAUSSIAN, dt=3.0),
    )
    data = simulate(design, 17, participants=2, duration=60.0)
    with pytest.raises(ValueError, match="whole multiple of every other interval"):
        WhittleEstimator(**spec(design))._compile(data)


def test_grid_checks_do_not_loosen_with_large_timestamps():
    design = gaussian_design()

    def shifted(data, origin, name=None, by=0.0, sample=None):
        out = {}
        for s, runs in data.items():
            out[s] = {"run": {}}
            for m, series in runs["run"].items():
                times = np.asarray(series.times) + origin
                if m == name and sample is None:
                    times = times + by
                elif m == name and s == "s0":
                    times[sample] += by
                out[s]["run"][m] = TimeSeries(np.asarray(series.values), times)
        return out

    data = simulate(design, 18, participants=2, duration=60.0)
    with pytest.raises(ValueError, match="regular grid"):
        WhittleEstimator(**spec(design))._compile(shifted(data, 1e9, "slow", 0.3, sample=7))
    from multimodalsrm.bayesian.whittle import _signature

    # A shift of one modality is a different layout even at large timestamps.
    assert _signature(shifted(data, 1e9))[0] != _signature(shifted(data, 1e9, "slow", 100.0))[0]
    assert _signature(shifted(data, 1e9))[0] == _signature(shifted(data, 1e9))[0]


def test_noise_length_scale_bounds_do_not_depend_on_run_order():
    design = gaussian_design()
    short = simulate(design, 19, participants=2, duration=60.0)
    long = simulate(design, 20, participants=2, duration=120.0)
    bounds = []
    for order in (("a", "b"), ("b", "a")):
        runs = dict(a=short, b=long)
        data = {s: {name: runs[name][s]["run"] for name in order} for s in short}
        likelihood = WhittleEstimator(**spec(design))._compile(data).likelihood
        bounds.append((likelihood.ell_lo, likelihood.ell_hi))
    assert np.array_equal(bounds[0][0], bounds[1][0])
    assert np.allclose(np.exp(bounds[0][1]), 60.0) and np.allclose(np.exp(bounds[1][1]), 60.0)


def test_a_run_without_a_modality_is_rejected_with_a_clear_message():
    design = gaussian_design()
    data = simulate(design, 21, participants=2, duration=60.0)
    for s in data:
        data[s]["other"] = {"fast": data[s]["run"]["fast"]}
    with pytest.raises(ValueError, match="runs that lack a modality are not supported"):
        WhittleEstimator(**spec(design))._compile(data)


def test_timing_needs_an_estimated_reference_to_pass_its_own_test():
    design = dict(
        fast=modality(Gaussian(1.0, 0.0), 4, 0.35, free=GAUSSIAN),
        slow=modality(Gaussian(2.2, -1.5), 4, 0.35, free=GAUSSIAN),
    )
    data = simulate(design, 22, participants=3, duration=120.0)
    estimator = WhittleEstimator(noise="white", reference="fast", **spec(design))._compile(data)
    checked = estimator.fit(data, coupling="blocks", uncertainty="none")
    assert set(checked.coupling_results) == {"slow"}
    assert checked.coupling_results["slow"].reference == "fast"
    assert checked.peak_delay["fast"].status == "unavailable (reference relative to itself)"
    assert checked.peak_delay["slow"].status.startswith("unavailable (")
    with patch.object(estimator, "_bounds", return_value=(["fast.width=0.5"], {"fast"})):
        bounded = estimator.fit(data, coupling="blocks", uncertainty="none")
    assert bounded.peak_delay["slow"].status == bounded.relative_width["slow"].status == "at bound"
    passed = estimator.fit(data, surrogates=2, alpha=0.5)
    assert [t["p"] for t in passed.coupling.values()] == pytest.approx([1 / 3, 1 / 3])
    assert passed.peak_delay["slow"].established and passed.peak_delay["fast"].value == 0.0
    original = estimator._surrogate

    def reference_looks_uncoupled(lik, d, modality, rng, offsets):
        # Hand back the data itself for the reference, so its surrogates fit as well as the data.
        return d if modality == "fast" else original(lik, d, modality, rng, offsets)

    estimator._surrogate = reference_looks_uncoupled
    failed = estimator.fit(data, surrogates=2, alpha=0.5)
    assert failed.coupling["fast"]["p"] == 1.0
    assert failed.coupling["slow"]["p"] == pytest.approx(1 / 3)
    assert failed.peak_delay["slow"].status == "not established (fast coupling test p = 1.00)"


def test_arguments_are_validated(gaussian):
    design, data, estimator, _ = gaussian
    with pytest.raises(ValueError, match="noise must be one of"):
        WhittleEstimator(noise="lowrank", **spec(design))._compile(data)
    with pytest.raises(ValueError, match="reference must name a modality"):
        WhittleEstimator(reference="absent", **spec(design))._compile(data)
    fixed = dict(design, slow=modality(Gaussian(2.2, -1.5), 4, 0.35))
    with pytest.raises(ValueError, match="no response has free parameters"):
        WhittleEstimator(**spec(fixed))._compile(data)
    for arguments in (dict(surrogates=-1), dict(bootstrap=1.5), dict(surrogates=True)):
        with pytest.raises(ValueError, match="non-negative integer"):
            estimator.fit(data, **arguments)
    for arguments in (dict(surrogates=1), dict(bootstrap=1)):
        with pytest.raises(ValueError, match="must be 0 or at least 2"):
            estimator.fit(data, **arguments)
    with pytest.raises(ValueError, match="alpha"):
        estimator.fit(data, alpha=1.0)
    with pytest.raises(ValueError, match="cannot be requested together"):
        estimator.fit(data, coupling="blocks", surrogates=19)
    with pytest.raises(ValueError, match="coupling must be"):
        estimator.fit(data, coupling="other")


def test_search_endpoints_say_how_they_ended(gaussian, monkeypatch):
    from multimodalsrm.bayesian import whittle

    _, data, estimator, result = gaussian
    assert result.search["stop"] in ("converged", "line search") and result.search["settled"]
    assert result.search["gradient"] < 1e-3
    exact = estimator.exact_map(result, data)
    assert exact["settled"] and np.isfinite(exact["gradient"])

    def bowl(u):
        return float(u @ u), 2 * u

    done = whittle._minimize(bowl, np.ones(3))
    assert done["stop"] == "converged" and done["settled"] and not done["failed"]
    monkeypatch.setitem(whittle.OPTIMIZER, "maxiter", 1)
    steep = whittle._minimize(
        lambda u: (float(1e4 * u @ u + np.sum(u**4)), 2e4 * u + 4 * u**3), np.ones(3)
    )
    assert steep["stop"] == "budget" and not steep["settled"] and not steep["failed"]
    rejected = whittle._minimize(lambda u: (np.nan, u), np.ones(3))
    assert rejected["failed"] and rejected["stop"] == "non-finite" and not rejected["settled"]
    # A sign reversal reached log(anchor) = -11932 and a spuriously low,
    # finite objective. Reject the step before evaluating outside support.
    underflow = whittle._minimize(bowl, np.array([0.0, -11932.0]), anchor=1)
    assert underflow["failed"] and underflow["nonfinite"] == 1
    assert whittle._better(done, rejected) and not whittle._better(rejected, done)
    # A line search that gives up at a stationary point is still settled; elsewhere it is not.
    assert whittle._ended(None, 5.0, 1e-9, "line search", 1, 0)["settled"]
    assert not whittle._ended(None, 5.0, 1.0, "line search", 1, 0)["settled"]
    assert whittle._ended(None, 5.0, np.nan, "converged", 1, 0)["failed"]


@pytest.mark.parametrize("seed, upper", [(0, 3399.6), (3, 3389.0)])
def test_anchor_restart_recovers_the_one_factor_orientation(seed, upper):
    # Both releases used to sacrifice the positive loading. Only seed 3 lost its SE.
    design = gaussian_design()
    data = simulate(design, seed, participants=3, duration=100.0, factors=1)
    estimator = WhittleEstimator(noise="white", scan_step=7.0, **spec(design, factors=1))._compile(
        data
    )
    result = estimator.fit(data, random_state=seed)
    anchor = result.keys.index(estimator.problem.anchor)
    assert result.objective < upper
    assert result.loadings[anchor, 0] > 0.01
    assert result.search["settled"] and not result.at_bounds
    assert not result.hessian["negative"] and np.isfinite(result.peak_delay["slow"].se)


def test_anchor_restart_cannot_hide_a_remaining_boundary(monkeypatch):
    from multimodalsrm.bayesian.whittle import _ended

    design = gaussian_design()
    data = simulate(design, 3, participants=3, duration=100.0, factors=1)
    data = dict(reversed(data.items()))  # The sign anchor need not be the first loading.
    estimator = WhittleEstimator(scan_step=7.0, **spec(design, factors=1))._compile(data)
    p = estimator.problem
    anchor = p.indices["loading", *p.anchor]
    calls = []

    def solve(lik, d, u0, pin=None):
        if pin is not None:
            return _ended(u0, 10.0, 0.0, "converged", 1, 0)
        calls.append(lik.physical(u0))
        if len(calls) == 1:
            # A collapsed loading with a tiny transformed gradient.
            u = u0.copy()
            u[anchor] = np.log(1e-10)
            return _ended(u, 5.0, 0.0, "converged", 1, 0)
        # Neither a failed retry nor a worse interior fit should win.
        gradient = np.nan if len(calls) == 2 else 0.0
        return _ended(u0, 6.0, gradient, "converged", 1, 0)

    monkeypatch.setattr(estimator, "_solve", solve)
    result = estimator.fit(data, uncertainty="none")
    assert result.objective == 5.0 and result.search["anchor_restarts"] == 2
    nk = estimator.likelihood.nk
    other = np.arange(nk) != anchor
    assert len(calls) == 3 + result.search["relative_restarts"]
    first, flipped, reset = (x[:nk] for x in calls[:3])
    np.testing.assert_allclose(flipped[other], -first[other])
    np.testing.assert_allclose(reset, first)
    assert not result.search["settled"] and result.search["stop"] == "converged"
    assert result.peak_delay["slow"].status == "not converged"
    assert any("sign anchor" in hit for hit in result.at_bounds)
    assert "near zero" in result.summary()


def test_relative_sign_release_recovers_opposite_polarities_between_lag_pins():
    # Every pin is an odd half-cycle away. The scan settles with both
    # modalities positive and a healthy anchor, compensating with a 6 s lag.
    rng = np.random.default_rng(0)
    t = np.arange(160.0)
    signal = np.cos(2 * np.pi * t / 12) + 0.35 * np.cos(2 * np.pi * t / 17)
    data = {}
    for s in range(4):
        data[s] = {"run": {}}
        for name, y in (("fast", signal), ("slow", -signal)):
            values = y + 0.45 * rng.normal(size=len(t))
            data[s]["run"][name] = TimeSeries(values[:, None], t)
    kernel = Gaussian(1.0, 0.0)
    free = {"lag": ((-24.0, 24.0), Prior.normal(0.0, 5.0), 0.0)}
    design = dict(fast=modality(kernel, 1, 0.7), slow=modality(kernel, 1, 0.7, free=free))
    result = whittle_estimate(
        data, **spec(design, 1), noise="white", scan_step=12.0, random_state=0, uncertainty="none"
    )
    assert abs(result.peak_delay["slow"].value) < 0.1
    for w, (_, m, _) in zip(result.loadings[:, 0], result.keys):
        assert (w > 0) == (m == "fast")
    assert result.search["settled"] and result.search["anchor_restarts"] == 0
    assert result.search["relative_updates"] == ["slow"]


def test_relative_sign_search_rechecks_other_modalities_and_preserves_the_anchor(monkeypatch):
    from multimodalsrm.bayesian.whittle import _ended

    design = gaussian_design()
    design.update(left=design["fast"], right=design["fast"])
    data = simulate(design, 1, participants=2, duration=60.0, factors=1)
    estimator = WhittleEstimator(reference="left", noise="white", **spec(design, 1))._compile(data)
    p = estimator.problem
    anchor = p.anchor[1]
    others = set(p.modalities) - {anchor}
    seen = []

    def solve(lik, d, u0, pin=None):
        # Two relative signs must change. The anchor's own reversal is
        # represented by reversing its complement.
        x = lik.physical(u0)
        negative = {m for w, (_, m, _) in zip(x, p.keys) if w < 0}
        assert anchor not in negative
        seen.append(negative)
        objective = len(negative ^ {"left", "right"})
        return _ended(u0, objective, 0.0, "converged", 1, 0)

    monkeypatch.setattr(estimator, "_solve", solve)
    result = estimator.fit(data, uncertainty="none")
    assert others in seen
    assert result.objective == 0 and result.search["settled"]
    assert len(result.search["relative_updates"]) == 2
    assert result.evaluations == len(seen)


@pytest.mark.parametrize("case", ["tie", "failed", "settles"])
def test_relative_sign_check_on_a_tie_or_failure(monkeypatch, case):
    from multimodalsrm.bayesian.whittle import _ended

    design = gaussian_design()
    data = simulate(design, 1, participants=2, duration=60.0, factors=1)
    estimator = WhittleEstimator(noise="white", **spec(design, 1))._compile(data)

    def solve(lik, d, u0, pin=None):
        reversed_sign = np.any(lik.physical(u0)[: lik.nk] < 0)
        objective = 1.0 - 1e-10 if reversed_sign else 1.0
        gradient = 1.0 if case == "settles" and not reversed_sign else 0.0
        if case == "failed" and reversed_sign:
            gradient = np.nan
        return _ended(u0, objective, gradient, "converged", 1, 0)

    monkeypatch.setattr(estimator, "_solve", solve)
    result = estimator.fit(data, uncertainty="none")
    if case == "settles":
        assert result.objective < 1.0 and result.search["settled"]
        assert result.search["relative_restarts"] == 4
        return
    assert result.objective == 1.0 and result.search["settled"] == (case == "tie")
    assert result.search["relative_restarts"] == 2 and not result.search["relative_updates"]
    if case == "failed":
        assert result.peak_delay["slow"].status == "not converged"
        assert "relative sign" in result.summary()


def test_small_objective_decrease_is_not_stationarity_with_a_tight_prior():
    design = gaussian_design()
    data = simulate(design, 0, participants=3, duration=100.0, factors=1)
    options = spec(design, factors=1)
    options["priors"].filters["slow"]["width"] = Prior.lognormal(np.log(1.65), 1e-9)
    result = whittle_estimate(data, noise="white", scan_step=7.0, uncertainty="none", **options)
    assert result.search["stop"] == "converged"
    assert result.search["gradient"] > max(1e-3, 1e-6 * abs(result.objective))
    assert not result.search["settled"]
    assert result.peak_delay["slow"].status == "not converged"
    assert any("objective" in note and "gradient" in note for note in result.notes)


def test_ordinary_search_and_timing_stay_settled(gaussian):
    _, data, estimator, result = gaussian
    tested = estimator.fit(data, surrogates=2, alpha=0.5, uncertainty="none")
    assert tested.search == result.search
    assert result.search["stop"] == "converged" and result.search["settled"]
    assert result.search["unsettled"] == tested.coupling["slow"]["unsettled"] == 0
    assert result.peak_delay["slow"].status == "untested"
    assert tested.peak_delay["slow"].established
    np.testing.assert_array_equal(tested.x, result.x)


def test_unsettled_coupling_search_on_the_data_cannot_establish_timing(gaussian, monkeypatch):
    _, data, estimator, _ = gaussian
    search = estimator._search
    untapered = estimator._untapered()
    observed = untapered.data_for(estimator.problem)
    monkeypatch.setattr(untapered, "data_for", lambda problem: observed)

    def unsettled_data(lik, d, x0):
        best, profiles, runs = search(lik, d, x0)
        if d is observed:
            best = {**best, "settled": False}
        return best, profiles, runs

    monkeypatch.setattr(estimator, "_search", unsettled_data)
    result = estimator.fit(data, surrogates=2, alpha=0.5, uncertainty="none")
    assert result.search["settled"] and result.coupling["slow"]["p"] <= 0.5
    assert result.coupling["slow"]["unsettled"] == 1
    assert result.peak_delay["slow"].status == "not converged"
    assert not result.relative_width["slow"].established
    assert any("coupling" in note and "gradient" in note for note in result.notes)


def test_an_unsettled_search_is_reported_and_establishes_nothing(monkeypatch):
    from multimodalsrm.bayesian import whittle

    design = gaussian_design()
    data = simulate(design, 12, participants=3, duration=160.0)
    monkeypatch.setitem(whittle.OPTIMIZER, "maxiter", 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = whittle_estimate(data, noise="white", surrogates=2, alpha=0.5, **spec(design))
        checked = whittle_estimate(
            data, noise="white", coupling="blocks", uncertainty="none", **spec(design)
        )
    assert checked.peak_delay["slow"].status == "not converged"
    assert result.search["stop"] == "budget" and not result.search["settled"]
    assert result.search["unsettled"] > 0 and result.coupling["slow"]["unsettled"] > 0
    assert any("ran out of iterations before converging" in note for note in result.notes)
    assert result.peak_delay["slow"].status == "not converged"
    assert not result.relative_width["slow"].established


def test_a_failed_search_never_wins_and_cannot_pass_the_coupling_test(gaussian, monkeypatch):
    design, data, _, _ = gaussian
    estimator = WhittleEstimator(noise="white", **spec(design))._compile(data)
    solve = estimator._solve
    lost = dict(objective=np.nan, gradient=np.nan, stop="non-finite", failed=True, settled=False)

    def first_scan_point_fails(lik, d, u0, pin=None):
        fit = solve(lik, d, u0, pin)
        grid = estimator.scans["slow", "lag"]
        return {**fit, **lost} if pin is not None and pin[1][0] == grid[0] else fit

    estimator._solve = first_scan_point_fails
    scanned = estimator.fit(data)
    assert np.isnan(scanned.scan["slow", "lag"]["objective"][0])
    assert scanned.search["settled"] and np.isfinite(scanned.objective)

    def data_search_fails(lik, d, u0, pin=None):
        fit = solve(lik, d, u0, pin)
        return {**fit, **lost} if lik is not estimator.likelihood and d is untapered else fit

    untapered = estimator._untapered().data_for(estimator.problem)
    monkeypatch.setattr(estimator._untapered(), "data_for", lambda problem: untapered)
    estimator._solve = data_search_fails
    tested = estimator.fit(data, surrogates=2, alpha=0.5)
    assert np.isnan(tested.coupling["slow"]["p"])
    assert any("p-values are undefined" in note for note in tested.notes)
    assert tested.peak_delay["slow"].status.startswith("not established")

    estimator._solve = lambda lik, d, u0, pin=None: {**solve(lik, d, u0, pin), **lost}
    unusable = estimator.fit(data)
    assert unusable.hessian["method"] == "none" and np.isnan(unusable.covariance).all()
    assert np.isnan(unusable.peak_delay["slow"].se)
    assert unusable.peak_delay["slow"].status == "not converged"
    assert any("the estimate is unusable" in note for note in unusable.notes)


def test_coherent_sets_solved_per_alias_equal_the_system_per_block():
    """Mixed rates and several windows: more blocks in a set than aliases, and more than one alias."""
    design = dict(
        fast=modality(Identity(), 5, 0.30),
        slow=modality(Gaussian(2.2, -1.5), 4, 0.35, free=GAUSSIAN, dt=2.0, start=0.7),
    )
    data = simulate(design, 16, participants=4, duration=120.0)
    keep = np.ones(120, bool)
    keep[30:45] = False
    series = data["s1"]["run"]["fast"]
    data["s1"]["run"]["fast"] = TimeSeries(np.asarray(series.values)[keep], series.times[keep])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator = WhittleEstimator(noise="diag_ou", **spec(design))._compile(data)
    likelihood, problem = estimator.likelihood, estimator.problem
    st = likelihood.struct["run"]
    assert st.E > st.set_fine.shape[1] > 1 and st._r is None
    general = CoherentWhittle(problem, "diag_ou", coherent=False)
    general._set_moments = likelihood._set_moments
    rng = np.random.default_rng(0)
    x = jnp.asarray(problem.initial + 0.05 * rng.normal(size=len(problem.initial)))
    e = jnp.asarray(likelihood.start_extras() + 0.3 * rng.normal(size=likelihood.n_extra))
    value = float(likelihood.nll_physical(x, e, likelihood.data))
    assert value == pytest.approx(float(general.nll_physical(x, e, likelihood.data)), rel=1e-12)
    gradient = jax.grad(likelihood.nll_physical)(x, e, likelihood.data)
    reference = jax.grad(general.nll_physical)(x, e, likelihood.data)
    assert np.allclose(gradient, reference, rtol=1e-9, atol=1e-9)


def test_the_hessian_can_be_left_out(gaussian):
    design, data, _, result = gaussian
    estimator = WhittleEstimator(noise="white", **spec(design))._compile(data)
    estimator._hessian = None  # any use of it would fail
    quick = estimator.fit(data, uncertainty="none", bootstrap=2)
    assert np.array_equal(quick.x, result.x) and quick.objective == result.objective
    assert quick.hessian == dict(method="none", dropped=0, negative=0) and not quick.notes
    assert np.isnan(quick.covariance).all() and np.isnan(quick.parameters["slow", "lag"][1])
    delay = quick.peak_delay["slow"]
    assert np.isnan(delay.se) and delay.se_bootstrap > 0 and np.isfinite(delay.interval()[0])
    again = whittle_estimate(data, noise="white", uncertainty="none", **spec(design))
    assert (
        np.array_equal(again.x, result.x) and again.seconds["hessian"] < result.seconds["hessian"]
    )


def test_slow_clocks_keep_alias_variance_and_observation_grid():
    design = dict(
        a=modality(Identity(), 1, 0.4, dt=2.1),
        b=modality(Gaussian(1.5, 0.9), 1, 0.4, free={"lag": GAUSSIAN["lag"]}, dt=2.1),
    )
    data = simulate(design, 6, participants=3, duration=258.3, factors=1)
    config = spec(design, 1)
    config["length_scale"] = 1.5
    estimator = WhittleEstimator(noise="white", **config)._compile(data)
    lik = estimator.likelihood
    st = lik.struct["run"]
    times = data["s0"]["run"]["a"].times
    assert st.dt0 <= 0.75
    config["length_scale"] = Prior.uniform(1.5, 8.0)
    learned = WhittleEstimator(noise="white", **config)._compile(data)
    assert learned.likelihood.struct["run"].dt0 == st.dt0
    assert st.n.tolist() == [len(times), len(times)]
    x = jnp.asarray(estimator.problem.initial).at[estimator.free["b", "lag"]].set(0.9)
    projected = np.asarray(lik._set_moments(st, x))
    full = np.asarray(lik.expected_periodogram(st, x))[: len(projected)]

    def conditional_power(moment):
        return np.sum(moment[:, 1, 1].real - np.abs(moment[:, 0, 1]) ** 2 / moment[:, 0, 0].real)

    assert conditional_power(full) > 0.1
    assert conditional_power(projected) == pytest.approx(conditional_power(full), rel=0.15)
    result = estimator.fit(data, uncertainty="none")
    latent = estimator.infer_latent(result)["run"]
    np.testing.assert_allclose(latent.times, times)
    at = estimator.infer_latent(result, times=times)["run"]
    np.testing.assert_allclose(latent.values, at.values, atol=1.0e-9)


def test_participant_covariance_matches_weight_derivatives_and_t_interval():
    from scipy.stats import t

    design = dict(
        a=modality(Identity(), 2, 0.5),
        b=modality(Gaussian(1.5, 1.0), 1, 0.5, free=GAUSSIAN),
    )
    data = simulate(design, 16, participants=4, duration=100.0, factors=1)
    config = spec(design, 1)
    m = WhittleEstimator(noise="white", **config)._compile(data)
    fit = m.fit(data)
    robust = whittle_estimate(data, noise="white", uncertainty="robust", **config)
    assert fit.participant_df is None and robust.participant_df == 3
    np.testing.assert_allclose(robust.x, fit.x, atol=1.0e-8)
    assert robust.objective == pytest.approx(fit.objective)
    assert robust.peak_delay["b"].status == fit.peak_delay["b"].status
    assert "t(3)" in robust.summary()
    lik = m.likelihood
    v = jnp.asarray(robust.x)
    groups = m.problem.groups

    def weighted(x, w):
        return lik._run_nll(x, jnp.array([]), "run", lik.data["run"], w)

    ones = jnp.ones(len(groups))
    assert float(weighted(v, ones)) == pytest.approx(
        float(lik.nll_physical(v, jnp.array([]), lik.data))
    )
    grad = jax.jit(jax.grad(weighted))
    H = lik.hessian(v, lik.data)
    changes = []
    for participant in data:
        step = 1.0e-4 * np.array([s == participant for s, _ in groups])
        mixed = (grad(v, ones + step) - grad(v, ones - step)) / 2.0e-4
        changes.append(np.linalg.solve(H, mixed)[list(m.free.values())])
    expected = len(data) * np.cov(changes, rowvar=False)
    np.testing.assert_allclose(robust.covariance, expected, rtol=1.0e-6, atol=1.0e-10)
    for result in [robust.peak_delay["b"], robust.relative_width["b"]]:
        assert result.se > 0
        np.testing.assert_allclose(
            result.interval(0.95), result.value + result.se * t.ppf([0.025, 0.975], 3)
        )
    with pytest.raises(ValueError, match='"hessian" or "robust" or "none"'):
        m.fit(data, uncertainty="sandwich")
    with pytest.raises(ValueError, match="bootstrap"):
        m.fit(data, bootstrap=2, uncertainty="robust")


def test_participant_covariance_handles_rotations_and_repeated_fits(gaussian):
    _, data, estimator, original = gaussian
    assert estimator.likelihood.struct["run"].refinement == 1
    robust = estimator.fit(data, uncertainty="robust")
    assert robust.objective == original.objective
    assert np.all(np.linalg.eigvalsh(robust.covariance) > 0)
    assert robust.peak_delay["slow"].df == len(data) - 1
    ordinary = estimator.fit(data)
    np.testing.assert_array_equal(ordinary.covariance, original.covariance)
