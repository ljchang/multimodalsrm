import warnings
from dataclasses import asdict

import numpy as np
import pytest
from numpy.testing import assert_allclose

import multimodalsrm.spectral as spectral
from multimodalsrm import (
    DoubleGamma,
    Gamma,
    Gaussian,
    Identity,
    MultimodalSRM,
    Response,
    TimeSeries,
)
from multimodalsrm.spectral import SpectralResponses, estimate_responses, transfer_function

pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

FINE = 0.1


def latent(rng, duration, factors, timescale=4.0, reach=60.0):
    times = np.arange(-reach, duration + reach, FINE)
    rho = np.exp(-FINE / timescale)
    noise = rng.normal(size=(len(times), factors))
    path = np.empty_like(noise)
    path[0] = noise[0]
    for i in range(1, len(times)):
        path[i] = rho * path[i - 1] + np.sqrt(1 - rho**2) * noise[i]
    # A second pass makes the path differentiable, like a Matern-3/2 process.
    smooth = np.empty_like(path)
    smooth[0] = path[0]
    for i in range(1, len(times)):
        smooth[i] = rho * smooth[i - 1] + (1 - rho) * path[i]
    return times, (smooth - smooth.mean(0)) / smooth.std(0)


def respond(kernel, fine_times, path, times):
    if isinstance(kernel, Identity):
        return np.stack([np.interp(times, fine_times, column) for column in path.T], axis=1)
    lo, hi = kernel.support
    lags = np.arange(lo, hi + FINE, FINE)
    weights = kernel.evaluate(lags) * FINE
    source = times[:, None] - lags[None, :]
    return np.stack([np.interp(source, fine_times, column) @ weights for column in path.T], axis=1)


def simulate(seed, design, *, subjects=8, duration=300.0, factors=2, coupled=True):
    """design: {modality: (kernel, sampling period, features, shared variance fraction)}."""
    rng = np.random.default_rng(seed)
    fine_times, shared = latent(rng, duration, factors)
    data = {}
    for m, (kernel, step, features, fraction) in design.items():
        path = shared if coupled else latent(rng, duration, factors)[1]
        times = np.arange(step / 2, duration, step)
        response = respond(kernel, fine_times, path, times)
        for s in range(subjects):
            signal = response @ rng.normal(size=(features, factors)).T
            values = np.sqrt(fraction) * signal / signal.std(0) + np.sqrt(
                1 - fraction
            ) * rng.normal(size=signal.shape)
            data.setdefault(f"s{s}", {}).setdefault("run", {})[m] = TimeSeries(values, times)
    return data


def model(responses, ridge=0.1, factors=2):
    return MultimodalSRM(
        n_factors=factors,
        latent_dt=1.0,
        responses=responses,
        modality_weights={m: 1 / len(responses) for m in responses},
        init="hybrid",
        max_iter=200,
        tol=1e-6,
        random_state=0,
        latent_timescale=4.0,
        latent_ridge=ridge,
    )


TWO = {
    "fast": (Gaussian(1.0, 0.0), 1.0, 12, 0.4),
    "slow": (Gaussian(4.0, 3.0), 1.0, 10, 0.6),
}
TWO_RESPONSES = {
    "fast": Response(Gaussian(1.0, 0.0), estimate=False),
    "slow": Response(Gaussian(2.0, 0.0), bounds={"lag": (-9.0, 9.0), "width": (0.05, 20.0)}),
}


def test_skipped_coupling_test_marks_estimates_conditional():
    data = simulate(2, TWO, subjects=3, duration=96.0, coupled=False)
    with warnings.catch_warnings(record=True) as caught:
        result = estimate_responses(model(TWO_RESPONSES), data, rounds=1, surrogates=0)
    assert result.coupling is None and result.status == "untested"
    assert "untested" in repr(result) and "conditional on coupling" in repr(result)
    assert any("coupling test was not run" in note for note in result.notes)
    assert not any("coupling" in str(w.message) for w in caught)


def test_spectral_timing_survives_fixed_fit():
    # A nonzero reference peak and a narrower estimated modality exercise both signs.
    responses = {
        "fast": Response(Gaussian(4.0, 3.0), estimate=False),
        "slow": Response(Gaussian(1.0), fixed={"width": 1.0}, bounds={"lag": (-9, 9)}),
    }
    data = simulate(4, {"fast": TWO["slow"], "slow": TWO["fast"]}, subjects=4, duration=160)
    configured = model(responses)
    result = estimate_responses(configured, data, rounds=1)
    fitted = configured.set_params(responses=result.fixed_responses(responses)).fit(data)
    report = fitted.timing_report(reference="fast")
    assert all(kernels == result.kernels for kernels in fitted.subject_kernels_.values())
    assert all(not r.free_parameters for r in fitted.responses_.values())
    assert set(result.peak_delay) == {"slow"}
    delay = result.peak_delay["slow"]
    assert delay.value == pytest.approx(result.kernels["slow"].lag - 3.0)
    assert delay.value == pytest.approx(report["relative_peak_delay"]["slow"])
    d = result.squared_width_difference["slow"]
    width = result.relative_width["slow"]
    assert d.value == pytest.approx(-15.0)
    assert width.value == pytest.approx(-np.sqrt(-d.value))
    for timing in (delay, d, width):
        assert isinstance(timing, spectral.SpectralTiming)
        assert timing.status == "untested" and not timing.established
        assert np.isnan(timing.se)
    summary = result.summary()
    assert "reference modality fast" in summary and "coupling test not run" in summary
    assert "untested" in summary and "conditional on coupling" in summary
    assert all(f"{t.value:.3f}" in summary for t in (delay, d, width))


def test_spectral_timing_bound_is_local_to_the_estimated_modality():
    data = simulate(3, {**TWO, "third": TWO["slow"]}, subjects=4, duration=160)
    responses = {
        **TWO_RESPONSES,
        "third": Response(Gaussian(4, 0), fixed={"width": 4}, bounds={"lag": (-1, 1)}),
    }
    result = estimate_responses(model(responses), data, rounds=1)
    assert result.at_bounds == ("third.lag",)
    assert "third.lag" in result.summary()
    for quantities in (result.peak_delay, result.relative_width, result.squared_width_difference):
        assert quantities["third"].status == "at bound"
        assert quantities["slow"].status == "untested"
    checked = estimate_responses(model(responses), data, rounds=1, coupling="blocks")
    assert set(checked.coupling_results) == {"slow", "third"}
    assert checked.coupling_results["slow"].rank == 2
    assert checked.peak_delay["third"].status == "at bound"
    assert checked.peak_delay["slow"].status.startswith("unavailable (")
    assert checked.coupling_results["slow"].reason in checked.summary()


def test_coupling_request_is_unambiguous():
    configured = model(TWO_RESPONSES)
    data = simulate(2, TWO, subjects=3, duration=96)
    with pytest.raises(ValueError, match="cannot be requested together"):
        estimate_responses(configured, data, coupling="blocks", surrogates=19)
    with pytest.raises(ValueError, match="coupling must be"):
        estimate_responses(configured, data, coupling=True)


def test_participant_jackknife_preserves_full_fit_and_coupling():
    data = simulate(4, TWO, subjects=4, duration=160)
    configured = model(TWO_RESPONSES)
    options = dict(rounds=2, lag_starts=1, surrogates=3, random_state=0)
    default = estimate_responses(configured, data, **options)
    off = estimate_responses(configured, data, jackknife=False, **options)
    np.testing.assert_equal(asdict(default), asdict(off))
    assert default.summary() == off.summary()
    assert default.jackknife is None and "unavailable" in default.summary()

    result = estimate_responses(configured, data, jackknife=True, **options)
    assert result.kernels == default.kernels and result.history == default.history
    assert result.objective == default.objective and result.coupling == default.coupling
    assert result.search == default.search and result.notes == default.notes
    assert result.jackknife["usable"] == len(data)
    assert "unavailable" not in result.summary()
    for name in ("peak_delay", "squared_width_difference", "relative_width"):
        timing = getattr(result, name)["slow"]
        original = getattr(default, name)["slow"]
        assert timing.value == original.value and timing.status == original.status
        assert np.isnan(original.se) and np.isfinite(timing.se) and timing.se > 0
        assert f"SE {timing.se:.3f}" in result.summary()


@pytest.mark.parametrize("subjects", [3, 4])
def test_jackknife_excludes_failed_search_but_keeps_bounds_and_early_stops(monkeypatch, subjects):
    from scipy.optimize import OptimizeResult

    # The first endpoint is the full fit. The first omission has a finite
    # objective but an infinite gradient. The second stops early at the lag bound.
    failed_lag = np.nan if subjects == 3 else -7
    endpoints = iter([(3, 0), (failed_lag, np.inf), (9, 1), (2, 0), (4, 0)])
    starts = []

    def endpoint(fun, x0, **kwargs):
        starts.append(x0.copy())
        lag, gradient = next(endpoints)
        x = x0.copy()
        x[1] = lag
        return OptimizeResult(fun=1.0, x=x, jac=[gradient], success=gradient == 0, status=1)

    monkeypatch.setattr(spectral, "minimize", endpoint)
    data = simulate(2, TWO, subjects=subjects, duration=96)
    result = estimate_responses(model(TWO_RESPONSES), data, rounds=1, lag_starts=1, jackknife=True)
    assert [x[1] for x in starts] == [0] + [3] * subjects
    assert result.jackknife == dict(usable=subjects - 1, failed=1, at_bounds=1, unsettled=1)
    assert "1 failed" in result.summary() and "1 at bounds" in result.summary()
    assert result.peak_delay["slow"].value == 3 and not result.at_bounds
    if subjects == 3:
        for timing in (result.peak_delay, result.squared_width_difference, result.relative_width):
            assert np.isnan(timing["slow"].se)
        assert "unavailable" in result.summary()
    else:
        assert result.peak_delay["slow"].se == pytest.approx(np.sqrt(2) * np.std([9, 2, 4]))


def test_jackknife_requires_three_participants():
    data = simulate(1, TWO, subjects=2, duration=96)
    with pytest.raises(ValueError, match="at least 3 participants"):
        estimate_responses(model(TWO_RESPONSES), data, jackknife=True)


def test_jackknife_omits_whole_participants_even_with_missing_modalities():
    data = simulate(5, TWO, subjects=4, duration=120)
    for s in ("s1", "s2", "s3"):
        del data[s]["run"]["slow"]
    # Omitting s0 removes all of the slow modality.
    serial, parallel = (
        estimate_responses(
            model(TWO_RESPONSES), data, rounds=1, lag_starts=1, jackknife=True, n_jobs=jobs
        )
        for jobs in (1, 2)
    )
    assert serial.jackknife["failed"] == 1 and serial.jackknife["usable"] == 3
    assert np.isfinite(serial.peak_delay["slow"].se)
    assert serial.jackknife == parallel.jackknife
    assert serial.peak_delay == parallel.peak_delay


@pytest.mark.parametrize("coupling", [None, "blocks"])
def test_spectral_search_reports_exhausted_budget(monkeypatch, coupling):
    minimize = spectral.minimize

    def one_iteration(*args, **kwargs):
        return minimize(*args, **kwargs, options={"maxiter": 1})

    monkeypatch.setattr(spectral, "minimize", one_iteration)
    data = simulate(2, TWO, subjects=3, duration=96.0)
    result = estimate_responses(
        model(TWO_RESPONSES), data, rounds=1, lag_starts=1, coupling=coupling
    )
    assert np.isfinite(result.objective)
    assert result.search["stop"] == "budget" and not result.search["settled"]
    assert result.search["unsettled"] == 1 and not result.search["failed"]
    assert result.status == "not converged"
    assert result.peak_delay["slow"].status == "not converged"
    assert any("budget" in note for note in result.notes)


@pytest.mark.filterwarnings(
    "ignore:invalid value encountered in subtract:RuntimeWarning:scipy.optimize._numdiff"
)
def test_double_gamma_failed_start_cannot_replace_a_usable_fit():
    # The start at lag 15 reaches both upper scale bounds. A backward difference
    # in undershoot_scale then puts the undershoot before the peak. The gradient
    # is infinite even though the objective beats that of the start at lag 6.
    kernel = DoubleGamma(
        peak_scale=0.998, undershoot_shape=3.0 + 1e-9, undershoot_scale=1.998, undershoot_ratio=0.4
    )
    bounds = {"peak_scale": (0.9, 1.0), "undershoot_scale": (1.8, 2.0), "lag": (-3, 24)}
    fixed = {p: v for p, v in kernel.parameters.items() if p not in bounds}
    slow = Response(kernel, fixed=fixed, bounds=bounds)
    design = {m: (k, step, 1, 0.1) for m, (k, step, _, _) in TWO.items()}
    result = estimate_responses(
        model({**TWO_RESPONSES, "slow": slow}, factors=1),
        simulate(1, design, subjects=1, duration=52.0, factors=1),
        rounds=1,
        lag_starts=2,
    )
    assert not result.search["failed"]
    assert result.kernels["slow"].lag == pytest.approx(6.0)
    # The usable start never left lag 6: its first line search found no step, which
    # L-BFGS-B reports as convergence. Neither start settled.
    assert result.search["stop"] == "line search" and result.search["unsettled"] == 2
    assert result.status == "not converged"


@pytest.mark.filterwarnings(
    "ignore:invalid value encountered in subtract:RuntimeWarning:scipy.optimize._numdiff"
)
def test_spectral_search_prefers_usable_lag_start_for_fit_and_coupling():
    """Fit a Gaussian constrained to have no support before time zero."""

    class CausalGaussian(Gaussian):
        def __post_init__(self):
            super().__post_init__()
            if self.support[0] < 0:
                raise ValueError("response must be causal")

    # Starts are 3 and 7. At 3 the first width difference violates lag >= 6 * width.
    # Its objective is lower, but the infinite gradient makes that start unusable.
    slow = Response(CausalGaussian(0.5, 3.0), bounds={"width": (0.1, 2.0), "lag": (-1, 11)})
    result = estimate_responses(
        model({**TWO_RESPONSES, "slow": slow}, factors=1),
        simulate(2, TWO, subjects=3, duration=96.0, factors=1),
        rounds=1,
        lag_starts=2,
        surrogates=3,
        random_state=0,
    )
    assert not result.search["failed"]
    assert result.kernels["slow"].lag == pytest.approx(7.0)
    assert result.search["stop"] == "line search" and result.status == "not converged"
    test = result.coupling["slow"]
    assert not test["search"]["failed"]
    assert test["surrogates"] == 3 and test["nonfinite"] == 0
    assert np.isfinite(test["p_value"])


def test_spectral_ranking_keeps_unsettled_endpoints_eligible():
    """Compare injected endpoints with a finite early stop, convergence and failure."""
    from scipy.optimize import OptimizeResult

    def endpoint(value, status, moved=1.0):
        run = OptimizeResult(fun=value, jac=[1.0], x=[moved], status=status, success=status == 0)
        run.search = spectral._endpoint(run, [0.0])
        return run

    early = endpoint(1.0, 1)
    converged = endpoint(2.0, 0)
    failed = endpoint(np.nan, 2)
    assert not early.search["settled"] and not early.search["failed"]
    assert spectral._better(early, converged)
    assert not spectral._better(converged, early)
    assert spectral._better(early, failed)
    assert not spectral._better(failed, early)
    assert not spectral._better(early, early)
    # A reported convergence at the start with a large gradient is a failed line search.
    stalled = endpoint(2.0, 0, moved=0.0)
    assert stalled.search["stop"] == "line search" and not stalled.search["settled"]
    assert converged.search["stop"] == "converged" and converged.search["settled"]


def test_coupling_failed_data_search_has_no_p_value():
    # The first difference in peak scale puts the peak beyond the undershoot.
    # L-BFGS-B can report success with an infinite gradient at the starting value.
    kernel = DoubleGamma(undershoot_shape=6.0 + 1e-9)
    fixed = {p: v for p, v in kernel.parameters.items() if p not in ("peak_scale", "lag")}
    responses = {**TWO_RESPONSES, "slow": Response(kernel, fixed=fixed)}
    result = estimate_responses(
        model(responses),
        simulate(2, TWO, subjects=3, duration=96.0),
        rounds=1,
        lag_starts=2,
        surrogates=3,
        random_state=0,
    )
    test = result.coupling["slow"]
    assert np.isnan(test["p_value"]) and np.isnan(test["z"])
    assert test["nonfinite"] == 3 and test["surrogates"] == 0
    assert any("undefined" in note for note in result.notes)
    assert result.search["stop"] == "non-finite" and result.search["failed"]
    assert result.search["unsettled"] == 2
    assert any("all starts failed" in note for note in result.notes)
    assert result.status == "not converged"
    assert result.squared_width_difference["slow"].status == "not converged"


def test_coupling_excludes_nonfinite_surrogates(monkeypatch):
    from scipy.optimize import OptimizeResult

    # The coupling search uses plain transfer functions. Keep the kernel fit real.
    minimize = spectral.minimize
    objectives = iter([2.0, 1.0, 3.0, np.inf])

    def endpoint(fun, x0, **kwargs):
        if fun.__self__.spectrum is not None:
            return minimize(fun, x0, **kwargs)
        value = next(objectives)
        return OptimizeResult(
            fun=value, x=x0, jac=np.zeros_like(x0), success=np.isfinite(value), status=0
        )

    monkeypatch.setattr(spectral, "minimize", endpoint)
    result = estimate_responses(
        model(TWO_RESPONSES),
        simulate(2, TWO, subjects=3, duration=96.0),
        rounds=1,
        lag_starts=1,
        surrogates=3,
        random_state=0,
    )
    test = result.coupling["slow"]
    assert test["p_value"] == pytest.approx(2 / 3) and test["z"] == 0
    assert test["surrogates"] == 2 and test["nonfinite"] == 1
    assert any("1 of 3" in note for note in result.notes)


def test_gaussian_lag_and_width_do_not_depend_on_the_latent_ridge():
    data = simulate(0, TWO)
    estimates = []
    for ridge in (0.01, 1.0):
        configured = model(TWO_RESPONSES, ridge)
        result = estimate_responses(configured, data)
        assert not hasattr(configured, "loadings_")
        assert isinstance(result, SpectralResponses)
        assert result.reference == "fast" and result.coupling is None
        assert len(result.history) == 3 and result.status == "untested"
        assert len(result.notes) == 1 and "conditional on coupling" in result.notes[0]
        estimates.append(result.kernels["slow"])
    for kernel in estimates:
        assert abs(kernel.lag - 3.0) < 0.2
        assert abs(kernel.width - 4.0) < 0.4
    assert abs(estimates[0].lag - estimates[1].lag) < 0.05
    assert abs(estimates[0].width - estimates[1].width) < 0.1
    assert result.kernels["fast"] == Gaussian(1.0, 0.0)


def test_gamma_response_at_a_slower_sampling_rate():
    design = {**TWO, "bold": (Gamma(6.0, 1.0, 0.0), 2.0, 14, 0.5)}
    responses = {
        **TWO_RESPONSES,
        "bold": Response(
            Gamma(4.0, 2.0, 0.0),
            fixed={"lag": 0.0},
            bounds={"shape": (1.0, 20.0), "scale": (0.1, 10.0)},
        ),
    }
    result = estimate_responses(model(responses), simulate(1, design, duration=400.0))
    bold = result.kernels["bold"]
    assert bold.lag == 0.0
    assert result.peak_delay["bold"].value == pytest.approx((bold.shape - 1) * bold.scale)
    assert abs((bold.shape - 1) * bold.scale - 5.0) < 0.4
    assert abs(bold.shape * bold.scale - 6.0) < 0.4
    assert abs(result.kernels["slow"].lag - 3.0) < 0.2


def test_coupling_test_separates_coupled_from_uncoupled_modalities():
    # The test uses the first round's loadings, so one round is enough here.
    coupled = estimate_responses(
        model(TWO_RESPONSES), simulate(2, TWO), rounds=1, surrogates=19, random_state=0
    )
    assert coupled.status == "tested" and not coupled.notes
    assert coupled.coupling["slow"]["p_value"] == pytest.approx(1 / 20)
    assert coupled.peak_delay["slow"].established
    assert coupled.relative_width["slow"].status == "established"
    assert "p = 0.050" in coupled.summary()
    assert coupled.coupling["slow"]["z"] < -2
    uncoupled = estimate_responses(
        model(TWO_RESPONSES),
        simulate(2, TWO, coupled=False),
        rounds=1,
        surrogates=19,
        random_state=0,
    )
    assert uncoupled.coupling["slow"]["p_value"] > 0.1
    assert not uncoupled.peak_delay["slow"].established
    assert uncoupled.coupling["slow"]["surrogates"] == 19


def test_missing_samples_and_noise_bands():
    data = simulate(3, TWO)
    rng = np.random.default_rng(0)
    for runs in data.values():
        series = runs["run"]["slow"]
        mask = rng.random(series.values.shape) > 0.05
        runs["run"]["slow"] = TimeSeries(series.values, series.times, mask)
    result = estimate_responses(model(TWO_RESPONSES), data, noise_bands=4)
    assert abs(result.kernels["slow"].lag - 3.0) < 0.25
    assert all(len(levels) == 4 for levels in result.noise.values())
    assert result.gains["fast"] == 1.0


@pytest.mark.parametrize("factors", [2, 3])
def test_modality_with_fewer_features_than_factors(factors):
    design = {**TWO, "eda": (Gaussian(3.0, 2.0), 1.0, 1, 0.5)}
    responses = {
        **TWO_RESPONSES,
        "eda": Response(Gaussian(2.0, 0.0), bounds={"lag": (-9.0, 9.0), "width": (0.05, 20.0)}),
    }
    data = simulate(6, design, subjects=10, duration=400.0, factors=factors)
    result = estimate_responses(model(responses, factors=factors), data)
    assert len(result.notes) == 1 and "conditional on coupling" in result.notes[0]
    # Over eight seeds the one-feature lag scatters by about 0.17 around the truth.
    assert abs(result.kernels["eda"].lag - 2.0) < 0.45
    assert abs(result.kernels["eda"].width - 3.0) < 0.6
    assert abs(result.kernels["slow"].lag - 3.0) < 0.2


@pytest.mark.parametrize("reference", [Identity(), Gaussian(1.0, 0.0)])
def test_identity_and_gaussian_references(reference):
    design = {"fast": (reference, 1.0, 12, 0.4), "slow": TWO["slow"]}
    responses = {**TWO_RESPONSES, "fast": Response(reference, estimate=False)}
    result = estimate_responses(model(responses), simulate(8, design))
    assert abs(result.kernels["slow"].lag - 3.0) < 0.25
    assert result.kernels["fast"] == reference
    variance = 0.0 if isinstance(reference, Identity) else reference.width**2
    d = result.kernels["slow"].width ** 2 - variance
    assert result.squared_width_difference["slow"].value == pytest.approx(d)
    assert result.relative_width["slow"].value == pytest.approx(np.sqrt(d))


def test_coupling_test_with_two_estimated_modalities_restores_the_data():
    design = {**TWO, "third": (Gaussian(2.0, -2.0), 1.0, 10, 0.5)}
    responses = {
        **TWO_RESPONSES,
        "third": Response(Gaussian(1.5, 0.0), bounds={"lag": (-9.0, 9.0), "width": (0.05, 20.0)}),
    }
    data = simulate(9, design)
    # Each modality's surrogates must be built from the original data: a second modality
    # tested after a first that was left randomized would be tested against a decoupled
    # partner and lose its own evidence.
    both = estimate_responses(model(responses), data, rounds=1, surrogates=19, random_state=0)
    assert both.coupling["slow"]["p_value"] == pytest.approx(1 / 20)
    assert both.coupling["third"]["p_value"] == pytest.approx(1 / 20)
    assert both.coupling["third"]["z"] < -2


def test_surrogate_alignment_is_the_polar_rotation_of_the_cross_covariance():
    rng = np.random.default_rng(0)
    kernels = [Gaussian(1.0, 0.0), Gamma(3.0, 1.5, 0.5)]
    owns, phases = [], []
    for count in (12, 9):
        own = object.__new__(spectral._Part)
        own.omega = np.linspace(0.1, 1.0, count)
        own.available = np.ones((2, count))
        own.weighted = rng.normal(size=(2, count, 3)) + 1j * rng.normal(size=(2, count, 3))
        own.gram = np.tile(np.eye(3), (2, 1, 1))
        owns.append(own)
        phases.append(rng.random(count))
    rotation = spectral._alignment(owns, 1, kernels, phases)
    assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    cross = np.zeros((3, 3))
    for own, phase in zip(owns, phases):
        first, second = (transfer_function(k, own.omega) for k in kernels)
        turned = own.weighted[1] * np.exp(2j * np.pi * phase)[:, None]
        cross += np.real(
            np.einsum("f,fj,fl->jl", np.conj(first) * second, own.weighted[0], turned.conj())
        )
    aligned = cross @ rotation
    assert_allclose(aligned, aligned.T, atol=1e-6)
    assert np.linalg.eigvalsh(aligned).min() > -1e-6
    # Rotating the factors of the tested modality rotates the answer the same way.
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    for own in owns:
        own.weighted[1] = own.weighted[1] @ turn
    assert_allclose(turn @ spectral._alignment(owns, 1, kernels, phases), rotation, atol=1e-6)


def test_surrogate_alignment_keeps_the_fitted_pairing_where_the_surrogate_is_silent():
    rng = np.random.default_rng(1)
    kernels = [Gaussian(1.0, 0.0), Gaussian(2.0, 1.0)]
    own = object.__new__(spectral._Part)
    own.omega = np.linspace(0.1, 1.0, 12)
    own.available = np.ones((2, 12))
    own.gram = np.tile(np.eye(3), (2, 1, 1))
    own.weighted = np.zeros((2, 12, 3), complex)
    assert_allclose(spectral._alignment([own], 1, kernels, [rng.random(12)]), np.eye(3))
    # Only the first factor of each modality carries anything: the other two stay as fitted.
    own.weighted[:, :, 0] = rng.normal(size=(2, 12)) + 1j * rng.normal(size=(2, 12))
    rotation = spectral._alignment([own], 1, kernels, [rng.random(12)])
    assert_allclose(np.abs(rotation), np.eye(3), atol=1e-6)
    assert_allclose(rotation[1:, 1:], np.eye(2), atol=1e-6)


def test_latent_spectrum_is_not_fitted_without_latent_power():
    data = simulate(12, TWO, coupled=False)
    for runs in data.values():
        for m, series in runs["run"].items():
            noise = np.random.default_rng(len(m)).normal(size=series.values.shape)
            runs["run"][m] = TimeSeries(noise, series.times)
    result = estimate_responses(model(TWO_RESPONSES), data, rounds=2)
    assert np.isfinite(result.objective)


def test_coherent_direction_is_the_transfer_function_where_the_response_is_flat():
    part = object.__new__(spectral._Part)
    part.omega = 2 * np.pi * np.arange(1, 40) / 200.0
    bins, part.kernel = spectral._window_kernel("tukey")
    part.offsets = 2 * np.pi * bins / 200.0
    part.delays = np.array([0.0, 3.0])
    assert_allclose(part.kernel.sum(), 1.0)
    narrow = Gaussian(0.01, 0.0)
    plain = part.direction(0, Gaussian, narrow.parameters, narrow, None)
    assert_allclose(
        part.direction(0, Gaussian, narrow.parameters, narrow, "flat"), plain, atol=1e-6
    )
    # A pure delay equal to the window's shift is a constant phase within the window.
    delayed = Gaussian(0.01, 3.0)
    plain = part.direction(1, Gaussian, delayed.parameters, delayed, None)
    assert_allclose(
        part.direction(1, Gaussian, delayed.parameters, delayed, "flat"), plain, atol=1e-6
    )
    # A wide response is attenuated less than its transfer function says.
    wide = Gaussian(6.0, 3.0)
    plain = part.direction(1, Gaussian, wide.parameters, wide, None)
    coherent = part.direction(1, Gaussian, wide.parameters, wide, "flat")
    assert np.all(np.abs(coherent[5:]) > np.abs(plain[5:]))


def test_coupling_test_with_several_runs_and_an_incomplete_participant():
    data = simulate(11, TWO, duration=600.0)
    split = {}
    for s, runs in data.items():
        for m, series in runs["run"].items():
            early = series.times < 300.0
            split.setdefault(s, {}).setdefault("a", {})[m] = TimeSeries(
                series.values[early], series.times[early]
            )
            split[s].setdefault("b", {})[m] = TimeSeries(
                series.values[~early], series.times[~early]
            )
    del split["s7"]["b"]["slow"]
    result = estimate_responses(
        model(TWO_RESPONSES), split, rounds=1, surrogates=19, random_state=0
    )
    assert result.coupling["slow"]["p_value"] == pytest.approx(1 / 20)
    # The same seed gives the same surrogates; a few are enough to show it.
    pair = [
        estimate_responses(model(TWO_RESPONSES), split, rounds=1, surrogates=3, random_state=0)
        for _ in range(2)
    ]
    assert pair[0].coupling == pair[1].coupling


def test_worker_processes_reproduce_the_serial_coupling_test():
    data = simulate(2, TWO)
    serial, parallel = (
        estimate_responses(
            model(TWO_RESPONSES), data, rounds=1, surrogates=6, random_state=0, n_jobs=jobs
        ).coupling
        for jobs in (1, 2)
    )
    assert serial == parallel
    with pytest.raises(ValueError, match="n_jobs"):
        estimate_responses(model(TWO_RESPONSES), data, n_jobs=0)


def test_participants_without_every_modality_are_used():
    data = simulate(10, TWO, subjects=9)
    del data["s7"]["run"]["slow"]
    del data["s8"]["run"]["fast"]
    result = estimate_responses(model(TWO_RESPONSES), data)
    assert abs(result.kernels["slow"].lag - 3.0) < 0.25
    complete = {s: runs for s, runs in data.items() if s not in ("s7", "s8")}
    fewer = estimate_responses(model(TWO_RESPONSES), complete)
    assert result.objective != fewer.objective


def test_fixed_responses_hold_the_estimates():
    result = estimate_responses(model(TWO_RESPONSES), simulate(4, TWO), rounds=1)
    fixed = result.fixed_responses(TWO_RESPONSES)
    assert all(not r.estimate and not r.free_parameters for r in fixed.values())
    assert fixed["slow"].kernel == result.kernels["slow"]
    fitted = model(fixed).fit(simulate(4, TWO))
    assert fitted.subject_kernels_["s0"]["slow"].parameters == result.kernels["slow"].parameters
    with pytest.raises(ValueError, match="Response objects"):
        result.fixed_responses({"slow": Gaussian(1.0, 0.0)})


def test_rejects_what_it_cannot_identify():
    data = simulate(5, TWO, subjects=4, duration=120.0)
    free = Response(Gaussian(2.0, 0.0), bounds={"lag": (-9.0, 9.0)})
    with pytest.raises(ValueError, match="relative to a reference"):
        estimate_responses(model({"fast": free, "slow": free}), data)
    with pytest.raises(ValueError, match="fixed response"):
        estimate_responses(model(TWO_RESPONSES), data, reference="slow")
    with pytest.raises(ValueError, match="no response has parameters"):
        fixed = {m: Response(Gaussian(1.0, 0.0), estimate=False) for m in TWO}
        estimate_responses(model(fixed), data)
    partial = {**TWO_RESPONSES, "slow": Response(Gaussian(2.0, 0.0), pooling="partial")}
    with pytest.raises(ValueError, match="pooling='shared'"):
        estimate_responses(model(partial), data)
    with pytest.raises(ValueError, match="no data for modality"):
        estimate_responses(model({**TWO_RESPONSES, "absent": TWO_RESPONSES["slow"]}), data)
    with pytest.raises(ValueError, match="must be positive"):
        estimate_responses(model(TWO_RESPONSES), data, rounds=0)
    with pytest.raises(ValueError, match="rounds must be an integer"):
        estimate_responses(model(TWO_RESPONSES), data, rounds=1.5)
    with pytest.raises(ValueError, match="surrogates nonnegative"):
        estimate_responses(model(TWO_RESPONSES), data, surrogates=-1)
    with pytest.raises(ValueError, match="use fewer bands"):
        estimate_responses(model(TWO_RESPONSES), data, noise_bands=20)
    short = simulate(5, TWO, subjects=4, duration=20.0)
    with pytest.raises(ValueError, match="too short to cross-fit"):
        estimate_responses(model(TWO_RESPONSES), short)
