"""Simultaneous GP alignment, reconstruction and reporting."""

import inspect
from dataclasses import replace

import numpy as np
import pytest

from multimodalsrm import DilatedDoubleGamma, Identity, Response, TimeSeries
from multimodalsrm.bayesian import WhittleEstimator, whittle_estimate
from multimodalsrm.gp_align import GPAlign, evaluate_pairing
from multimodalsrm.lags import peak_delay

from .test_bayesian_whittle import GAUSSIAN, gaussian_design, jnp, simulate, spec


def test_separate_api():
    for estimator in (WhittleEstimator, whittle_estimate):
        assert "latent" not in inspect.signature(estimator).parameters
    for option in ("coupling", "surrogates", "bootstrap"):
        with pytest.raises(TypeError, match=option):
            GPAlign(**{option: 1})._compile({})


def test_named_responses_default_priors_and_result_views():
    from multimodalsrm import DilatedDoubleGamma, Identity, Response
    from multimodalsrm.bayesian import BayesianPriors, Prior, hrf_priors

    from .test_bayesian_whittle import modality

    design = dict(
        eeg=modality(Identity(), 5, 0.3),
        fmri=modality(DilatedDoubleGamma(lag=0.5), 4, 0.35, dt=2.0),
    )
    data = simulate(design, 3, participants=3, duration=160)
    named = GPAlign(
        n_factors=2, responses={"eeg": "identity", "fmri": "hrf"}, noise="white"
    )._compile(data)
    responses = {"eeg": Response(Identity(), estimate=False), "fmri": Response.hrf()}
    priors = BayesianPriors(noise=Prior.lognormal(0.0, 1.0), filters=hrf_priors(responses))
    spelled = GPAlign(n_factors=2, responses=responses, priors=priors, noise="white")._compile(data)
    assert named.reference == spelled.reference == "eeg"
    fit, other = named.fit(data), spelled.fit(data)
    assert fit.objective == other.objective
    assert np.array_equal(fit.x, other.x)

    assert list(fit.maps) == list(data) and list(fit.maps["s0"]) == ["eeg", "fmri"]
    assert fit.maps["s1"]["eeg"].shape == (5, 2) and fit.maps["s1"]["fmri"].shape == (4, 2)
    rows = [i for i, k in enumerate(fit.keys) if k[:2] == ("s1", "fmri")]
    assert np.array_equal(fit.maps["s1"]["fmri"], fit.loadings[rows])
    parts = fit.infer_latent()["run"]
    assert np.array_equal(fit.times["run"], parts["times"])
    total = parts["shared"] + parts["idiosyncratic"]["s2"]
    assert np.array_equal(fit.time_courses["run"]["s2"], total)
    assert fit.time_courses["run"]["s2"].shape == (len(fit.times["run"]), 2)
    assert fit.screen is None
    text = fit.summary()
    assert "3 participants, 2 factors, idiosyncratic" in text and "fmri response peak" in text
    assert "fmri average delay" in text

    with pytest.raises(ValueError, match="must be a Response or one of"):
        GPAlign(n_factors=2, responses={"eeg": "identity", "fmri": "gamma"})._compile(data)


def test_named_responses_and_default_priors():
    from multimodalsrm import BatemanSCR, Gamma, Response
    from multimodalsrm.bayesian import hrf_priors, response_priors

    pupil, eda = Response.pupil(), Response.eda()
    assert peak_delay(pupil.initial_kernel()) == pytest.approx(0.93, abs=0.005)
    assert isinstance(eda.kernel, BatemanSCR) and 2.0 < peak_delay(eda.initial_kernel()) < 3.5
    assert set(pupil.free_parameters) == {"shape", "scale"}
    assert set(eda.free_parameters) == {"decay", "lag"}
    custom = Response(Gamma(4.0, 1.0, 0.0), bounds={"scale": (0.5, 2.0)}, fixed={"lag": 0.0})
    priors = response_priors({"a": custom, "b": Response.hrf(), "c": eda})
    assert set(priors["a"]) == {"shape", "scale"}
    # The median is the response given; a quarter of the log bounds is the spread.
    assert priors["a"]["scale"].family == "lognormal"
    assert priors["a"]["scale"].loc == pytest.approx(0.0)
    assert priors["a"]["scale"].scale == pytest.approx(np.log(4.0) / 4)
    assert priors["c"]["lag"].loc == 1.5
    assert priors["b"] == hrf_priors({"b": Response.hrf()})["b"]


def _four_views(seed, *, people=8, map_share=1.0):
    """EEG, pupil, skin conductance and fMRI recordings of 100 s, with each response's peak."""
    from multimodalsrm import BatemanSCR, DilatedDoubleGamma, Gamma, TimeSeries
    from multimodalsrm.bayesian.whittle import _matern32, _respond

    rng = np.random.default_rng(seed)
    kernels = {
        "eeg": (Identity(), 0.25, 6),
        "pupil": (Gamma(6.0, 0.2, 0.0), 0.25, 2),
        "eda": (BatemanSCR(0.75, 3.0, 1.0), 0.5, 2),
        "fmri": (DilatedDoubleGamma(peak_scale=1.1, lag=0.4), 2.0, 6),
    }
    grid = np.arange(-40, 140, 0.05)
    maps = {m: rng.normal(size=n) for m, (_, _, n) in kernels.items()}
    data = {}
    for i in range(people):
        latent = _matern32(rng, grid, 3.0, 1)
        views = {}
        for m, (kernel, dt, n) in kernels.items():
            times = np.arange(round(100 / dt)) * dt
            signal = _respond(kernel, latent, grid, times)
            own = np.sqrt(1 - map_share) * rng.normal(size=n) + np.sqrt(map_share) * maps[m]
            x = signal / signal.std() * own + 0.7 * rng.normal(size=(len(times), n))
            views[m] = TimeSeries(x, times)
        data[f"s{i}"] = {"run": views}
    return data, {m: float(peak_delay(k[0])) for m, k in kernels.items()}


@pytest.mark.parametrize("coupling", ["none", "within_subject", "across_subject"])
def test_four_modalities_with_named_responses(coupling):
    data, truth = _four_views(0)
    fit = GPAlign(
        n_factors=1,
        noise="white",
        length_scale=3.0,
        cross_modal_coupling=coupling,
        responses={"eeg": "identity", "pupil": "pupil", "eda": "eda", "fmri": "hrf"},
    ).fit(data)
    assert fit.search["settled"]
    for m in ("pupil", "eda", "fmri"):
        delay = fit.peak_delay[m]
        assert abs(delay.value - truth[m]) < max(0.15, 3.5 * delay.se), m
    if coupling != "none":
        assert fit.common_rank == 1


def test_private_factors_beside_four_modalities_have_intervals():
    """One person's private amplitude is zero here, where noise in a numerical Hessian looked negative."""
    data, truth = _four_views(0)
    fit = GPAlign(
        n_factors=1,
        noise="white",
        length_scale=3.0,
        private={"fmri": 1},
        cross_modal_coupling="within_subject",
        responses={"eeg": "identity", "pupil": "pupil", "eda": "eda", "fmri": "hrf"},
    ).fit(data)
    assert fit.hessian == dict(method="participant blocks", dropped=0, negative=0)
    for m in ("pupil", "eda", "fmri"):
        delay = fit.peak_delay[m]
        assert delay.status == "untested" and abs(delay.value - truth[m]) < 3.5 * delay.se


def test_coupled_maps_fit_each_views_amplitude():
    """A view of few features has much noise along its direction.

    One multiplier per person tied the views' amplitudes to their total
    variances, noise included, and the response absorbed the error: with two
    pupil features the delay was off by up to 0.4 s, many standard errors.
    """
    data, truth = _four_views(1)
    data = {s: {"run": {m: r["run"][m] for m in ("eeg", "pupil")}} for s, r in data.items()}
    options = dict(
        n_factors=1,
        noise="white",
        length_scale=3.0,
        responses={"eeg": "identity", "pupil": "pupil"},
    )
    free = GPAlign(**options).fit(data).peak_delay["pupil"]
    for coupling in ("within_subject", "across_subject"):
        model = GPAlign(**options, cross_modal_coupling=coupling)._compile(data)
        lik = model.likelihood
        d, _, _ = lik.spatial_data(data, lik.data)
        x = np.ones(lik.n)
        x[: lik.nk] = np.random.default_rng(0).normal(size=lik.nk)
        w = np.asarray(lik.project(jnp.asarray(x), d["run"]))[: lik.nk]
        # Scaling one view's loadings leaves the other view's alone.
        pupil = np.array([k[1] == "pupil" for k in lik.problem.keys])
        y = x.copy()
        y[: lik.nk][pupil] *= 2
        z = np.asarray(lik.project(jnp.asarray(y), d["run"]))[: lik.nk]
        np.testing.assert_allclose(z, np.where(pupil, 2, 1) * w)
        coupled = model.fit(data).peak_delay["pupil"]
        assert abs(coupled.value - free.value) < 2 * free.se


def test_pooled_templates_of_two_views_are_the_maps_singular_vectors():
    from multimodalsrm._spatial_factors import _block_eigenvalues

    rng = np.random.default_rng(2)
    block = rng.normal(size=(1, 4, 6))
    # The general eigenproblem, reached here with an empty third view.
    empty = {(0, 1): block, (0, 2): np.zeros((1, 4, 1)), (1, 2): np.zeros((1, 6, 1))}
    value, vectors = _block_eigenvalues(empty, np.array([0, 4, 10, 11]), 2, vectors=True)
    u, s, vt = np.linalg.svd(block[0])
    np.testing.assert_allclose(value, s[:2])
    np.testing.assert_allclose(abs(vectors[0]) * np.sqrt(2), abs(u[:, :2]))
    np.testing.assert_allclose(abs(vectors[1]) * np.sqrt(2), abs(vt[:2].T))


@pytest.mark.parametrize("latent", ["shared", "idiosyncratic", "partial"])
def test_recovery_and_reporting(latent):
    design = gaussian_design(dt=2.0)
    data = simulate(design, 15, participants=6, factors=1)
    if latent == "idiosyncratic":
        data = {
            f"s{i}": simulate(design, 80 + i, participants=1, factors=1)["s0"] for i in range(6)
        }
    elif latent == "partial":
        # Inject a smaller person-specific trajectory through the same maps.
        # Each circular shift represents the same delay in both clocks.
        for i, person in enumerate(data.values()):
            for m, y in person["run"].items():
                step = y.times[1] - y.times[0]
                shifted = np.roll(y.values, int(24 * (i + 1) / step), axis=0)
                person["run"][m] = TimeSeries(y.values + 0.35 * shifted, y.times)
    result = GPAlign(latent=latent, noise="white", **spec(design, 1)).fit(
        data, uncertainty="robust"
    )
    delay = result.peak_delay["slow"]
    assert delay.status == "untested"
    assert abs(delay.value + 1.5) < 0.6
    assert delay.df == 5 and 0 < delay.se < 1
    assert (
        result.idiosyncratic_fraction > 0.8
        if latent == "idiosyncratic"
        else result.idiosyncratic_fraction < 0.2
    )
    r = result.report()
    np.testing.assert_allclose(sum(r["modality_share"].values()), 1.0)
    for m, ev in r["total_explained_variance"].items():
        assert ev == pytest.approx(r["explained_variance"][m][0])
        assert ev > 0
    paths = result.infer_latent()["run"]
    assert set(paths["idiosyncratic"]) == set(data)
    assert paths["shared"].shape == (len(paths["times"]), 1)
    if latent != "partial":
        inactive = paths["shared"] if latent == "idiosyncratic" else paths["idiosyncratic"]["s1"]
        assert not inactive.any()
        if latent == "shared":
            assert r["synchrony"]["total_shared"] == 1
        else:
            assert abs(r["synchrony"]["total_shared"]) < 0.3
    else:
        assert 0 < r["synchrony"]["total_shared"] < 1
        assert np.linalg.norm(paths["idiosyncratic"]["s1"]) > 0


@pytest.mark.parametrize("accelerated", [False, True])
@pytest.mark.parametrize("estimator", [WhittleEstimator, GPAlign])
def test_scan_in_processes_matches_threads(estimator, accelerated, monkeypatch):
    from multimodalsrm.bayesian import whittle

    design = gaussian_design(dt=2.0)
    data = simulate(design, 15, participants=3, factors=1, duration=120)
    options = dict(noise="white", **spec(design, 1))
    calls = []

    run = whittle.ordered_tasks

    def counted(function, tasks, workers):
        calls.append(function)
        return run(function, tasks, workers)

    fits = []
    monkeypatch.setattr(whittle, "ordered_tasks", counted)
    # An accelerator host evaluates the scan points in one batched call, and
    # the workers only run the optimizers. The path is the same on a CPU.
    monkeypatch.setattr(whittle, "_accelerated", lambda: accelerated)
    monkeypatch.setattr(whittle, "worker_count", lambda n_jobs, tasks: tasks)
    task = whittle._remote_scan_task if accelerated else whittle._scan_task
    for threshold in (10**9, 0):
        monkeypatch.setattr(whittle, "SCAN_PROCESSES", threshold)
        fits.append(estimator(**options).fit(data, uncertainty="none"))
        if threshold:
            assert not calls
    assert calls and set(calls) == {task}
    threads, processes = fits
    np.testing.assert_allclose(processes.objective, threads.objective, rtol=1e-10)
    np.testing.assert_allclose(processes.x, threads.x, rtol=1e-5, atol=1e-6)


def test_batched_scan_reports_a_failed_evaluation(monkeypatch):
    from multimodalsrm.bayesian import whittle
    from multimodalsrm.bayesian.whittle_likelihood import CoherentWhittle

    design = gaussian_design(dt=2.0)
    data = simulate(design, 15, participants=3, factors=1, duration=120)
    original = CoherentWhittle.pinned_batch_value_gradient

    def failing(self, indices):
        function, calls = original(self, indices), [0]

        def evaluate(*arguments):
            calls[0] += 1
            if calls[0] > 3:
                raise FloatingPointError("the batch failed")
            return function(*arguments)

        return evaluate

    monkeypatch.setattr(CoherentWhittle, "pinned_batch_value_gradient", failing)
    monkeypatch.setattr(whittle, "SCAN_PROCESSES", 0)
    monkeypatch.setattr(whittle, "_accelerated", lambda: True)
    monkeypatch.setattr(whittle, "worker_count", lambda n_jobs, tasks: tasks)
    with pytest.raises(FloatingPointError, match="the batch failed"):
        GPAlign(noise="white", **spec(design, 1)).fit(data, uncertainty="none")


def test_batched_scan_admits_every_worker_at_once(monkeypatch):
    """With a backlog of one, workers that connected together were refused."""
    from multimodalsrm.bayesian import whittle

    backlogs, listener = [], whittle.Listener

    def recorded(*args, backlog=1, **kwargs):
        backlogs.append(backlog)
        return listener(*args, backlog=backlog, **kwargs)

    data = simulate(gaussian_design(dt=2.0), 15, participants=3, factors=1, duration=120)
    model = GPAlign(noise="white", **spec(gaussian_design(dt=2.0), 1))._compile(data)
    monkeypatch.setattr(whittle, "Listener", recorded)
    monkeypatch.setattr(whittle, "SCAN_PROCESSES", 0)
    monkeypatch.setattr(whittle, "_accelerated", lambda: True)
    monkeypatch.setattr(whittle, "worker_count", lambda n_jobs, tasks: tasks)
    model.fit(data, uncertainty="none")
    assert backlogs and min(backlogs) > max(len(grid) for grid in model.scans.values())


def test_joint_posterior_and_rotation():
    design = gaussian_design()
    data = simulate(design, 6, participants=3, duration=80)
    model = GPAlign(latent="partial", noise="white", **spec(design))._compile(data)
    result = model.fit(data, uncertainty="none")
    assert np.isnan(result.peak_delay["slow"].se)
    paths = result.infer_latent()["run"]
    # Condition the shared and individual components together in observation
    # space at a non-edge bin, independently of the latent-space elimination.
    lik, _ = result._posterior
    st = lik.struct["run"]
    x = jnp.asarray(result.x[: lik.n])
    W, b, noise = [np.asarray(a) for a in lik.problem.arrays(x)[:3]]
    W = W.reshape(-1, 2)[st.keys]
    j = 3
    gain, power = [np.asarray(a) for a in lik._latent_moments(st, x)]
    owner = lik.owner[st.key_group]
    block = np.empty(len(owner), int)
    for i, rows in enumerate(st.members):
        block[rows] = i
    q = result.idiosyncratic_fraction
    F = W * gain[block, j, None] / power[j]
    H = np.hstack([F] + [F * (owner == i)[:, None] for i in range(3)])
    C = np.diag(np.repeat([1 - q, q, q, q], 2) * power[j])
    y = st.J[:, j] - b[st.keys] * st.window[:, j]
    V = H @ C @ H.conj().T + np.diag(noise[st.key_group])
    expected = C @ H.conj().T @ np.linalg.solve(V, y)
    covariance = C - C @ H.conj().T @ np.linalg.solve(V, H @ C)
    powers = (np.diag(covariance).real + np.abs(expected) ** 2).reshape(4, 2).sum(axis=1)
    edges = ((j - 0.5) / (st.N * st.dt0), (j + 0.5) / (st.N * st.dt0))
    fraction = result.report({"bin": edges})["bands"]["bin"]["total_shared"]
    assert fraction == pytest.approx(powers[0] / (powers[0] + powers[1:].mean()))
    observed = np.hstack([paths["shared"], *paths["idiosyncratic"].values()])
    np.testing.assert_allclose(np.fft.fft(observed, axis=0, norm="ortho")[j], expected, atol=1e-9)
    angle = 0.76
    c, s = np.cos(angle), np.sin(angle)
    v = result.x.copy()
    rotated = result.loadings @ [[c, -s], [s, c]]
    v[: rotated.size] = rotated.ravel()
    other = replace(result, loadings=rotated, x=v)
    a = result.report()
    b = other.report()
    assert a["total_explained_variance"] == pytest.approx(b["total_explained_variance"])
    assert np.diff(a["synchrony"]["shared"])[0] <= 0
    for first, second in [(a["synchrony"], b["synchrony"])] + [
        (a["bands"][m], b["bands"][m]) for m in a["bands"]
    ]:
        assert first["total_shared"] == pytest.approx(second["total_shared"])
        np.testing.assert_allclose(first["shared"] + first["idiosyncratic"], 1.0)
    assert np.isnan(result.report({"outside": (2, 3)})["bands"]["outside"]["total_shared"])
    with pytest.raises(ValueError, match="edges"):
        result.report({"empty": (0.3, 0.3)})


def test_reversal_screen_recovers_a_wrong_orientation():
    design = gaussian_design(dt=2.0)
    data = simulate(design, 15, participants=6, factors=1)
    model = GPAlign(latent="shared", noise="white", **spec(design, 1))._compile(data)
    fit = model.fit(data, uncertainty="none")
    p, lik = model.problem, model.likelihood
    # Start the sign check at a deliberately reversed endpoint.
    x = fit.x.copy()
    for i, (_, m, _) in enumerate(p.keys):
        if m != p.anchor[1]:
            x[i] *= -1
    u = np.r_[p.to_unconstrained(x[: lik.n]), x[lik.n :]]
    wrong = dict(
        u=u, objective=float(lik.value_gradient(u, lik.data)[0]), failed=False, settled=True
    )
    result = model._orient(lik, lik.data, p.initial, wrong, [], screen=True)
    assert result["relative_updates"] == ["slow"]
    assert result["objective"] == pytest.approx(fit.objective, abs=1e-4)
    assert result["relative_restarts"] < result["relative_checks"]


def test_conditional_fit_matches_integrated_likelihood():
    from multimodalsrm import DilatedDoubleGamma
    from multimodalsrm._conditional_timing import _marginal, _predictors

    rng = np.random.default_rng(432)
    fast = np.arange(256) * 0.1
    slow = fast[3::21]
    x = rng.normal(size=(5, len(fast), 4))
    y = rng.normal(size=(5, len(slow), 7))
    project = _predictors(x, y, fast, slow, 1.5, DilatedDoubleGamma())
    theta = np.array([0.6, 0.2])
    z = project(theta)
    # Scale observations to keep the variance optimum away from zero.
    z *= 2
    loss, grad, influence, weight = _marginal(z)
    assert 0 < weight < 1
    var = weight / (1 - weight)
    rng = np.random.default_rng(15)
    r = rng.normal(size=len(slow) - 1)
    r /= np.linalg.norm(r)
    # Orthogonal observations cancel in the likelihood ratio.
    C = np.eye(len(r)) + var * np.outer(r, r)
    observed = r[:, None] * z[:, 0].ravel()
    expected = 0.5 * (
        observed.shape[1] * np.linalg.slogdet(C)[1]
        + (observed * (np.linalg.solve(C, observed) - observed)).sum()
    )
    assert loss == pytest.approx(expected)
    delta = 1e-5 * np.eye(2)
    fd = [
        (_marginal(2 * project(theta + d))[0] - _marginal(2 * project(theta - d))[0]) / 2e-5
        for d in delta
    ]
    np.testing.assert_allclose(grad, fd, atol=1.0e-6)

    # Participant weights also change the empirical prior variance.
    def score(w):
        level = np.average((z[:, 0] ** 2).mean(1), weights=w)
        return -(1 - 1 / level) * np.einsum("n,np,njp->j", w, z[:, 0], z[:, 1:])

    for j, d in enumerate(1e-5 * np.eye(len(z))):
        np.testing.assert_allclose(influence[j], (score(1 + d) - score(1 - d)) / 2e-5, atol=1.0e-6)
    assert _marginal(z * 0.01)[-1] == 0


def test_conditional_hrf_on_simultaneous_recordings():
    from multimodalsrm import DilatedDoubleGamma, Identity, Response
    from multimodalsrm.bayesian import BayesianPriors, Prior, hrf_priors
    from multimodalsrm.lags import peak_delay

    from .test_bayesian_whittle import modality

    truth = DilatedDoubleGamma(peak_scale=1.1, lag=0.4)
    design = dict(
        a=modality(Identity(), 5, 0.5, dt=0.1), b=modality(truth, 32, 0.12, dt=2.1, start=0.4)
    )
    data = {
        str(i): simulate(design, 45 + i, participants=1, factors=1, duration=126)["s0"]
        for i in range(6)
    }
    responses = dict(a=Response(Identity(), estimate=False), b=Response.hrf())
    priors = BayesianPriors(noise=Prior.lognormal(0.0, 1.0), filters=hrf_priors(responses))
    model = GPAlign(
        n_factors=1, responses=responses, priors=priors, latent="idiosyncratic"
    )._compile(data)
    result = model.fit_conditional(data)
    assert result.peak_delay.status == "untested"
    assert result.peak_delay.value == peak_delay(result.kernel)
    assert abs(result.peak_delay.value - peak_delay(truth)) < 0.5
    assert 0 < result.loading_weight < 1
    assert 0 < result.peak_delay.se < 1
    rng = np.random.default_rng(1)
    rotated = {}
    for s, runs in data.items():
        views = {}
        for name, series in runs["run"].items():
            p = series.values.shape[1]
            Q = np.linalg.qr(rng.normal(size=(p, p)))[0]
            views[name] = TimeSeries(2 * series.values @ Q, series.times)
        rotated[s] = {"run": views}
    other = model.fit_conditional(rotated, uncertainty="robust")
    assert other.peak_delay.value == pytest.approx(result.peak_delay.value)
    assert other.peak_delay.df == 5
    assert 0 < other.peak_delay.se < 1
    assert other.loading_weight == pytest.approx(result.loading_weight)
    series = rotated["1"]["run"]["a"]
    rotated["1"]["run"]["a"] = TimeSeries(series.values, series.times + 0.01)
    with pytest.raises(ValueError, match="regular grids"):
        model.fit_conditional(rotated)
    with pytest.raises(ValueError, match="idiosyncratic factor"):
        GPAlign(n_factors=1, responses=responses, priors=priors, latent="shared").fit_conditional(
            data
        )

    # Concentrate all target energy far above the response passband.
    high = {}
    for name, runs in data.items():
        series = runs["run"]["b"]
        values = (-1.0) ** np.arange(len(series.times))[:, None]
        high[name] = {
            "run": dict(
                a=runs["run"]["a"],
                b=TimeSeries(np.broadcast_to(values, series.values.shape), series.times),
            )
        }
    absent = model.fit_conditional(high)
    assert absent.loading_weight == 0
    assert absent.kernel is None
    assert absent.peak_delay.status == "no loading variance"
    assert np.isnan(absent.peak_delay.value)


def _paired_data(seed, shared=False, n=6):
    from scipy.ndimage import gaussian_filter1d

    rng = np.random.default_rng(seed)
    drives = gaussian_filter1d(rng.normal(size=(n, 160)), 1.5)
    if shared:
        drives[:] = drives[0]
    data = {}
    for i, row in enumerate(drives):
        signals = {"A": row[16:-16], "B": gaussian_filter1d(row, 1.25)[6:-26]}
        data[str(i)] = {
            m: TimeSeries(
                signal[:, None] * rng.normal(size=3) + 0.2 * rng.normal(size=(128, 3)),
                np.arange(128),
            )
            for m, signal in signals.items()
        }
    return data


def test_pairing_permutations_and_lag_scan():
    data = _paired_data(0)
    result = evaluate_pairing(data, "A", "B")
    assert result.exact and result.permutations == 720
    assert result.p == 1 / 720
    assert result.peak_lag == 10
    # The same permutation applies across runs. Duplicating a run cannot
    # increase the number of independent participants.
    twice = {s: {"first": views, "second": views} for s, views in reversed(data.items())}
    reverse = evaluate_pairing(twice, "B", "A")
    assert reverse.p == result.p and reverse.peak_lag == -10
    np.testing.assert_allclose(reverse.lag_profile[::-1], result.lag_profile, atol=1e-12)


def test_pairing_with_private_low_rank_structure():
    rng = np.random.default_rng(245)

    def private(p):
        values = rng.normal(size=(80, 2)) @ rng.normal(size=(2, p))
        return TimeSeries(values + 0.1 * rng.normal(size=values.shape), np.arange(80))

    data = {i: {"A": private(9), "B": private(8)} for i in range(6)}
    result = evaluate_pairing(data, "A", "B", max_lag=5)
    assert result.p == 453 / 720
    assert abs(result.peak_lag) <= 5


def test_pairing_respects_roster_and_feature_rotations():
    data = _paired_data(27, n=9)
    result = evaluate_pairing(data, "A", "B", seed=12)
    rng = np.random.default_rng(53)
    for views in data.values():
        y = views["B"]
        rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        views["B"] = TimeSeries(7 * y.values @ rotation, y.times)
    other = evaluate_pairing(dict(reversed(data.items())), "A", "B", seed=12)
    assert not result.exact and result.permutations == 1000
    assert other.p == result.p
    np.testing.assert_allclose(other.lag_profile, result.lag_profile, atol=1e-12)


def test_pairing_requires_coincident_clocks_and_residuals():
    data = _paired_data(0)
    with pytest.raises(ValueError, match="lag window"):
        evaluate_pairing(data, "A", "B", max_lag=65)
    with pytest.raises(ValueError, match="rank"):
        evaluate_pairing(data, "A", "B", rank=0)
    view = data["0"]["A"]
    data["0"]["A"] = TimeSeries(view.values, view.times + 0.2)
    with pytest.raises(ValueError, match="coincident"):
        evaluate_pairing(data, "A", "B")
    for views in data.values():
        views["A"] = TimeSeries(view.values[:, :1], view.times)
    with pytest.raises(ValueError, match="residual"):
        evaluate_pairing(data, "A", "B")


def test_wide_scan_and_joint_endpoint_selection():
    from multimodalsrm import Gaussian, Identity, Response
    from multimodalsrm.bayesian import BayesianPriors, Prior

    data = _paired_data(0)
    model = GPAlign(
        n_factors=1,
        noise="white",
        reference="A",
        latent="partial",
        length_scale=3.0,
        responses={
            "A": Response(Identity(), estimate=False),
            "B": Response(Gaussian(width=1.25), bounds={"lag": (-15, 15), "width": (0.25, 4)}),
        },
        priors=BayesianPriors(
            noise=Prior.lognormal(-0.5, 1),
            loading_sd=1.0,
            filters={"B": {"lag": Prior.normal(0.0, 8.0), "width": Prior.lognormal(0.0, 0.8)}},
        ),
    )._compile(data)
    paired = model.fit(data, uncertainty="none")
    assert model.test_pairing(data)["B"].p == 1 / 720
    template = Gaussian(lag=10, width=1.25)
    designs = {s: {"run-01": {"B": np.arange(128)[:, None]}} for s in data}
    checked = model.test_pairing(data, templates={"B": template}, designs=designs)
    assert checked["B"] == evaluate_pairing(data, "A", "B", template=template, designs=designs)
    with pytest.raises(ValueError, match="per estimated target"):
        model.test_pairing(data, templates={})
    with pytest.raises(TypeError, match="pairing"):
        model.fit(data, pairing=True)
    assert paired.peak_delay["B"].status == "untested"
    # Six people with independent drives. The joint fit and the idiosyncratic
    # endpoint are within two nats of each other here (three other seeds choose
    # the joint fit at 0.91 to 0.95), so only the size of the fraction is fixed.
    assert paired.idiosyncratic_fraction > 0.9
    assert paired.search["objectives"]["idiosyncratic_start"] > paired.objective + 100
    together = _paired_data(1, shared=True)
    shared = model.fit(together, uncertainty="robust")
    assert model.test_pairing(together)["B"].p > 0.05
    assert shared.peak_delay["B"].status == "untested"
    assert shared.idiosyncratic_fraction == 0
    assert shared.search["objectives"]["shared_start"] > shared.objective + 100
    assert shared.peak_delay["B"].df == 5
    for fit, modes in [(paired, ("idiosyncratic", "partial")), (shared, ("shared",))]:
        assert fit.latent in modes
        assert fit.search["requested"] == "partial"
        assert fit.objective == min(fit.search["objectives"].values())
        assert abs(fit.peak_delay["B"].value - 10) < 0.2
        assert (
            abs(fit.report()["synchrony"]["total_idiosyncratic"] - fit.idiosyncratic_fraction) < 0.3
        )


def test_pairing_preserves_shared_regression_under_reassignment():
    from scipy.ndimage import gaussian_filter1d

    from multimodalsrm import Gaussian

    rng = np.random.default_rng(0)
    data, raw, designs = {}, {}, {}
    for i in range(11):
        z = gaussian_filter1d(rng.normal(size=(160, 12)), 2, axis=0)
        q = np.linalg.qr(z)[0]
        designs[i] = {"r": {"A": z, "B": z}}
        data[i], raw[i] = {"r": {}}, {"r": {}}
        for m in "AB":
            x = rng.normal(size=(160, 24))
            raw[i]["r"][m] = TimeSeries(x, np.arange(160))
            data[i]["r"][m] = TimeSeries(x - q @ (q.T @ x), np.arange(160))

    # Independent views bear the same person's regression fingerprint.
    assert evaluate_pairing(data, "A", "B").p == 0.001
    options = dict(template=Gaussian(width=1.3), designs=designs)
    result = evaluate_pairing(data, "A", "B", **options)
    replay = evaluate_pairing(dict(reversed(raw.items())), "A", "B", **options)
    assert result.exact and result.permutations == 2**4 * 6
    assert result.p == replay.p == 0.25
    np.testing.assert_allclose(result.pc_excess, replay.pc_excess)
    np.testing.assert_allclose(result.ridge_excess, replay.ridge_excess)
    with pytest.raises(ValueError, match="template"):
        evaluate_pairing(raw, "A", "B", designs=designs)
    designs[0]["r"]["B"] = z[:-1]
    with pytest.raises(ValueError, match="one row"):
        evaluate_pairing(data, "A", "B", **options)


def test_template_pairing_native_clocks_and_multiple_runs():
    from multimodalsrm import Gaussian

    data = _paired_data(2, n=11)
    template = Gaussian(lag=10, width=1.25)
    for views in data.values():
        y = views["B"]
        views["B"] = TimeSeries(y.values[1::2], y.times[1::2])
    got = evaluate_pairing(data, "A", "B", template=template)
    assert got.p == 1 / 96
    identical = {s: {**v, "B": data["0"]["B"]} for s, v in data.items()}
    assert evaluate_pairing(identical, "A", "B", template=template).p == 1
    assert got.pc_excess > 0 and got.ridge_excess > 0
    twice = {s: {"first": v, "second": v} for s, v in data.items()}
    assert evaluate_pairing(twice, "A", "B", template=template) == got
    with pytest.raises(ValueError, match="rank"):
        evaluate_pairing(data, "A", "B", template=template, rank=2)
    with pytest.raises(ValueError, match="match"):
        evaluate_pairing(data, "A", "B", template=template, designs={})
    with pytest.raises(ValueError, match="residual"):
        evaluate_pairing(data, "A", "B", template=Gaussian(lag=200, width=1))


def test_template_pairing_large_roster():
    from multimodalsrm import Gaussian

    data = _paired_data(28, n=36)
    template = Gaussian(lag=10, width=1.25)
    result = evaluate_pairing(data, "A", "B", template=template)
    assert not result.exact and result.permutations == 10000
    assert result.p <= 0.05
    assert result == evaluate_pairing(data, "A", "B", template=template)


def test_default_posthoc_synchrony_and_independent_rotations():
    design = gaussian_design(dt=2.0)
    data = simulate(design, 32, participants=4, duration=128)
    fit = GPAlign(noise="white", **spec(design)).fit(data, uncertainty="none")
    assert fit.latent == "idiosyncratic"
    assert fit.idiosyncratic_fraction == 1
    assert fit.spectrum["family"] == "single"
    report = fit.report()
    assert set(report["rotation"]) == set(data)
    assert report["synchrony"]["total_shared"] > 0.65
    power = report["synchrony"]["power"]
    np.testing.assert_allclose(sum(b["power"] for b in report["bands"].values()), power)
    for band in report["bands"].values():
        np.testing.assert_allclose(sum(band["modality_share"].values()), 1.0)
        assert band["total_power"] == pytest.approx(band["power"].sum())
    # Each individual loading matrix can be rotated separately.
    w = fit.loadings.copy()
    for j, person in enumerate(data):
        angle = (1 + j) * 0.46
        c, s = np.cos(angle), np.sin(angle)
        rows = [key[0] == person for key in fit.keys]
        w[rows] = w[rows] @ [[c, -s], [s, c]]
    rotated = replace(fit, x=np.r_[w.ravel(), fit.x[w.size :]], loadings=w)
    second = rotated.report()
    for name, a in report["bands"].items():
        b = second["bands"][name]
        np.testing.assert_allclose(a["power"], b["power"], rtol=1e-8)
        np.testing.assert_allclose(a["shared"], b["shared"], rtol=1e-8)
        for view in design:
            np.testing.assert_allclose(a["modality_share"][view], b["modality_share"][view])
    empty = fit.report({"empty": (1.0, 2.0)})["bands"]["empty"]
    assert np.isnan(empty["total_shared"]) and np.isnan(empty["modality_share"]["fast"]).all()


def test_alias_attenuation_in_report():
    from multimodalsrm._alignment_report import _individual_spectra

    # Two standardized aliases per frequency. Cross transfer includes
    # off-diagonal attenuation products beyond the base reliability.
    z = np.ones((17, 4, 1), complex)
    transfer = np.array([[0.5, 0.1], [0.6, 0.2], [0.4, 0.3]])
    rows = {j: transfer.reshape(3, 1, 2, 1) for j in range(1, 17)}
    runs = {"run": (z, None, None, rows)}
    axes, result = _individual_spectra(runs, {"run": np.arange(1, 17)}, np.ones((3, 1, 1)))
    shared, total = result["run"]
    pairs = sum(a @ b for i, a in enumerate(transfer) for j, b in enumerate(transfer) if i != j)
    np.testing.assert_allclose(shared, 6 / pairs)
    np.testing.assert_allclose(total, 3 / transfer[:, 0].sum())
    np.testing.assert_allclose(abs(axes), 1)


def test_spectrum_line_names_family_lengths_ranges_and_edges():
    from multimodalsrm.gp_align import _spectrum_line

    wide = dict(
        family="two_lengths",
        parts=("short", "long"),
        lengths=[0.751, 6.0],
        variances=[0.4, 0.6],
        learned=True,
        ranges=[[0.75, 3.0], [3.0, 24.0]],
    )
    assert _spectrum_line(wide) == (
        "latent spectrum (Matérn-3/2): two lengths: short 0.75 s "
        "in 0.75-3 s (at range edge), share 0.40; long 6.00 s in 3-24 s, share 0.60, "
        "learned"
    )
    fixed = dict(family="single", parts=("latent",), lengths=[3.0], variances=[1.0], learned=False)
    assert _spectrum_line(fixed) == ("latent spectrum (Matérn-3/2): one length 3.00 s, fixed")
    parts = dict(
        family="by_part",
        parts=("shared", "idiosyncratic"),
        lengths=[9.0, 1.0],
        variances=[0.5, 0.5],
        learned=True,
        ranges=[[0.75, 12.0], [0.75, 12.0]],
    )
    line = _spectrum_line(parts)
    assert "shared 9.00 s in 0.75-12 s, share 0.50" in line
    assert "idiosyncratic 1.00 s in 0.75-12 s, share 0.50" in line
    assert "edge" not in line
    unknown = dict(wide, lengths=[np.nan, np.nan])
    assert _spectrum_line(unknown).endswith("not estimated without a common direction")


def test_default_spectrum_and_length_options():
    from multimodalsrm.bayesian import Prior
    from multimodalsrm.bayesian.gp_hyperparameters import LENGTH_SCALE

    design = gaussian_design(dt=2.0)
    data = simulate(design, 64, participants=3, factors=1, duration=96)
    options = dict(n_factors=1, responses={"fast": "identity", "slow": "hrf"}, noise="white")

    # Without length_scale: two learned lengths, the short one
    # from the shortest resolvable length (here the 1 s clock) to 3 s.
    model = GPAlign(**options)._compile(data)
    assert model.spectrum == "two_lengths" and model.problem.length_scale == 3.0
    np.testing.assert_array_equal(model.likelihood.length_ranges(), [[1.0, 3.0], [3.0, 24.0]])
    fit = model.fit(data, uncertainty="none")
    spectrum = fit.spectrum
    assert spectrum["family"] == "two_lengths" and spectrum["parts"] == ("short", "long")
    assert spectrum["learned"] and sum(spectrum["variances"]) == pytest.approx(1.0)
    assert "two lengths" in fit.summary()

    # One learned length.
    model = GPAlign(length_scale="single", **options)._compile(data)
    prior = model.problem.length_scale_prior
    assert (prior.family, prior.lower, prior.upper) == ("uniform", 1.0, 20.0)
    fit = model.fit(data, uncertainty="none")
    spectrum = fit.spectrum
    assert spectrum["learned"] and spectrum["parts"] == ("latent",)
    np.testing.assert_array_equal(spectrum["ranges"], [[1.0, 20.0]])
    assert 1.0 < spectrum["lengths"][0] < 20.0
    assert spectrum["lengths"][0] == pytest.approx(model.problem.gp_length_scale(fit.x))
    assert f"length {spectrum['lengths'][0]:.2f} s in 1-20 s" in fit.summary()
    # A length resting on its range is listed with the other bounds.
    i = model.problem.names.index(LENGTH_SCALE)
    x = np.array(fit.x)
    x[i] = model.problem.bounds[i][0]
    assert "spectrum length[latent]=1" in model._bounds(x, {})[0]

    # The shortest resolvable length is the finest sampling interval, no lower
    # than 0.75 s and no lower than half the widest Gaussian response width.
    # It raises the default centre to twice itself.
    for fast, lower in [(2.0, 2.0), (0.25, 0.75)]:
        clocks = dict(design, fast=dict(design["fast"], dt=fast))
        other = simulate(clocks, 1, participants=3)
        assert (
            GPAlign(length_scale="single", **options)
            ._compile(other)
            .problem.length_scale_prior.lower
            == lower
        )
        mixed = GPAlign(**options)._compile(other)
        centre = max(3.0, 2 * lower)
        assert mixed.problem.length_scale == centre
        np.testing.assert_array_equal(
            mixed.likelihood.length_ranges(),
            [[max(lower, centre / 4), centre], [centre, 8 * centre]],
        )
    gaussian = {k: v for k, v in spec(design, 1).items() if k != "length_scale"}
    other = GPAlign(noise="white", length_scale="single", **gaussian)._compile(data)
    assert other.problem.length_scale_prior.lower == GAUSSIAN["width"][0][1] / 2

    # A number fixes one length, and a Prior learns one length as given.
    fixed = GPAlign(length_scale=3.0, **options)._compile(data)
    assert fixed.spectrum == "single" and fixed.problem.length_scale == 3.0
    assert fixed.problem.length_scale_prior is None
    result = fixed.fit(data, uncertainty="none")
    assert not result.spectrum["learned"] and result.spectrum["ranges"] is None
    assert "one length 3.00 s, fixed" in result.summary()
    given = Prior.uniform(2.5, 6.0)
    model = GPAlign(length_scale=given, **options)._compile(data)
    assert model.spectrum == "single" and model.problem.length_scale_prior is given

    # The partial model defaults to one length per part.
    model = GPAlign(latent="partial", **options)._compile(data)
    assert model.spectrum == "by_part" and model.likelihood.spectrum_parts == (
        "shared",
        "idiosyncratic",
    )

    with pytest.raises(ValueError, match="length_scale must be"):
        GPAlign(length_scale="multiple", **options)
    for given in ("single", Prior.uniform(2.5, 6.0)):
        with pytest.raises(ValueError, match="needs a fixed length_scale"):
            GPAlign(length_scale=given, **options)._compile(data).fit_conditional(data)

    # spectrum= written for 0.4 keeps working with a warning.
    with pytest.warns(FutureWarning, match="length_scale=3.0"):
        model = GPAlign(spectrum="single", **options)._compile(data)
    assert model.spectrum == "single" and model.problem.length_scale == 3.0
    assert model.problem.length_scale_prior is None
    with pytest.warns(FutureWarning, match="two_matern"):
        model = GPAlign(spectrum="two_matern", length_scale=4.0, **options)
    assert model.spectrum == "two_lengths"
    with pytest.raises(ValueError, match="use length_scale"):
        GPAlign(spectrum="other", **options)


def _default_spectrum_cases():
    """Data and options for each option the default two-length spectrum meets."""
    hrf = dict(responses={"fast": "identity", "slow": "hrf"}, noise="white")
    labels = np.repeat(["x", "y", "z"], [3, 1, 8])
    design = gaussian_design(dt=2.0)
    slow_only = dict(design, fast=dict(design["fast"], dt=2.0))
    gaussian = {k: v for k, v in spec(design, 1).items() if k != "length_scale"}
    return {
        "across_subject": (_buried_pair(4), dict(hrf, cross_modal_coupling="across_subject")),
        "aligned": (
            _buried_pair(4),
            dict(
                hrf,
                cross_modal_coupling="across_subject",
                within_modality_alignment={"slow": labels},
            ),
        ),
        "within_subject": (_spatial_data(8), dict(hrf, cross_modal_coupling="within_subject")),
        "private": (_spatial_data(8), dict(hrf, private={"slow": 1})),
        "shared_across": (
            _buried_pair(4),
            dict(hrf, latent="shared", cross_modal_coupling="across_subject"),
        ),
        "two_factors": (
            simulate(design, 64, participants=3, factors=2, duration=96),
            dict(hrf, n_factors=2),
        ),
        "two_runs": (
            {
                s: {"a": runs["run"], "b": runs["run"]}
                for s, runs in simulate(design, 65, participants=3, factors=1, duration=96).items()
            },
            dict(hrf),
        ),
        "slow_clocks": (
            simulate(slow_only, 66, participants=3, factors=1, duration=96),
            dict(gaussian, noise="white"),
        ),
    }


@pytest.mark.parametrize(
    "case",
    [
        "across_subject",
        "aligned",
        "within_subject",
        "private",
        "shared_across",
        "two_factors",
        "two_runs",
        "slow_clocks",
    ],
)
def test_default_spectrum_meets_every_option(case):
    data, options = _default_spectrum_cases()[case]
    options = dict({"n_factors": 1}, **options)
    model = GPAlign(**options)._compile(data)
    assert model.spectrum == "two_lengths"
    fit = model.fit(data, uncertainty="none")
    assert fit.spectrum["family"] == "two_lengths" and fit.spectrum["learned"]
    assert len(fit.spectrum["lengths"]) == 2 and sum(fit.spectrum["variances"]) == pytest.approx(1)
    assert "two lengths" in fit.summary()
    if case == "slow_clocks":
        # Half the widest Gaussian width (3 s) is the shortest length, so the
        # centre is 6 s and the 2 s clocks are refined to resolve 3 s.
        np.testing.assert_array_equal(fit.spectrum["ranges"], [[3.0, 6.0], [6.0, 48.0]])
        assert model.likelihood.struct["run"].refinement == 2
    if fit.common_rank != 0:
        assert np.isfinite(fit.peak_delay["slow"].value)
        assert np.isfinite(fit.report()["synchrony"]["total_shared"])


def _narrow_gaussian_spec(design):
    """spec() with the Gaussian width bounded by 2.5 s and the default latent lengths."""
    options = spec(design, 1)
    del options["length_scale"]
    slow = options["responses"]["slow"]
    options["responses"] = dict(
        options["responses"], slow=replace(slow, bounds=dict(slow.bounds, width=(0.5, 2.5)))
    )
    return options


@pytest.mark.parametrize("latent", ["shared", "idiosyncratic"])
def test_mixed_spectra_for_shared_and_idiosyncratic_latents(latent):
    design = gaussian_design(dt=2.0)
    data = simulate(design, 64, participants=3, factors=1, duration=96)
    options = _narrow_gaussian_spec(design)
    fit = GPAlign(noise="white", latent=latent, **options).fit(data, uncertainty="none")
    lengths, weights = fit.spectrum["lengths"], fit.spectrum["variances"]
    assert sum(weights) == pytest.approx(1.0) and fit.spectrum["learned"]
    low, high = 1.25, 24.0
    assert low <= lengths[0] <= 3.0 <= lengths[1] <= high
    np.testing.assert_allclose(fit.spectrum["ranges"], [[low, 3.0], [3.0, high]])
    lik, _ = fit._posterior
    st = lik.struct["run"]
    x = jnp.asarray(fit.x[: lik.n])
    extra = lik.extras(jnp.asarray(fit.x[lik.n :]))
    actual = lik._latent_moments(st, x, extra)
    for j, array in enumerate(actual):
        expected = sum(
            v * lik._component_moments(st, x, length)[j] for length, v in zip(lengths, weights)
        )
        np.testing.assert_allclose(array, expected)
    assert np.isfinite(fit.peak_delay["slow"].value)
    assert np.isfinite(fit.report()["synchrony"]["total_shared"])
    summary = fit.summary()
    assert f"in {low:.3g}-3 s" in summary and f"in 3-{high:.3g} s" in summary


def test_two_lengths_covariance_fit_and_reconstruction():
    design = gaussian_design(dt=2.0)
    data = simulate(design, 64, participants=3, factors=1, duration=96)
    options = _narrow_gaussian_spec(design)
    model = GPAlign(noise="white", **options)._compile(data)
    fit = model.fit(data, uncertainty="robust")
    lengths, weights = fit.spectrum["lengths"], fit.spectrum["variances"]
    assert lengths[0] < 3 < lengths[1]
    assert sum(weights) == pytest.approx(1.0)
    assert np.isfinite(fit.peak_delay["slow"].se)
    lik, runs = fit._posterior
    st = lik.struct["run"]
    assert st.dt0 <= 0.75
    x = jnp.asarray(fit.x[: lik.n])
    extra = lik.extras(jnp.asarray(fit.x[lik.n :]))
    actual = lik._latent_moments(st, x, extra)
    for j, array in enumerate(actual):
        expected = sum(
            v * lik._component_moments(st, x, length)[j] for length, v in zip(lengths, weights)
        )
        np.testing.assert_allclose(array, expected)
    assert np.isfinite(fit.report()["synchrony"]["total_shared"])
    assert np.isfinite(runs["run"][0]).all()


def test_pooling_integrates_spreads_and_recovers_exact_pooling():
    from multimodalsrm._response_pooling import _integrate

    lag = np.linspace(-2, 2, 65)
    scale = np.linspace(-0.5, 0.5, 51)
    centers = np.linspace(-0.7, 0.7, 18)[:, None, None]
    for varied in (False, True):
        ll = -0.5 * ((lag[None, :, None] - varied * centers) / 0.1) ** 2
        ll = ll - 0.5 * (scale / 0.035) ** 2
        x, cov, sd, zero = _integrate(ll, lag, scale, 0.0, False)
        np.testing.assert_allclose(x[0], [0.0, 1.0], atol=1e-10)
        assert zero[1] > 0.95
        assert np.all(np.diagonal(cov, axis1=1, axis2=2) > 0)
        if varied:
            assert 0.30 < sd[0] < 0.60
            assert zero[0] < 0.01
            assert np.max(abs(x[1:, 0] - centers.ravel())) < 0.08
        else:
            assert sd[0] < 0.02
            assert zero[0] > 0.95


def test_hierarchical_native_surface_and_reconstruction():
    design = gaussian_design(dt=2.0)
    data = simulate(design, 13, participants=5, factors=1, duration=100)
    options = spec(design, factors=1)
    r = options["responses"]["slow"]
    options["responses"]["slow"] = replace(r, bounds=dict(width=(1.0, 3.0), lag=(-3.0, 1.0)))
    options.update(noise="white", response_delay="partial")
    model = GPAlign(**options)._compile(data)
    fit = model.fit(data, uncertainty="robust")
    assert set(fit.individual_peak_delay) == set(data)
    assert fit.peak_delay["slow"].df == 4
    assert np.isfinite(fit.peak_delay["slow"].se)
    assert fit.hessian["method"] == "conditional influence"
    assert set(fit.spread["slow"]) == {"lag", "log_scale"}
    for name in data:
        personal = fit.individual_peak_delay[name]["slow"]
        assert personal.value == fit.individual_kernels[name]["slow"].lag
        assert personal.se > 0
    lik = model.likelihood
    grid = model._pool.grid[:: len(model._pool.grid) // 3]
    logs = model._pool.surface(fit.x, lik.data, grid).sum(1)
    direct = []
    for point in grid:
        v = fit.x.copy()
        v[[model.free["slow", q] for q in ("lag", "width")]] = point
        direct.append(
            lik._run_nll(jnp.array(v[: lik.n]), jnp.array(v[lik.n :]), "run", lik.data["run"], None)
        )
    constant = 0.5 * lik.struct["run"].count * np.log(2 * np.pi)
    np.testing.assert_allclose(logs, constant - np.array(direct), rtol=1e-10)
    post, runs = fit._posterior
    for j, name in enumerate(data):
        v = fit.x.copy()
        for q in ("lag", "width"):
            v[model.free["slow", q]] = getattr(fit.individual_kernels[name]["slow"], q)
        z, _, f = post.drive_posterior(v, "run", 1.0)
        np.testing.assert_allclose(runs["run"][0][:, j + 1], z[:, j + 1], atol=1e-10)
        np.testing.assert_allclose(runs["run"][2][:, :, j], f[:, :, j], atol=1e-10)
    assert np.isfinite(fit.report()["synchrony"]["total_shared"])
    with pytest.raises(ValueError, match="response_delay"):
        model.fit_conditional(data)
    with pytest.raises(ValueError, match="idiosyncratic"):
        GPAlign(latent="partial", **options)._compile(data)
    with pytest.raises(ValueError, match="response_delay"):
        GPAlign(**dict(options, response_delay="idiosyncratic"))._compile(data)


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_phase_selection_with_larger_private_directions(rank):
    from scipy.ndimage import gaussian_filter1d

    design = gaussian_design()
    rng = np.random.default_rng(32)
    data = {}
    for i in range(12):
        shared = gaussian_filter1d(rng.standard_normal((256, rank)), 1.5, axis=0)
        views = {}
        for name in design:
            z = (
                shared
                if name == "fast"
                else np.roll(gaussian_filter1d(shared, 1.65, axis=0), 2, axis=0)
            )
            private = gaussian_filter1d(rng.standard_normal(256), 1.5) * 5
            y = np.column_stack([private, z, rng.normal(size=(256, 3 - rank)) * 0.12])
            y = y @ np.linalg.qr(rng.normal(size=(4, 4)))[0]
            views[name] = TimeSeries(y, np.arange(256))
        data[str(i)] = views
    model = GPAlign(**spec(design, 1))._compile(data)
    result = model.select_rank(data)
    assert result.rank == rank
    if rank:
        assert result.directions[rank] == (1, 1)
    assert set(result.scores[1]) == set(data)
    other = model.select_rank(dict(reversed(data.items())))
    assert other.rank == rank
    for k in result.scores:
        assert other.scores[k] == pytest.approx(result.scores[k], abs=1e-9)
    with pytest.raises(ValueError, match="idiosyncratic"):
        GPAlign(latent="shared", **spec(design, 1)).select_rank(data)


def test_personal_hrfs_with_two_timescales():
    from multimodalsrm import DilatedDoubleGamma, Identity, Response
    from multimodalsrm.bayesian import BayesianPriors, Prior, hrf_priors
    from multimodalsrm.lags import peak_delay

    from .test_bayesian_whittle import modality

    design = dict(
        a=modality(Identity(), 2, 0.35, dt=1.0),
        b=modality(DilatedDoubleGamma(), 2, 0.25, dt=2.0, start=0.4),
    )
    data = {
        str(i): simulate(design, 508 + i, participants=1, factors=1, duration=96)["s0"]
        for i in range(4)
    }
    responses = dict(
        a=Response(Identity(), estimate=False),
        b=Response.hrf(bounds={"lag": (-1, 1), "peak_scale": (0.7, 1.3)}),
    )
    priors = BayesianPriors(noise=Prior.lognormal(0.0, 1.0), filters=hrf_priors(responses))
    fit = GPAlign(
        n_factors=1,
        responses=responses,
        priors=priors,
        response_delay="partial",
        noise="white",
    ).fit(data)
    assert np.isfinite(fit.peak_delay["b"].se)
    assert fit.peak_delay["b"].value == peak_delay(fit.kernels["b"])
    for person in data:
        assert fit.individual_peak_delay[person]["b"].value == peak_delay(
            fit.individual_kernels[person]["b"]
        )
    assert np.isfinite(fit.report()["bands"]["low"]["power"]).all()


def test_one_rotating_direction_can_explain_a_pair_of_pcs():
    from scipy.ndimage import gaussian_filter1d

    rng = np.random.default_rng(80)
    design = gaussian_design()
    data = {}
    for i in range(18):
        z = gaussian_filter1d(rng.standard_normal((320, 3)), 1.8, axis=0)
        views = {}
        for j, m in enumerate(design):
            pair = z[:, [0, 1 + j]]
            if j:
                pair = np.roll(gaussian_filter1d(pair, 1.65, axis=0), 2, axis=0)
            views[m] = TimeSeries(pair @ np.linalg.qr(rng.normal(size=(2, 2)))[0], np.arange(320))
        data[str(i)] = views
    result = GPAlign(**spec(design, 1)).select_rank(data)
    assert result.rank == 1
    assert sum(result.scores["rotated"].values()) > sum(result.scores[2].values())


def _spatial_data(seed, *, coupled=True):
    from scipy.ndimage import gaussian_filter1d

    rng = np.random.default_rng(seed)
    data = {}
    for i in range(5):
        drive, other, private = gaussian_filter1d(rng.normal(size=(3, 128)), 1.5)
        slow = gaussian_filter1d(drive if coupled else other, 1.3)[::2]
        fast = np.outer(drive, [2, -2, 1, -1, 0])
        target = np.outer(slow, [2, -2, 1, -1]) + 4 * private[::2, None]
        data[str(i)] = {
            "run": {
                "fast": TimeSeries(fast + 0.2 * rng.normal(size=fast.shape), np.arange(128.0)),
                "slow": TimeSeries(
                    target + 0.2 * rng.normal(size=target.shape), np.arange(0.0, 128.0, 2.0)
                ),
            }
        }
    return data


def test_spatial_maps_reuse_and_empty_rank():
    data = _spatial_data(8)
    model = GPAlign(
        **spec(gaussian_design(dt=2.0)),
        noise="white",
        private={"slow": 1},
        cross_modal_coupling="within_subject",
    )._compile(data)
    result = model.fit(data, uncertainty="none")
    assert result.common_rank == 1
    assert abs(result.peak_delay["slow"].value) < 0.5
    report = result.report()
    assert report["common_rank"] == 1
    assert report["synchrony"]["power"][1] == 0
    assert np.isfinite(report["synchrony"]["total_power"])
    assert list(report["private"]["lengths"]) == ["slow"]
    for person in data:
        rows = [key[:2] == (person, "slow") for key in result.keys]
        private = report["private"]["loadings"][person, "slow"]
        assert private.shape == (4, 1)
        assert abs(private.mean()) > 0.5
        np.testing.assert_allclose(private.T @ result.loadings[rows], 0, atol=1e-10)
        np.testing.assert_array_equal(result.loadings[rows, 1], 0)
    # Reusing the estimator must recompute the maps on the new data.
    null = model.fit(_spatial_data(28, coupled=False), uncertainty="none")
    assert null.common_rank == 0
    np.testing.assert_array_equal(null.loadings, 0)
    assert null.peak_delay["slow"].status == "no common direction"
    assert np.isnan(null.peak_delay["slow"].value)
    assert null.report()["synchrony"]["total_power"] == 0
    assert null.spectrum["lengths"].tolist() == [3.0]
    # A learned length has nothing to learn from without a common direction.
    options = dict(spec(gaussian_design(dt=2.0)), length_scale=None)
    learned = GPAlign(
        **options, noise="white", private={"slow": 1}, cross_modal_coupling="within_subject"
    ).fit(_spatial_data(28, coupled=False), uncertainty="none")
    assert learned.common_rank == 0 and learned.spectrum["learned"]
    assert np.isnan(learned.spectrum["lengths"]).all()
    assert "not estimated without a common direction" in learned.summary()


def test_private_likelihood_matches_unrestricted_noise_on_orthogonal_maps():
    from multimodalsrm.bayesian.whittle_likelihood import CoherentWhittle

    data = _spatial_data(9)
    model = GPAlign(**spec(gaussian_design(dt=2.0)), private={"slow": 1, "fast": 1})._compile(data)
    lik = model.likelihood
    d, _, _ = lik.spatial_data(data, lik.data)
    row = d["run"]
    e = lik.start_extras()
    rng = np.random.default_rng(51)
    x = model.problem.initial.copy()
    x[: lik.nk * lik.K] = rng.normal(size=lik.nk * lik.K)
    w = lik.project(jnp.asarray(x), row)
    np.testing.assert_allclose(lik.project(w, row), w, atol=1e-12)
    other = CoherentWhittle(model.problem, "lowrank_ou", latent="idiosyncratic", taper=lik.taper)
    extra = other.start_extras()
    extra[other.slices["V"]] = sum(v[:, 0] for v in row["private"].values())
    expected = other.nll_physical(w, jnp.asarray(extra), other.data)
    actual = lik.nll_physical(jnp.asarray(x), jnp.asarray(e), d)
    assert float(actual) == pytest.approx(float(expected), abs=1e-8)
    v = jnp.asarray(np.r_[x, e])
    assert float(lik._weighted_nll(v, d, jnp.ones(lik.people))) == pytest.approx(float(actual))


def test_spatial_options():
    data = _spatial_data(4)
    opt = spec(gaussian_design(dt=2.0))
    for private in ({"other": 1}, {"fast": 0}, {"slow": True}, {"slow": 1.5}):
        with pytest.raises(ValueError, match="positive integer"):
            GPAlign(private=private, **opt)._compile(data)
    for option, message in (
        (dict(noise="lowrank_ou"), "diag_ou"),
        (dict(latent="partial"), "idiosyncratic"),
    ):
        with pytest.raises(ValueError, match=message):
            GPAlign(private={"fast": 1}, **option, **opt)._compile(data)
    with pytest.raises(ValueError, match="feature count"):
        GPAlign(private={"slow": 3}, **opt).fit(data)


def test_individual_block_covariance_matches_dense_solve():
    from multimodalsrm.bayesian.whittle import _WhittleFit

    design = gaussian_design(dt=2.0)
    data = simulate(design, 36, participants=3, duration=80)
    model = GPAlign(noise="white", **spec(design))._compile(data)
    fit = model.fit(data, uncertainty="robust")
    assert fit.hessian["method"] == "participant blocks"
    d = model.likelihood.data
    dense, _ = _WhittleFit._covariance(model, fit.x, d, robust=True)
    np.testing.assert_allclose(fit.covariance, dense, rtol=1e-7, atol=1e-10)
    expected, _ = _WhittleFit._covariance(model, fit.x, d)
    actual, _ = model._covariance(fit.x, d)
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-10)


def _buried_pair(seed, *, independent=False):
    """A common feature below five stronger, unrelated directions per view."""
    from scipy.ndimage import gaussian_filter1d

    rng = np.random.default_rng(seed)
    data = {}
    for i in range(12):
        fast, other = gaussian_filter1d(rng.normal(size=(2, 128)), 1.5)
        slow = gaussian_filter1d(other if independent else fast, 1.5)[::2]
        views = {}
        for name, drive, step in [("fast", fast, 1), ("slow", slow, 2)]:
            private = np.linalg.qr(rng.normal(size=(11, 5)))[0]
            y = 0.12 * rng.normal(size=(len(drive), 12))
            y[:, 0] += drive
            y[:, 1:] += 2 * rng.normal(size=(len(drive), 5)) @ private.T
            views[name] = TimeSeries(y, step * np.arange(len(y)))
        data[str(i)] = {"run": views}
    return data


def test_pooled_cross_modal_recovers_buried_pair_and_refuses_independence():
    data = _buried_pair(4)
    options = spec(gaussian_design(dt=2.0))
    model = GPAlign(
        **options, noise="white", private={"slow": 2}, cross_modal_coupling="across_subject"
    )._compile(data)
    result = model.fit(data, uncertainty="none")
    report = result.report()
    assert report["common_rank"] == 1
    screen = report["spatial_screen"]
    assert screen["p_value"] == 0.01
    assert screen["templates"]["fast"]["family"] == "Identity"
    assert screen["fitted"]["templates"]["slow"]["parameters"] == result.kernels["slow"].parameters
    assert screen["rank"] == screen["fitted"]["rank"] == result.common_rank
    assert "p_value" not in screen["fitted"]
    assert screen["singular_values"][0] > screen["threshold"] > screen["singular_values"][1]
    for person in data:
        np.testing.assert_array_equal(report["rotation"][person], np.eye(2))
        for view in ("fast", "slow"):
            rows = [k[:2] == (person, view) for k in result.keys]
            w = result.loadings[rows]
            assert abs(w[0, 0]) > 0.85 * np.linalg.norm(w[:, 0]) > 0
            np.testing.assert_array_equal(w[:, 1], 0)
            if view == "slow":
                private = result.private_loadings[person, view]
                np.testing.assert_allclose(private.T @ w, 0, atol=1e-10)

    null = model.fit(_buried_pair(4, independent=True), uncertainty="none")
    assert null.report()["spatial_screen"]["p_value"] > 0.01
    assert null.common_rank == 0
    assert "fitted" not in null.report()["spatial_screen"]
    np.testing.assert_array_equal(null.loadings, 0)
    assert null.peak_delay["slow"].status == "no common direction"


def _locked_pair(seed):
    """One drive for everyone below five stronger, unrelated directions per view."""
    from scipy.ndimage import gaussian_filter1d

    rng = np.random.default_rng(seed)
    common = gaussian_filter1d(rng.normal(size=128), 1.5)
    data = {}
    for i in range(12):
        views = {}
        for name, drive, step in [
            ("fast", common, 1),
            ("slow", gaussian_filter1d(common, 1.5)[::2], 2),
        ]:
            private = np.linalg.qr(rng.normal(size=(11, 5)))[0]
            y = 0.12 * rng.normal(size=(len(drive), 12))
            y[:, 0] += drive
            y[:, 1:] += 2 * rng.normal(size=(len(drive), 5)) @ private.T
            views[name] = TimeSeries(y, step * np.arange(len(y)))
        data[str(i)] = {"run": views}
    return data, common


def test_shared_drive_on_pooled_lines():
    data, common = _locked_pair(4)
    options = dict(**spec(gaussian_design(dt=2.0)), noise="white")

    def track(fit):
        latent = fit.infer_latent()["run"]
        z = latent["shared"][:, 0]
        if fit.latent == "idiosyncratic":
            z = np.mean(list(latent["idiosyncratic"].values()), 0)[:, 0]
        return abs(np.corrcoef(np.interp(np.arange(128), latent["times"], z), common)[0, 1])

    fit = GPAlign(**options, latent="shared", cross_modal_coupling="across_subject").fit(
        data, uncertainty="none"
    )
    assert fit.latent == "shared" and fit.common_rank == 1
    assert fit.peak_delay["slow"].status == "untested"
    assert abs(fit.peak_delay["slow"].value) < 0.2
    first = []
    for person in data:
        for view in ("fast", "slow"):
            w = fit.loadings[[k[:2] == (person, view) for k in fit.keys]]
            assert abs(w[0, 0]) > 0.85 * np.linalg.norm(w[:, 0]) > 0
            np.testing.assert_array_equal(w[:, 1], 0)
            first.append(w[0, 0])
    # One drive for everyone: the fitted amplitudes share a sign.
    assert abs(np.sign(first).sum()) == len(first)
    # Without the spatial restriction the shared drive follows the
    # stronger unrelated directions. Averaged personal drives are noisier.
    assert track(fit) > 0.95
    assert track(
        GPAlign(**options, cross_modal_coupling="across_subject").fit(data, uncertainty="none")
    ) < track(fit)
    assert track(GPAlign(**options, latent="shared").fit(data, uncertainty="none")) < 0.5

    for unsupported in (
        dict(latent="shared", cross_modal_coupling="within_subject"),
        dict(latent="shared", cross_modal_coupling="across_subject", private={"slow": 2}),
        dict(latent="partial", cross_modal_coupling="across_subject"),
    ):
        with pytest.raises(ValueError, match="except"):
            GPAlign(**options, **unsupported)._compile(data)


def test_pooled_maps_ignore_time_origin_across_people():
    from multimodalsrm._spatial_factors import _directions, _pooled_directions

    data = _buried_pair(4)
    model = GPAlign(**spec(gaussian_design(dt=2.0)))._compile(data)
    args = (model.problem, {}, 2)
    assert _directions(data, *args)[2] == 0
    original, _, first = _pooled_directions(data, *args)
    # Apply a different circular shift to each person in both modalities.
    shifted = {}
    for i, (name, runs) in enumerate(reversed(data.items())):
        shifted[name] = {
            "run": {
                m: TimeSeries(np.roll(x.values, i * (2 if m == "fast" else 1), axis=0), x.times)
                for m, x in runs["run"].items()
            }
        }
    moved, _, second = _pooled_directions(shifted, *args)
    assert first["paired_rank"] == second["paired_rank"] == 1
    assert first["spatial_screen"]["p_value"] == second["spatial_screen"]["p_value"]
    for person in data:
        a, b = [(person, m) for m in ("fast", "slow")]
        np.testing.assert_allclose(original[a] @ original[b].T, moved[a] @ moved[b].T, atol=1e-10)


def test_pooled_requires_matching_features_and_enough_people():
    data = _buried_pair(2)
    options = spec(gaussian_design(dt=2.0))
    for dropped in ("yes", True, "pooled", "anchored", "operator"):
        with pytest.raises(ValueError, match="cross_modal_coupling"):
            GPAlign(**options, cross_modal_coupling=dropped)._compile(data)
    with pytest.raises(ValueError, match="eight participants"):
        GPAlign(**options, cross_modal_coupling="across_subject").fit(dict(list(data.items())[:7]))
    x = data["1"]["run"]["fast"]
    data["1"]["run"]["fast"] = TimeSeries(x.values[:, :-1], x.times)
    with pytest.raises(ValueError, match="matching feature counts"):
        GPAlign(**options, cross_modal_coupling="across_subject").fit(data)


def test_pooled_screen_uses_all_directions_and_predicts_from_other_people():
    from multimodalsrm._spatial_factors import _pooled_lines, _pooled_rank

    maps = np.tile(np.diag([1.0, 0.98, 0.1]), (12, 1, 1))
    screen = _pooled_rank({(0, 1): maps}, 3)
    np.testing.assert_allclose(screen["singular_values"], [1, 0.98, 0.1])
    assert 0.1 < screen["threshold"] < 0.98
    # The held-out person's own axis must not reach their map: it could hold
    # nothing but noise that agrees with the starting response.
    maps[1:, 2, 2] = 0
    maps[0] = np.diag([0, 0, 20])
    a, b = next(_pooled_lines({(0, 1): maps}, 2))
    for line in (a, b):
        np.testing.assert_allclose(line[2], 0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(line, axis=0), 1)


def test_pooled_fit_warns_if_final_kernel_loses_the_pair(monkeypatch):
    from multimodalsrm import Gaussian

    model = GPAlign(
        **spec(gaussian_design(dt=2.0)),
        noise="white",
        cross_modal_coupling="across_subject",
    )
    data = _buried_pair(4)
    model._compile(data)
    # Force an incompatible endpoint. The screen and optimizer still use
    # the original data and starting response.
    kernel = model._kernel
    monkeypatch.setattr(
        model, "_kernel", lambda m, x: Gaussian(1, 10) if m == "slow" else kernel(m, x)
    )
    fit = model.fit(data, uncertainty="none")
    screen = fit.report()["spatial_screen"]
    assert screen["rank"] == fit.common_rank == 1
    assert screen["fitted"]["rank"] == 0
    assert screen["warning"] == "no common direction at fitted response"
    assert screen["warning"] in fit.peak_delay["slow"].status


@pytest.mark.parametrize("people", [11, 22])
def test_pooled_rank_distinguishes_weaker_pairs_from_noise(people):
    from multimodalsrm._spatial_factors import _pooled_rank

    rng = np.random.default_rng(42)
    noise = rng.normal(scale=0.03, size=(people, 5, 4))
    for k in (1, 2, 3):
        maps = noise.copy()
        maps[:, :k, :k] += np.diag([1, 0.3, 0.12][:k])
        screen = _pooled_rank({(0, 1): maps}, 3)
        assert screen["rank"] == k
        assert screen["extra_threshold"] < 0.12 < screen["threshold"]
        first = _pooled_rank({(0, 1): maps}, 1)
        assert first["rank"] == 1 and first["extra_threshold"] is None
        assert screen["p_value"] == first["p_value"]


def test_pooled_rank_does_not_turn_roundoff_into_extra_pairs():
    from multimodalsrm._spatial_factors import _pooled_rank

    maps = np.tile(np.outer([1.0, 2.0, 3.0], [2.0, 3.0, 5.0]), (12, 1, 1))
    assert _pooled_rank({(0, 1): maps}, 3)["rank"] == 1


def test_pooled_fit_keeps_three_unequal_pairs():
    from scipy.ndimage import gaussian_filter1d

    data = _buried_pair(4)
    rng = np.random.default_rng(199)
    for person in data.values():
        fast = gaussian_filter1d(rng.normal(size=(128, 2)), 1.5, axis=0)
        slow = gaussian_filter1d(fast, 1.5, axis=0)[::2]
        for m, drive in [("fast", fast), ("slow", slow)]:
            ts = person["run"][m]
            values = ts.values.copy()
            values[:, 1:3] = drive * [0.39, 0.28] + 0.12 * rng.normal(size=drive.shape)
            person["run"][m] = TimeSeries(values, ts.times)

    options = spec(gaussian_design(dt=2.0), factors=3)
    fit = GPAlign(**options, noise="white", cross_modal_coupling="across_subject").fit(
        data, uncertainty="none"
    )
    screen = fit.report()["spatial_screen"]
    assert screen["extra_threshold"] < screen["singular_values"][2] < screen["threshold"]
    assert fit.common_rank == screen["fitted"]["rank"] == 3
    assert (np.linalg.norm(fit.loadings, axis=0) > 0).all()


def test_ridge_spectrum_uses_one_metric_across_runs_and_handles_wide_features():
    from multimodalsrm._spatial_factors import POWER, ridge_spectrum

    rng = np.random.default_rng(52)
    filters = [np.ones(3), np.array([1j, 2j])]
    for width in (5, 55):
        runs = [rng.normal(size=(rows, width)) for rows in (10, 6)]
        actual = ridge_spectrum(runs, filters, 12)
        gram = np.concatenate(runs).T @ np.concatenate(runs)
        ridge = np.trace(gram) / 12
        power, axes = np.linalg.eigh(gram + ridge * np.eye(width))
        transform = (axes * power**-POWER) @ axes.T
        expected = np.concatenate(
            [
                np.fft.rfft(x @ transform, axis=0)[1 : len(h) + 1] * h[:, None] / np.sqrt(len(x))
                for x, h in zip(runs, filters)
            ]
        )
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def _parcel_roster():
    """Identical population profiles, independent time bases and native feature orders."""
    from scipy.linalg import helmert

    rng = np.random.default_rng(113)
    labels = np.repeat(np.arange(6), [1, 2, 3, 1, 1, 4])
    p = len(labels)
    b = rng.normal(size=p)
    for g in np.unique(labels):
        b[labels == g] -= b[labels == g].mean()
    b /= np.linalg.norm(b)
    # The paired line is an eigenvector. The remaining modes determine
    # full-rank parcel profiles without looking at the reference view.
    maps = rng.normal(size=(p, p)) @ (np.eye(p) - np.outer(b, b))
    data, partitions, truth, rotations = {}, {}, {}, {}
    t = np.arange(64)
    for i in range(12):
        person = str(i)
        waves = np.column_stack(
            [np.ones(len(t)), np.cos(2 * np.pi * t / 16), np.sin(2 * np.pi * t / 16)]
        )
        phase = rng.uniform(0, 2 * np.pi)
        drive = np.cos(2 * np.pi * t / 16 + phase)
        basis = np.linalg.qr(np.column_stack([waves, rng.normal(size=(len(t), p))]))[0][:, 3:]
        y = np.outer(drive, b) + basis @ maps
        native = np.eye(p)
        for g in np.unique(labels):
            mask = labels == g
            q = mask.sum()
            if not i or q == 1:
                continue
            if i % 2:
                r = np.eye(q)[rng.permutation(q)]
            else:
                h = helmert(q)
                r = h.T @ np.linalg.qr(rng.normal(size=(q - 1, q - 1)))[0] @ h + 1 / q
            native[np.ix_(mask, mask)] = r
        order = rng.permutation(p) if i else np.arange(p)
        native = native[:, order]
        partitions[person] = labels[order]
        rotations[person] = native
        truth[person] = native.T @ b
        data[person] = {
            "run": dict(fast=TimeSeries(drive[:, None], t), slow=TimeSeries(y @ native, t))
        }
    return data, {"slow": partitions}, truth, rotations


def test_pooled_connectivity_in_native_coordinates():
    data, align, truth, rotations = _parcel_roster()
    options = dict(
        **spec(gaussian_design(), 1), noise="white", cross_modal_coupling="across_subject"
    )
    model = GPAlign(**options, within_modality_alignment=align, private={"slow": 1})._compile(data)
    fit = model.fit(data, uncertainty="none")
    report = fit.report()
    assert fit.common_rank == 1
    info = report["alignment"]
    assert info["reference"] == "0" and info["iterations"] == 4
    assert info["before"] < info["after"] == pytest.approx(1.0)
    assert info["parcels"][2]["size"] == 3
    transform = fit.alignment
    registered = {}
    for person in data:
        views = data[person]["run"]
        native = views["slow"].values
        aligned = transform.to_aligned(person, native)
        registered[person] = {"run": dict(views, slow=TimeSeries(aligned, views["slow"].times))}
        np.testing.assert_allclose(aligned, native @ rotations[person].T, atol=1e-10)
        np.testing.assert_array_equal(transform.transforms[person][0], [[1]])
        rows = [k[:2] == (person, "slow") for k in fit.keys]
        w = fit.loadings[rows, 0]
        assert abs(w @ truth[person]) / np.linalg.norm(w) == pytest.approx(1.0)
        np.testing.assert_allclose(w @ fit.private_loadings[person, "slow"], 0, atol=1e-10)
        np.testing.assert_allclose(fit.x[: len(fit.keys)][rows], w)
    # Run the original pipeline on explicitly transformed data.
    baseline = GPAlign(**options, private={"slow": 1})._compile(data)
    assert baseline.fit(data, uncertainty="none").common_rank == 0
    manual = baseline.fit(registered, uncertainty="none")
    assert fit.objective == pytest.approx(manual.objective, rel=1e-7)
    a = fit.infer_latent()["run"]["idiosyncratic"]
    b = manual.infer_latent()["run"]["idiosyncratic"]
    for person in data:
        np.testing.assert_allclose(a[person], b[person], atol=1e-4)
    expected = manual.report()["spatial_screen"]
    for s, t in [
        (report["spatial_screen"], expected),
        (report["spatial_screen"]["fitted"], expected["fitted"]),
    ]:
        np.testing.assert_allclose(s["singular_values"], t["singular_values"], atol=1e-8)

    # Changing only EEG must leave the fitted fMRI transformations alone.
    rng = np.random.default_rng(43)
    for runs in data.values():
        ts = runs["run"]["fast"]
        spec_fast = np.fft.rfft(ts.values, axis=0)
        spec_fast[1:-1] *= np.exp(2j * np.pi * rng.random((len(spec_fast) - 2, 1)))
        runs["run"]["fast"] = TimeSeries(np.fft.irfft(spec_fast, axis=0), ts.times)
    null = model.fit(data, uncertainty="none")
    assert null.common_rank == 0
    assert null.report()["alignment"] == info
    for person in data:
        for g, rotation in transform.transforms[person].items():
            np.testing.assert_array_equal(null.alignment.transforms[person][g], rotation)


def test_coupled_fits_do_not_depend_on_run_order():
    first, second = _buried_pair(4), _buried_pair(5)
    for person in second:
        views = second[person]["run"]
        # A shorter second run: different window and sample counts.
        second[person]["run"] = {
            m: TimeSeries(v.values[: len(v.values) * 3 // 4], v.times[: len(v.times) * 3 // 4])
            for m, v in views.items()
        }
    options = dict(
        **spec(gaussian_design(dt=2.0)), noise="white", cross_modal_coupling="across_subject"
    )
    values = []
    for order in ((first, "a"), (second, "b")), ((second, "b"), (first, "a")):
        data = {p: {name: d[p]["run"] for d, name in order} for p in first}
        model = GPAlign(**options)._compile(data)
        lik, problem = model.likelihood, model.problem
        assert list(lik.struct) == [name for _, name in order]
        d, _, _ = lik.spatial_data(data, lik.data)
        x = problem.initial.copy()
        x[: lik.nk * lik.K] = 0.5
        e = jnp.asarray(lik.start_extras())
        values.append(float(lik.nll_physical(jnp.asarray(x), e, d)))
    assert values[0] == pytest.approx(values[1], rel=1e-12)


def test_alignment_off_is_the_original_pooled_fit():
    options = dict(
        **spec(gaussian_design(dt=2.0)), noise="white", cross_modal_coupling="across_subject"
    )
    data = _buried_pair(4)
    default = GPAlign(**options).fit(data, uncertainty="none")
    explicit = GPAlign(**options, within_modality_alignment=None).fit(data, uncertainty="none")
    assert default.common_rank == explicit.common_rank == 1
    assert default.alignment is explicit.alignment is None
    assert "alignment" not in default.report()
    assert default.objective == explicit.objective
    np.testing.assert_array_equal(default.x, explicit.x)


def test_parcel_options_and_shared_labels():
    from multimodalsrm._parcel_alignment import fit_alignment, parcel_indices

    data = _buried_pair(4)
    options = spec(gaussian_design(dt=2))
    labels = np.repeat(["x", "y", "z"], [3, 1, 8])
    align = {"slow": labels}
    for mode in ("none", "within_subject"):
        with pytest.raises(ValueError, match="across_subject"):
            GPAlign(**options, within_modality_alignment=align, cross_modal_coupling=mode)._compile(
                data
            )
    different = dict.fromkeys(data, labels)
    different["1"] = np.repeat(["x", "y", "z"], [1, 3, 8])
    for change, message in [
        ({"missing": labels}, "recorded modality"),
        ({"slow": labels[:-1]}, "one parcel label"),
        ({"slow": different}, "per parcel"),
        ({"slow": {"0": labels}}, "every participant"),
        ({"slow": labels, "fast": labels}, "one modality"),
    ]:
        with pytest.raises(ValueError, match=message):
            GPAlign(
                **options,
                within_modality_alignment=change,
                cross_modal_coupling="across_subject",
            )._compile(data)
    result = fit_alignment(data, *parcel_indices(data, align))
    reorder = dict(reversed(data.items()))
    other = fit_alignment(reorder, *parcel_indices(reorder, align))
    assert other.diagnostics == result.diagnostics
    for s in data:
        x = data[s]["run"]["slow"].values
        aligned = result.to_aligned(s, x)
        np.testing.assert_array_equal(aligned[:, 3], x[:, 3])
        np.testing.assert_allclose(result.to_native(s, aligned.T), x.T, atol=1e-12)


def test_connectivity_wide_multirun_screen_matches_explicit_alignment():
    from types import SimpleNamespace

    from multimodalsrm import Identity
    from multimodalsrm._parcel_alignment import fit_alignment, parcel_indices
    from multimodalsrm._spatial_factors import _pooled_moments

    rng = np.random.default_rng(79)
    labels = np.repeat(np.arange(4), [1, 3, 5, 67])
    data = {}
    for s in range(8):
        data[s] = {
            j: dict(
                a=TimeSeries(rng.normal(size=(n, len(labels))) + 10 * j, np.arange(n)),
                b=TimeSeries(rng.normal(size=(n, 5)), np.arange(n)),
            )
            for j, n in enumerate([24, 32])
        }
    align = {"a": labels}
    fit = fit_alignment(data, *parcel_indices(data, align))
    assert fit.diagnostics["parcels"][3]["min_rank"] <= 4
    explicit = {}
    for s, runs in data.items():
        explicit[s] = {}
        for j, views in runs.items():
            ts = views["a"]
            explicit[s][j] = dict(views, a=TimeSeries(fit.to_aligned(s, ts.values), ts.times))
    problem = SimpleNamespace(modalities=["a", "b"])
    kernels = dict(a=Identity(), b=Identity())
    _, _, actual = _pooled_moments(data, problem, kernels, fit)
    _, _, expected = _pooled_moments(explicit, problem, kernels)
    np.testing.assert_allclose(actual[0, 1], expected[0, 1], atol=1e-12)


def test_across_subject_delay_does_not_depend_on_the_starting_response():
    # The screen filters each view through the other view's starting response
    # and the directions are then held fixed. Learned from each person's own
    # recording they carried noise that agreed with that response, and this
    # delay sat 0.12 s nearer the default when the fit started there.
    from multimodalsrm import DilatedDoubleGamma, Response
    from multimodalsrm.bayesian.whittle import _matern32, _respond

    truth = DilatedDoubleGamma(peak_scale=1.2, lag=0.5)
    rng = np.random.default_rng(0)
    grid = np.arange(-40.0, 334.0, 0.05)
    maps = {m: rng.normal(size=(8, 1)) * np.sqrt(0.3) for m in ("fast", "slow")}
    data = {}
    for person in range(12):
        latent = _matern32(rng, grid, 3.0, 1)
        runs = {}
        for m, step in (("fast", 0.1), ("slow", 2.1)):
            times = np.arange(round(294 / step)) * step
            signal = latent if m == "fast" else _respond(truth, latent, grid, times)
            signal = np.interp(times, grid, signal[:, 0])[:, None] if m == "fast" else signal
            noise = np.sqrt(0.7) * rng.normal(size=(len(times), 8))
            runs[m] = TimeSeries(signal / signal.std() @ maps[m].T + noise, times)
        data[f"s{person:02d}"] = {"run": runs}

    fits = [
        GPAlign(
            n_factors=1,
            responses={"fast": "identity", "slow": slow},
            cross_modal_coupling="across_subject",
        ).fit(data, uncertainty="none")
        for slow in ("hrf", replace(Response.hrf(), kernel=truth))
    ]
    default, started_at_truth = (f.peak_delay["slow"].value for f in fits)
    assert abs(default - started_at_truth) < 0.01
    screen = fits[0].report()["spatial_screen"]
    # Rank and p-value are those of the prespecified starting responses.
    assert screen["rank"] == 1 and "p_value" in screen and "p_value" not in screen["fitted"]


def test_across_subject_maps_are_learned_again_at_the_fitted_response():
    # Half the slow features answer a second early and half a second late. A
    # map learned through a response favours the features whose timing fits
    # it. Held at the starting response, the maps kept this delay a sixth of
    # the way back to the start: 5.13 s and 5.64 s from onsets 3 s apart.
    from multimodalsrm.bayesian.whittle import _matern32, _respond

    early, late = (DilatedDoubleGamma(lag=lag) for lag in (-1.0, 1.0))
    rng = np.random.default_rng(0)
    grid = np.arange(-40.0, 334.0, 0.05)
    maps = {m: rng.normal(size=(8, 1)) * np.sqrt(0.3) for m in ("fast", "slow")}
    data = {}
    for person in range(12):
        latent = _matern32(rng, grid, 3.0, 1)
        runs = {}
        for m, step in (("fast", 0.1), ("slow", 2.1)):
            times = np.arange(round(294 / step)) * step
            if m == "fast":
                signal = np.interp(times, grid, latent[:, 0])[:, None]
                signal = signal / signal.std() @ maps[m].T
            else:
                a, b = (_respond(k, latent, grid, times) for k in (early, late))
                signal = np.hstack([a / a.std() @ maps[m][:4].T, b / b.std() @ maps[m][4:].T])
            noise = np.sqrt(0.7) * rng.normal(size=(len(times), 8))
            runs[m] = TimeSeries(signal + noise, times)
        data[f"s{person:02d}"] = {"run": runs}

    fits = [
        GPAlign(
            n_factors=1,
            responses={
                "fast": "identity",
                "slow": replace(Response.hrf(), kernel=DilatedDoubleGamma(lag=lag)),
            },
            cross_modal_coupling="across_subject",
        ).fit(data, uncertainty="none")
        for lag in (-1.5, 1.5)
    ]
    started_early, started_late = (f.peak_delay["slow"].value for f in fits)
    assert abs(started_early - started_late) < 0.02
    for fit in fits:
        relearned = fit.search["relearned"]
        assert relearned["settled"] and relearned["passes"] >= 2
        assert relearned["peak_delay"]["slow"][-1] == pytest.approx(fit.peak_delay["slow"].value)


def test_pooled_maps_at_a_moved_delay_match_a_response_that_starts_there():
    # The loop moves the starting responses to the fitted peak delays and keeps
    # their shape. Maps that followed a learned shape as well went back and
    # forth in one recording and ran an undershoot to its bound in another.
    from multimodalsrm._spatial_factors import _pooled_directions

    data = _buried_pair(4)

    def problem(lag):
        slow = replace(Response.hrf(), kernel=DilatedDoubleGamma(lag=lag))
        model = GPAlign(
            n_factors=1,
            responses={"fast": "identity", "slow": slow},
            cross_modal_coupling="across_subject",
        )
        return model._compile(data).problem

    moved, _, _ = _pooled_directions(data, problem(0.0), {}, 1, None, {"slow": 1.5}, 1)
    started, _, _ = _pooled_directions(data, problem(1.5), {}, 1, None, {}, 1)
    still, _, _ = _pooled_directions(data, problem(0.0), {}, 1, None, {}, 1)
    for key in moved:
        np.testing.assert_allclose(moved[key], started[key], atol=1e-10)
    assert any(not np.allclose(moved[key], still[key], atol=1e-3) for key in moved)


def test_within_subject_directions_keep_the_views_relative_signs():
    """With three views each view's directions once took an arbitrary sign, and fits could stay there."""
    from multimodalsrm._spatial_factors import _directions

    data, _ = _four_views(3)
    views = ("eeg", "pupil", "fmri")
    data = {s: {"run": {m: r["run"][m] for m in views}} for s, r in data.items()}
    model = GPAlign(
        n_factors=1,
        noise="white",
        length_scale=3.0,
        responses={"eeg": "identity", "pupil": "pupil", "fmri": "hrf"},
    )._compile(data)
    paired, _, rank = _directions(data, model.problem, {}, 1)
    assert rank == 1
    fit = model.fit(data, uncertainty="none")
    for person in data:
        signs = [np.sign((paired[person, m] * fit.maps[person][m]).sum()) for m in views]
        assert abs(sum(signs)) == 3


def test_across_subject_names_a_recording_of_opposite_polarity():
    data, _ = _four_views(0, people=12)
    data = {s: {"run": {m: r["run"][m] for m in ("eeg", "fmri")}} for s, r in data.items()}
    model = GPAlign(
        n_factors=1,
        noise="white",
        length_scale=3.0,
        cross_modal_coupling="across_subject",
        responses={"eeg": "identity", "fmri": "hrf"},
    )
    fit = model.fit(data, uncertainty="none")
    assert fit.screen["reversed"] == [] and "opposite in sign" not in fit.summary()
    x = data["s4"]["run"]["fmri"]
    data["s4"]["run"]["fmri"] = TimeSeries(-x.values, x.times)
    fit = model.fit(data, uncertainty="none")
    assert fit.screen["reversed"] == [("s4", "fmri", 0)]
    assert "s4 fmri" in fit.summary()


@pytest.mark.parametrize("latent", ["idiosyncratic", "shared"])
def test_length_at_the_edge_of_its_range_keeps_the_intervals(latent):
    from multimodalsrm.bayesian import Prior

    data, truth = _four_views(0)
    data = {s: {"run": {m: r["run"][m] for m in ("eeg", "fmri")}} for s, r in data.items()}
    options = dict(
        n_factors=1, noise="white", latent=latent, responses={"eeg": "identity", "fmri": "hrf"}
    )
    # The latent's length is 3 s, so the fit rests on the lower edge.
    edge = GPAlign(**options, length_scale=Prior.uniform(6.0, 20.0)).fit(data)
    assert any("spectrum length" in hit for hit in edge.search["bounds"])
    fixed = GPAlign(**options, length_scale=6.0).fit(data)
    delay, expected = edge.peak_delay["fmri"], fixed.peak_delay["fmri"]
    assert delay.status == "untested"
    assert delay.value == pytest.approx(expected.value, abs=0.01)
    assert delay.se == pytest.approx(expected.se, rel=0.02)


def test_learned_fit_survives_a_failed_companion(monkeypatch):
    data, truth = _four_views(0)
    data = {s: {"run": {m: r["run"][m] for m in ("eeg", "fmri")}} for s, r in data.items()}
    model = GPAlign(n_factors=1, noise="white", responses={"eeg": "identity", "fmri": "hrf"})
    model._compile(data)
    companion, solve = model._companion(model.likelihood), model._solve
    assert companion is not None

    def failing(lik, d, u, **kwargs):
        fit = solve(lik, d, u, **kwargs)
        return dict(fit, failed=True) if lik is companion else fit

    monkeypatch.setattr(model, "_solve", failing)
    fit = model.fit(data)
    delay = fit.peak_delay["fmri"]
    assert abs(delay.value - truth["fmri"]) < 3.5 * delay.se


def test_single_learned_length_on_slow_clocks():
    rng = np.random.default_rng(0)
    times = np.arange(60) * 30.0
    data = {
        s: {"run": {m: TimeSeries(rng.normal(size=(60, 3)), times) for m in ("eeg", "fmri")}}
        for s in ("a", "b")
    }
    model = GPAlign(
        n_factors=1, length_scale="single", responses={"eeg": "identity", "fmri": "hrf"}
    )._compile(data)
    prior = model.problem.length_scale_prior
    assert (prior.lower, prior.upper) == (30.0, 240.0)


def test_companion_scans_match_in_worker_processes(monkeypatch):
    from multimodalsrm.bayesian import whittle

    if whittle._accelerated():
        pytest.skip("an accelerator batches its scans instead")
    data, _ = _four_views(0, people=3)
    data = {s: {"run": {m: r["run"][m] for m in ("eeg", "fmri")}} for s, r in data.items()}
    options = dict(n_factors=1, noise="white", responses={"eeg": "identity", "fmri": "hrf"})
    threads = GPAlign(**options).fit(data, uncertainty="none")
    monkeypatch.setattr(whittle, "SCAN_PROCESSES", 1)
    model = GPAlign(**options)._compile(data)
    companion = model._companion(model.likelihood)
    assert model._scanned(companion) == "companion"
    assert model._scan_in_processes(companion, np.zeros(3))
    processes = model.fit(data, uncertainty="none")
    assert processes.objective == pytest.approx(threads.objective, abs=1e-6)


def test_fit_leaves_a_ridge_between_two_spectra():
    """Two learned lengths for a latent with one can stop on a ridge, which lost the interval."""
    data, truth = _four_views(0)
    data = {s: {"run": {m: r["run"][m] for m in ("eeg", "fmri")}} for s, r in data.items()}
    model = GPAlign(n_factors=1, noise="white", responses={"eeg": "identity", "fmri": "hrf"})
    model._compile(data)
    lik = model.likelihood
    fit = model.fit(data)
    p, d = model._ready(data)
    u = np.r_[p.to_unconstrained(fit.x[: lik.n]), fit.x[lik.n :]]
    # A quadratic ridge across the weight's coordinate, between minima on both sides.
    value_gradient, hessian = lik.value_gradient, lik.hessian
    centre = u[-1]

    def ridge(w, data):
        value, gradient = value_gradient(w, data)
        z = float(w[-1]) - centre
        return value + 50 * (z**2 - 1) ** 2 - 20 * z, np.asarray(gradient) + np.eye(len(w))[-1] * (
            200 * z * (z**2 - 1) - 20
        )

    def curved(v, data):
        z = float(v[-1]) - centre
        out = np.array(hessian(v, data))
        out[-1, -1] += 50 * (12 * z**2 - 4)
        return out

    lik.value_gradient, lik.hessian = ridge, curved
    start = dict(u=u, objective=ridge(jnp.asarray(u), d)[0], failed=False)
    off = model._leave_ridge(d, start, lik.physical(u))
    assert off["objective"] < start["objective"] - 40
    assert off["u"][-1] - centre == pytest.approx(1.05, abs=0.05)


def _coupled_roster(seed=0, features=(40, 30), signal=0.5, people=8, shared=False):
    """The same maps in everyone, and a second view 6 s later. shared: one drive for all."""
    rng = np.random.default_rng(seed)
    maps = [rng.normal(size=f) for f in features]
    grid = np.arange(-40.0, 210.0, 0.1)
    kernel = DilatedDoubleGamma(lag=1.0)
    lags = np.arange(0.0, 35.0, 0.1)
    response = kernel.evaluate(lags)
    data = {}
    drive = rng.normal(size=len(grid))
    for i in range(people):
        own = drive if shared else rng.normal(size=len(grid))
        x = np.convolve(own, np.exp(-lags / 2.0))[: len(grid)]
        y = np.convolve(x, response)[: len(grid)]
        views = {}
        for m, z, a, dt in (("eeg", x, maps[0], 0.7), ("fmri", y, maps[1], 2.1)):
            t = np.arange(round(210 / dt)) * dt
            v = np.interp(t, grid, z)
            noise = rng.normal(size=(len(t), len(a))) * np.sqrt(1 - signal)
            views[m] = TimeSeries(np.sqrt(signal) * np.outer(v / v.std(), a) + noise, t)
        data[f"p{i}"] = {"run": views}
    return data


@pytest.mark.parametrize("signal", [0.1, 0.5])
def test_pooled_screen_finds_a_strong_common_direction(signal):
    # The full inverse divided the drive's own direction by its variance, so
    # the screen lost a common map precisely when it dominated the recordings.
    fit = GPAlign(
        n_factors=1,
        responses={"eeg": "identity", "fmri": "hrf"},
        cross_modal_coupling="across_subject",
        length_scale=3.0,
    ).fit(_coupled_roster(signal=signal), uncertainty="none")
    assert fit.common_rank == 1
    assert abs(fit.peak_delay["fmri"].value - 6.0) < 0.5


def test_a_wider_onset_range_keeps_the_learned_time_scales():
    responses = {"eeg": "identity", "fmri": Response.hrf(bounds={"lag": (-6.0, 6.0)})}
    model = GPAlign(n_factors=1, responses=responses)
    model._ready(_coupled_roster(people=2))
    assert model.likelihood.spectrum == "two_lengths"


@pytest.mark.parametrize("latent", ["idiosyncratic", "shared", "partial"])
def test_matrix_free_covariance_matches_the_dense_one(monkeypatch, latent):
    from multimodalsrm.bayesian import whittle

    model = GPAlign(n_factors=2, responses={"eeg": "identity", "fmri": "hrf"}, latent=latent)
    _, d = model._ready(_coupled_roster(people=3))
    calls = []
    covariance = whittle._WhittleFit._covariance

    def both(self, v, d, rtol=1e-9, *, robust=False, fixed=()):
        out = []
        for limit in (10**9, 0):
            monkeypatch.setattr(whittle, "DENSE_HESSIAN", limit)
            out.append(covariance(self, v, d, rtol, robust=robust, fixed=fixed))
        calls.append(out)
        return out[0]

    monkeypatch.setattr(GPAlign, "_covariance", both)
    model.fit(_coupled_roster(people=3))
    (dense, info), (free, other) = calls[-1]
    assert info["method"] == "autodiff" and other["method"] == "conjugate gradients"
    assert info["negative"] == other["negative"] == 0
    np.testing.assert_allclose(free, dense, rtol=1e-5)


def test_one_nearly_noiseless_recording_keeps_the_participant_blocks():
    data = _coupled_roster(people=4)
    rng = np.random.default_rng(3)
    t = data["p0"]["run"]["eeg"].times
    # Next to no noise: far more curvature than in the other recordings.
    clean = rng.normal(size=(len(t), 1)) @ rng.normal(size=(1, 40))
    clean = clean + 5e-3 * rng.normal(size=clean.shape)
    data["p0"]["run"]["eeg"] = TimeSeries(clean, t)
    fit = GPAlign(n_factors=1, responses={"eeg": "identity", "fmri": "hrf"}, length_scale=3.0).fit(
        data
    )
    assert fit.hessian == dict(method="participant blocks", dropped=0, negative=0)
    assert np.isfinite(fit.peak_delay["fmri"].se)


def test_warns_when_one_recording_sets_the_shared_latent():
    data = _coupled_roster(signal=0.3, shared=True)
    t = data["p3"]["run"]["eeg"].times
    rng = np.random.default_rng(5)
    # A broken recording: every feature is the same series, next to no noise.
    broken = np.convolve(rng.normal(size=len(t)), np.ones(5) / 5, "same")[:, None]
    broken = broken / broken.std() * np.ones((1, 40)) + 1e-2 * rng.normal(size=(len(t), 40))
    options = dict(
        n_factors=1, responses={"eeg": "identity", "fmri": "hrf"}, latent="shared", length_scale=3.0
    )
    assert GPAlign(**options).fit(data, uncertainty="none").search["dominant"] == []
    data["p3"]["run"]["eeg"] = TimeSeries(broken, t)
    with pytest.warns(UserWarning, match="p3 holds"):
        fit = GPAlign(**options).fit(data, uncertainty="none")
    assert [d[:2] for d in fit.search["dominant"]] == [("p3", "eeg")]
    assert "check p3" in fit.summary()


@pytest.mark.parametrize("shared", [True, False])
def test_warns_when_people_do_not_share_the_time_course(shared):
    import warnings

    model = GPAlign(
        n_factors=1,
        responses={"eeg": "identity", "fmri": "hrf"},
        latent="shared",
        cross_modal_coupling="across_subject",
        length_scale=3.0,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = model.fit(_coupled_roster(seed=2, shared=shared), uncertainty="none")
    warned = any("share this time course" in str(w.message) for w in caught)
    assert warned == (not shared)
    assert bool(fit.search["agreement"]["shared"].any()) == shared
    assert ("no evidence that people share" in fit.summary()) == (not shared)


def test_search_runs_on_one_blas_thread(monkeypatch):
    from threadpoolctl import threadpool_info

    seen = []
    solve = GPAlign._solve

    def spy(self, *args, **kwargs):
        seen.append([i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"])
        return solve(self, *args, **kwargs)

    monkeypatch.setattr(GPAlign, "_solve", spy)
    before = [i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"]
    GPAlign(n_factors=1, responses={"eeg": "identity", "fmri": "hrf"}, length_scale=3.0).fit(
        _coupled_roster(people=2), uncertainty="none"
    )
    assert seen and all(n == 1 for counts in seen for n in counts)
    assert before == [i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"]
