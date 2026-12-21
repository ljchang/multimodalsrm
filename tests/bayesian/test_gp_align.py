"""Simultaneous GP alignment, reconstruction and reporting."""

import inspect
from dataclasses import replace

import numpy as np
import pytest

from multimodalsrm import TimeSeries
from multimodalsrm.bayesian import WhittleEstimator, whittle_estimate
from multimodalsrm.gp_align import GPAlign, evaluate_pairing

from .test_bayesian_whittle import gaussian_design, jnp, simulate, spec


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

    with pytest.raises(ValueError, match='"identity" or "hrf"'):
        GPAlign(n_factors=2, responses={"eeg": "identity", "fmri": "gamma"})._compile(data)
    free = {"eeg": "identity", "fmri": spec(gaussian_design())["responses"]["slow"]}
    with pytest.raises(ValueError, match="priors are required"):
        GPAlign(n_factors=2, responses=free)._compile(data)


def test_require_complete_simultaneous_runs():
    design = gaussian_design()
    data = simulate(design, 1, duration=40)
    views = data["s0"]["run"]
    slow = views.pop("slow")
    with pytest.raises(ValueError, match="every modality"):
        GPAlign(**spec(design))._compile(data)
    views["slow"] = TimeSeries(slow.values, slow.times + 100)
    with pytest.raises(ValueError, match="overlap"):
        GPAlign(**spec(design))._compile(data)
    mask = np.ones_like(slow.values, bool)
    mask[5:20] = False
    views["slow"] = TimeSeries(slow.values, slow.times, mask)
    with pytest.raises(ValueError, match="missing"):
        GPAlign(**spec(design))._compile(data)
    keep = np.r_[0:5, 20 : len(slow.times)]
    views["slow"] = TimeSeries(slow.values[keep], slow.times[keep])
    with pytest.raises(ValueError, match="missing"):
        GPAlign(**spec(design)).fit(data)
    views["slow"] = slow
    del data["s0"]["run"]
    data["s0"]["other"] = views
    with pytest.raises(ValueError, match="same runs"):
        GPAlign(**spec(design))._compile(data)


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
    assert paired.idiosyncratic_fraction == 1
    assert paired.search["objectives"]["idiosyncratic_start"] > paired.objective + 100
    together = _paired_data(1, shared=True)
    shared = model.fit(together, uncertainty="robust")
    assert model.test_pairing(together)["B"].p > 0.05
    assert shared.peak_delay["B"].status == "untested"
    assert shared.idiosyncratic_fraction == 0
    assert shared.search["objectives"]["shared_start"] > shared.objective + 100
    assert shared.peak_delay["B"].df == 5
    for fit, mode in [(paired, "idiosyncratic"), (shared, "shared")]:
        assert fit.latent == mode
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


def test_two_matern_covariance_fit_and_reconstruction():
    design = gaussian_design(dt=2.0)
    data = simulate(design, 64, participants=3, factors=1, duration=96)
    options = spec(design, 1)
    model = GPAlign(noise="white", spectrum="two_matern", **options)._compile(data)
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
    with pytest.raises(ValueError, match="idiosyncratic"):
        GPAlign(latent="partial", spectrum="two_matern", **options)._compile(data)
    with pytest.raises(ValueError, match="spectrum"):
        GPAlign(spectrum="other", **options)._compile(data)
    from multimodalsrm.bayesian import Prior

    learned = dict(options, length_scale=Prior.uniform(3.0, 5.0))
    with pytest.raises(ValueError, match="fixed length_scale"):
        GPAlign(spectrum="two_matern", **learned)._compile(data)
    with pytest.raises(ValueError, match="single"):
        model.fit_conditional(data)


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
        spectrum="two_matern",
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
    args = (model.problem, {}, 2, {"fast": 1, "slow": 1})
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
    screen = _pooled_rank(maps, 3)
    np.testing.assert_allclose(screen["singular_values"], [1, 0.98, 0.1])
    assert 0.1 < screen["threshold"] < 0.98
    # No contribution on the held-out person's unique axis. Copying the
    # template or learning it with this person included would both fail.
    maps[1:, 2, 2] = 0
    maps[0] = np.diag([0, 0, 20])
    a, b = next(_pooled_lines(maps, 2))
    np.testing.assert_allclose(a, 0, atol=1e-12)
    np.testing.assert_allclose(b, 0, atol=1e-12)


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
        screen = _pooled_rank(maps, 3)
        assert screen["rank"] == k
        assert screen["extra_threshold"] < 0.12 < screen["threshold"]
        first = _pooled_rank(maps, 1)
        assert first["rank"] == 1 and first["extra_threshold"] is None
        assert screen["p_value"] == first["p_value"]


def test_pooled_rank_does_not_turn_roundoff_into_extra_pairs():
    from multimodalsrm._spatial_factors import _pooled_rank

    maps = np.tile(np.outer([1.0, 2.0, 3.0], [2.0, 3.0, 5.0]), (12, 1, 1))
    assert _pooled_rank(maps, 3)["rank"] == 1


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
    from multimodalsrm._spatial_factors import ridge_spectrum

    rng = np.random.default_rng(52)
    filters = [np.ones(3), np.array([1j, 2j])]
    for width in (5, 55):
        runs = [rng.normal(size=(rows, width)) for rows in (10, 6)]
        actual = ridge_spectrum(runs, filters, 12)
        gram = np.concatenate(runs).T @ np.concatenate(runs)
        ridge = np.trace(gram) / 12
        transform = np.linalg.inv(gram + ridge * np.eye(width))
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
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_across_subject_delay_does_not_depend_on_the_starting_response():
    # The screen filters each view through the other view's starting response
    # and the directions are then held fixed. Without recomputing them at the
    # fitted response, this delay sat 0.12 s nearer the default response when
    # the fit started there than when it started at the truth.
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
    trace = screen["refinement"]["peak_delay"]["slow"]
    assert screen["refinement"]["settled"] and len(trace) == screen["refinement"]["passes"] + 1
    # The first pass moves the delay away from the default response's 5 s peak.
    assert trace[1] - trace[0] > 0.05
    # Rank and p-value are still those of the prespecified starting responses.
    assert screen["rank"] == 1 and "p_value" in screen and "p_value" not in screen["fitted"]
