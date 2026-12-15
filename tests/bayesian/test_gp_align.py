"""Simultaneous GP alignment, reconstruction and reporting."""

import inspect
from dataclasses import replace

import numpy as np
import pytest

from multimodalsrm import TimeSeries
from multimodalsrm.bayesian import WhittleEstimator, whittle_estimate
from multimodalsrm.gp_align import GPAlign, evaluate_pairing, gp_align

from .test_bayesian_whittle import gaussian_design, jnp, simulate, spec


def test_separate_api():
    for estimator in (WhittleEstimator, whittle_estimate):
        assert "latent" not in inspect.signature(estimator).parameters
    for option in ("coupling", "surrogates", "bootstrap"):
        with pytest.raises(TypeError, match=option):
            gp_align({}, **{option: 1})


def test_require_complete_simultaneous_runs():
    design = gaussian_design()
    data = simulate(design, 1, duration=40)
    views = data["s0"]["run"]
    slow = views.pop("slow")
    with pytest.raises(ValueError, match="every modality"):
        GPAlign(data, **spec(design))
    views["slow"] = TimeSeries(slow.values, slow.times + 100)
    with pytest.raises(ValueError, match="overlap"):
        GPAlign(data, **spec(design))
    mask = np.ones_like(slow.values, bool)
    mask[5:20] = False
    views["slow"] = TimeSeries(slow.values, slow.times, mask)
    with pytest.raises(ValueError, match="missing"):
        GPAlign(data, **spec(design))
    keep = np.r_[0:5, 20 : len(slow.times)]
    views["slow"] = TimeSeries(slow.values[keep], slow.times[keep])
    with pytest.raises(ValueError, match="missing"):
        GPAlign(data, **spec(design)).fit()
    views["slow"] = slow
    del data["s0"]["run"]
    data["s0"]["other"] = views
    with pytest.raises(ValueError, match="same runs"):
        GPAlign(data, **spec(design))


@pytest.mark.parametrize("latent", ["shared", "individual", "joint"])
def test_recovery_and_reporting(latent):
    design = gaussian_design(dt=2.0)
    data = simulate(design, 15, participants=6, factors=1)
    if latent == "individual":
        data = {
            f"s{i}": simulate(design, 80 + i, participants=1, factors=1)["s0"] for i in range(6)
        }
    elif latent == "joint":
        # Inject a smaller person-specific trajectory through the same maps.
        # Each circular shift represents the same delay in both clocks.
        for i, person in enumerate(data.values()):
            for m, y in person["run"].items():
                step = y.times[1] - y.times[0]
                shifted = np.roll(y.values, int(24 * (i + 1) / step), axis=0)
                person["run"][m] = TimeSeries(y.values + 0.35 * shifted, y.times)
    result = gp_align(data, latent=latent, noise="white", robust=True, **spec(design, 1))
    delay = result.peak_delay["slow"]
    assert delay.status == "untested"
    assert abs(delay.value + 1.5) < 0.6
    assert delay.df == 5 and 0 < delay.se < 1
    assert (
        result.individual_fraction > 0.8
        if latent == "individual"
        else result.individual_fraction < 0.2
    )
    r = result.report()
    np.testing.assert_allclose(sum(r["modality_share"].values()), 1.0)
    for m, ev in r["total_explained_variance"].items():
        assert ev == pytest.approx(r["explained_variance"][m][0])
        assert ev > 0
    paths = result.infer_latent()["run"]
    assert set(paths["individual"]) == set(data)
    assert paths["shared"].shape == (len(paths["times"]), 1)
    if latent != "joint":
        inactive = paths["shared"] if latent == "individual" else paths["individual"]["s1"]
        assert not inactive.any()
        assert r["synchrony"]["total_shared"] == float(latent == "shared")
    else:
        assert 0 < r["synchrony"]["total_shared"] < 1
        assert np.linalg.norm(paths["individual"]["s1"]) > 0


def test_joint_posterior_and_rotation():
    design = gaussian_design()
    data = simulate(design, 6, participants=3, duration=80)
    model = GPAlign(data, noise="white", **spec(design))
    result = model.fit(hessian=False)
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
    q = result.individual_fraction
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
    observed = np.hstack([paths["shared"], *paths["individual"].values()])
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
        np.testing.assert_allclose(first["shared"] + first["individual"], 1.0)
    assert np.isnan(result.report({"outside": (2, 3)})["bands"]["outside"]["total_shared"])
    with pytest.raises(ValueError, match="edges"):
        result.report({"empty": (0.3, 0.3)})


def test_reversal_screen_recovers_a_wrong_orientation():
    design = gaussian_design(dt=2.0)
    data = simulate(design, 15, participants=6, factors=1)
    model = GPAlign(data, latent="shared", noise="white", **spec(design, 1))
    fit = model.fit(hessian=False)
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
    model = GPAlign(data, features=1, responses=responses, priors=priors, latent="individual")
    result = model.fit_conditional()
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
    other = model.fit_conditional(rotated, robust=True)
    assert other.peak_delay.value == pytest.approx(result.peak_delay.value)
    assert other.peak_delay.df == 5
    assert 0 < other.peak_delay.se < 1
    assert other.loading_weight == pytest.approx(result.loading_weight)
    series = rotated["1"]["run"]["a"]
    rotated["1"]["run"]["a"] = TimeSeries(series.values, series.times + 0.01)
    with pytest.raises(ValueError, match="matching participant clocks"):
        model.fit_conditional(rotated)
    with pytest.raises(ValueError, match="individual factor"):
        GPAlign(data, features=1, responses=responses, priors=priors).fit_conditional()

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
        data,
        features=1,
        noise="white",
        reference="A",
        responses={
            "A": Response(Identity(), estimate=False),
            "B": Response(Gaussian(width=1.25), bounds={"lag": (-15, 15), "width": (0.25, 4)}),
        },
        priors=BayesianPriors(
            noise=Prior.lognormal(-0.5, 1),
            loading_sd=1.0,
            filters={"B": {"lag": Prior.normal(0.0, 8.0), "width": Prior.lognormal(0.0, 0.8)}},
        ),
    )
    paired = model.fit(pairing=True, hessian=False)
    assert paired.pairing["B"].p == 1 / 720
    template = Gaussian(lag=10, width=1.25)
    designs = {s: {"run-01": {"B": np.arange(128)[:, None]}} for s in data}
    checked = model.fit(
        pairing=True, hessian=False, pairing_templates={"B": template}, pairing_designs=designs
    )
    assert checked.objective == paired.objective
    assert checked.pairing["B"] == evaluate_pairing(
        data, "A", "B", template=template, designs=designs
    )
    with pytest.raises(ValueError, match="pairing=True"):
        model.fit(pairing_designs=designs)
    with pytest.raises(ValueError, match="per estimated target"):
        model.fit(pairing=True, pairing_templates={})
    assert paired.peak_delay["B"].status == "pairing detected (timing untested)"
    assert paired.individual_fraction == 1
    assert paired.search["objectives"]["individual_start"] > paired.objective + 100
    shared = model.fit(_paired_data(1, shared=True), pairing=True, robust=True)
    assert shared.pairing["B"].p > 0.05
    assert shared.peak_delay["B"].status == "untested"
    assert shared.individual_fraction == 0
    assert shared.search["objectives"]["shared_start"] > shared.objective + 100
    assert shared.peak_delay["B"].df == 5
    for fit, mode in [(paired, "individual"), (shared, "shared")]:
        assert fit.latent == mode
        assert fit.search["requested"] == "joint"
        assert fit.objective == min(fit.search["objectives"].values())
        assert abs(fit.peak_delay["B"].value - 10) < 0.2
        assert fit.report()["synchrony"]["total_individual"] == fit.individual_fraction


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
