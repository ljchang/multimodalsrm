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
        if latent == "shared":
            assert r["synchrony"]["total_shared"] == 1
        else:
            assert abs(r["synchrony"]["total_shared"]) < 0.3
    else:
        assert 0 < r["synchrony"]["total_shared"] < 1
        assert np.linalg.norm(paths["individual"]["s1"]) > 0


def test_joint_posterior_and_rotation():
    design = gaussian_design()
    data = simulate(design, 6, participants=3, duration=80)
    model = GPAlign(data, latent="joint", noise="white", **spec(design))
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
        GPAlign(
            data, features=1, responses=responses, priors=priors, latent="shared"
        ).fit_conditional()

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
        latent="joint",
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
    assert paired.peak_delay["B"].status == "untested"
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
        assert abs(fit.report()["synchrony"]["total_individual"] - fit.individual_fraction) < 0.3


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
    fit = gp_align(data, noise="white", hessian=False, **spec(design))
    assert fit.latent == "individual"
    assert fit.individual_fraction == 1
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
    model = GPAlign(data, noise="white", spectrum="two_matern", **options)
    fit = model.fit(data, robust=True)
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
    with pytest.raises(ValueError, match="individual"):
        GPAlign(data, latent="joint", spectrum="two_matern", **options)
    with pytest.raises(ValueError, match="spectrum"):
        GPAlign(data, spectrum="other", **options)
    from multimodalsrm.bayesian import Prior

    learned = dict(options, length_scale=Prior.uniform(3.0, 5.0))
    with pytest.raises(ValueError, match="fixed length_scale"):
        GPAlign(data, spectrum="two_matern", **learned)
    with pytest.raises(ValueError, match="single"):
        model.fit_conditional()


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
    options.update(noise="white", pooling="hierarchical")
    model = GPAlign(data, **options)
    fit = model.fit(robust=True)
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
    with pytest.raises(ValueError, match="common pooling"):
        model.fit_conditional()
    with pytest.raises(ValueError, match="individual"):
        GPAlign(data, latent="joint", **options)
    with pytest.raises(ValueError, match="pooling"):
        GPAlign(data, **dict(options, pooling="partial"))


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
    model = GPAlign(data, **spec(design, 1))
    result = model.select_rank()
    assert result.rank == rank
    if rank:
        assert result.directions[rank] == (1, 1)
    assert set(result.scores[1]) == set(data)
    other = model.select_rank(dict(reversed(data.items())))
    assert other.rank == rank
    for k in result.scores:
        assert other.scores[k] == pytest.approx(result.scores[k], abs=1e-9)
    with pytest.raises(ValueError, match="individual"):
        GPAlign(data, latent="shared", **spec(design, 1)).select_rank()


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
    fit = gp_align(
        data,
        features=1,
        responses=responses,
        priors=priors,
        spectrum="two_matern",
        pooling="hierarchical",
        noise="white",
    )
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
    result = GPAlign(data, **spec(design, 1)).select_rank()
    assert result.rank == 1
    assert sum(result.scores["rotated"].values()) > sum(result.scores[2].values())
