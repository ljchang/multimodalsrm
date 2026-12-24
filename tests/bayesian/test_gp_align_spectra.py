"""Separate latent spectra for the shared and the own part (the partial model's default)."""

import numpy as np
import pytest

from multimodalsrm import Gaussian, Identity, Response, TimeSeries, gp_align
from multimodalsrm.bayesian import BayesianPriors, Prior
from multimodalsrm.bayesian.whittle import _matern32, _respond
from multimodalsrm.bayesian.whittle_likelihood import CoherentWhittle
from multimodalsrm.gp_align import GPAlign

from .test_bayesian_whittle import jnp

CLOCKS = dict(fast=(Identity(), 0.25), slow=(Gaussian(1.5, 2.0), 1.0))


def _parts(seed, *, people=5, duration=64.0, shared=8.0, own=1.0, fraction=0.5, factors=1):
    """sqrt(1 - fraction) shared + sqrt(fraction) own, unit Matern-3/2 parts of their own lengths."""
    rng = np.random.default_rng(seed)
    grid = np.arange(-30.0, duration + 30.0, 0.05)
    common = _matern32(rng, grid, shared, factors)
    data, parts = {}, dict(grid=grid, shared=common, own={})
    for s in range(people):
        mine = _matern32(rng, grid, own, factors)
        parts["own"][f"s{s}"] = mine
        latent = np.sqrt(1 - fraction) * common + np.sqrt(fraction) * mine
        for m, (kernel, dt) in CLOCKS.items():
            times = np.arange(int(duration / dt)) * dt
            signal = _respond(kernel, latent, grid, times) @ rng.normal(size=(factors, 4))
            values = 0.6 * signal + 0.5 * rng.normal(size=(len(times), 4))
            data.setdefault(f"s{s}", {}).setdefault("run", {})[m] = TimeSeries(values, times)
    return data, parts


def _options(**changes):
    options = dict(
        n_factors=1,
        noise="white",
        latent="partial",
        length_scale=3.0,
        responses=dict(
            fast=Response(Identity(), estimate=False),
            slow=Response(Gaussian(1.5, 1.0), bounds={"lag": (-2, 6), "width": (0.5, 4)}),
        ),
        priors=BayesianPriors(
            noise=Prior.lognormal(np.log(0.5), 1.0),
            loading_sd=1.0,
            filters={
                "slow": {"lag": Prior.normal(2.0, 2.0), "width": Prior.lognormal(np.log(1.5), 0.5)}
            },
        ),
    )
    return dict(options, **changes)


def _point(lik, fraction_logit, spectrum_logits=()):
    """Physical parameters at the problem's initial values and the given extras."""
    e = lik.start_extras()
    e[lik.slices["fraction"]] = fraction_logit
    if "spectrum" in lik.slices:
        e[lik.slices["spectrum"]] = spectrum_logits
    return np.r_[lik.problem.initial, e]


@pytest.fixture(scope="module")
def parts():
    return _parts(0)


@pytest.mark.parametrize("factors", [1, 2])
def test_by_part_at_equal_lengths_is_the_single_spectrum_partial(parts, factors):
    # One factor compares the closed-form by_part path, two the general
    # solver, with the single-spectrum path of the same factor count.
    data, _ = parts
    single = GPAlign(**_options(n_factors=factors))._compile(data)
    by_part = GPAlign(**_options(length_scale=None, n_factors=factors))._compile(data)
    a, b = single.likelihood, by_part.likelihood
    assert a.struct["run"].N == b.struct["run"].N
    v = _point(a, 0.4)
    # Both parts at 3 s. The Gaussian response's widest width raises the
    # lower end of their ranges to 2 s.
    (lo, hi), _ = b.length_ranges()
    assert (lo, hi) == (2.0, 16.0)
    position = np.log(3.0 / lo) / np.log(hi / lo)
    z = np.log(position / (1 - position))
    w = _point(b, 0.4, [z, z])
    np.testing.assert_allclose(b.extras(jnp.asarray(w[b.n :]))["lengths"], [3.0, 3.0])
    p = a.problem
    u = np.r_[p.to_unconstrained(v[: a.n]), v[a.n :]]
    value, gradient = a.value_gradient(jnp.asarray(u), a.data)
    other, slope = b.value_gradient(jnp.asarray(np.r_[u, z, z]), b.data)
    # Apart from the logits' own prior, Normal(0, 2.5) each.
    penalty = (z / 2.5) ** 2
    assert float(other) - penalty == pytest.approx(float(value), rel=1e-9)
    np.testing.assert_allclose(slope[: len(u)], gradient, rtol=1e-6, atol=1e-6)
    if factors == 1:
        q = float(a.extras(jnp.asarray(v[a.n :]))["fraction"])
        for x, y in zip(a.drive_posterior(v, "run", q), b.drive_posterior(w, "run", q)):
            np.testing.assert_allclose(y, x, rtol=1e-9, atol=1e-12 * np.abs(x).max())
        np.testing.assert_allclose(b.prior_shared_share(w, "run"), 1 - q)


def _dense_terms(lik, own, D, U, q, w, shared=None):
    """Per-set terms from the full alias systems, one person and set at a time."""
    K, size = lik.K, own.shape[2] * lik.K
    out = np.zeros(own.shape[0])
    for s in range(own.shape[0]):
        G = np.kron(own[s], np.eye(K))
        S = None if shared is None else np.kron(shared[s], np.eye(K))
        common, rhs = np.eye(size, dtype=complex), np.zeros(size, complex)
        for p in range(len(w)):
            E = D.shape[2]
            N = np.zeros((E * K, E * K))
            for e in range(E):
                N[e * K : (e + 1) * K, e * K : (e + 1) * K] = D[p, s, e]
            M = np.linalg.inv(np.eye(size) + q * G.conj().T @ N @ G)
            u = U[p, s].reshape(-1)
            b = G.conj().T @ u
            out[s] += w[p] * (-np.linalg.slogdet(M)[1] - q * (b.conj() @ M @ b).real)
            if S is not None:
                C = S.conj().T @ N @ G
                common += (1 - q) * w[p] * (S.conj().T @ N @ S - q * C @ M @ C.conj().T)
                rhs += w[p] * (S.conj().T @ u - q * C @ M @ b)
        if S is not None:
            z = np.linalg.solve(common, rhs)
            out[s] += np.linalg.slogdet(common)[1] - (1 - q) * (rhs.conj() @ z).real
    return out


@pytest.mark.parametrize("factors", [1, 2])
@pytest.mark.parametrize(
    "clocks", [(0.25, 1.0), (0.25, 0.25, 1.0), (0.25, 0.5, 1.0), (0.25, 0.25, 0.5, 1.0), (0.5, 0.5)]
)
def test_structured_solver_matches_the_dense_systems(clocks, factors):
    """Any number of modalities, on shared or different clocks, with and without a shared drive."""
    names = ["reference", "b", "c", "d"][: len(clocks)]
    rng = np.random.default_rng(3)
    data = {
        s: {
            "run": {
                m: TimeSeries(rng.normal(size=(round(24 / dt), 3)), np.arange(round(24 / dt)) * dt)
                for m, dt in zip(names, clocks)
            }
        }
        for s in ("p", "q")
    }
    free = Response(Gaussian(1.0, 0.5), bounds={"lag": (-2, 4), "width": (0.5, 2)})
    prior = {"lag": Prior.normal(0.5, 1.0), "width": Prior.lognormal(0.0, 0.5)}
    lik = (
        GPAlign(
            n_factors=factors,
            noise="white",
            latent="partial",
            responses={m: "identity" if m == "reference" else free for m in names},
            priors=BayesianPriors(
                noise=Prior.lognormal(0.0, 1.0), filters={m: prior for m in names[1:]}
            ),
        )
        ._compile(data)
        .likelihood
    )
    st = lik.struct["run"]
    v = _point(lik, 0.4, [1.3, -0.9])
    extras = lik.extras(jnp.asarray(v[lik.n :]))
    shared, own = (np.asarray(g) for g in lik._part_gains(st, jnp.asarray(v[: lik.n]), extras))
    shape = (lik.people, st.S, st.E)
    root = rng.normal(size=(*shape, factors, factors + 1))
    D = root @ root.swapaxes(-1, -2) * st.set_present[None, :, :, None, None]
    U = rng.normal(size=(*shape, factors)) + 1j * rng.normal(size=(*shape, factors))
    U = U * st.set_present[None, :, :, None]
    q, w = 0.6, np.array([0.7, 1.4])
    args = [jnp.asarray(a) for a in (own, D, U)]
    for other in (None, shared, own):
        actual = lik._eliminate(
            st, *args, q, jnp.asarray(w), None if other is None else jnp.asarray(other)
        )
        expected = _dense_terms(lik, own, D, U, q, w, other)
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11 * abs(expected).max())


def test_by_part_closed_form_matches_the_general_solver(parts):
    data, _ = parts
    lik = GPAlign(**_options(length_scale=None))._compile(data).likelihood
    st = lik.struct["run"]
    rng = np.random.default_rng(1)
    v = _point(lik, 0.4, [1.3, -0.9])
    extras = lik.extras(jnp.asarray(v[lik.n :]))
    shared, own = lik._part_gains(st, jnp.asarray(v[: lik.n]), extras)
    shape = (lik.people, st.S, st.E)
    D = jnp.asarray(rng.gamma(2.0, size=(*shape, 1, 1)))
    U = jnp.asarray(rng.normal(size=(*shape, 1)) + 1j * rng.normal(size=(*shape, 1)))
    w = jnp.asarray(rng.uniform(0.5, 1.5, size=lik.people))
    fast = int(np.flatnonzero(st.R[st.block_modality] == 1)[0])
    q = extras["fraction"]
    general = lik._eliminate(st, own, D, U, q, w, shared)
    closed = lik._two_clock_parts(st, fast, shared, own, D, U, q, w)
    np.testing.assert_allclose(closed, general, rtol=1e-9, atol=1e-12 * abs(general).max())


def test_by_part_reconstruction_is_the_dense_gaussian_posterior(parts):
    data, _ = parts
    lik = GPAlign(**_options(length_scale=None))._compile(data).likelihood
    v = _point(lik, 0.2, [1.2, -1.5])
    q = float(lik.extras(jnp.asarray(v[lik.n :]))["fraction"])
    Z, moments, _ = lik.drive_posterior(v, "run", q)
    n, N = lik.people, lik.struct["run"].N
    mean_z, second = np.zeros((N, n + 1, 1), complex), np.zeros((N, 2, 1, 1))
    solved = np.zeros(N, bool)
    for fine, powers, D, U, _, _, (S, own) in lik._latent_systems(
        v, lik.data["run"], "run", separate=True
    ):
        # Unknowns: the shared drive, then each person's own drive, at every alias.
        Q = len(fine)
        precision = np.diag(np.r_[np.full(Q, 1 / (1 - q)), np.full(n * Q, 1 / q)]).astype(complex)
        info = np.zeros(Q * (n + 1), complex)
        for p in range(n):
            G = np.zeros((len(S), Q * (n + 1)), complex)
            G[:, :Q], G[:, Q * (p + 1) : Q * (p + 2)] = S, own
            precision += G.conj().T @ (D[p][:, 0, 0][:, None] * G)
            info += G.conj().T @ U[p][:, 0]
        covariance = np.linalg.inv(precision)
        mean = covariance @ info
        power = np.real(np.diag(covariance) + abs(mean) ** 2)
        mean_z[fine, 0, 0] = np.sqrt(powers[0]) * mean[:Q]
        mean_z[fine, 1:, 0] = (np.sqrt(powers[1]) * mean[Q:].reshape(n, Q)).T
        second[fine, 0, 0, 0] = powers[0] * power[:Q]
        second[fine, 1, 0, 0] = powers[1] * power[Q:].reshape(n, Q).mean(0)
        solved[fine] = True
    expected = lik._real_spectrum(mean_z, solved)
    np.testing.assert_allclose(Z, expected, atol=1e-10 * abs(expected).max())
    expected = lik._real_spectrum(second, solved)
    np.testing.assert_allclose(moments, expected, atol=1e-10 * abs(expected).max())
    share = lik.prior_shared_share(v, "run")
    st = lik.struct["run"]
    x = jnp.asarray(v[: lik.n])
    lengths = lik.extras(jnp.asarray(v[lik.n :]))["lengths"]
    shared, own = (np.asarray(lik._component_moments(st, x, ell)[1]) for ell in lengths)
    np.testing.assert_allclose(share, (1 - q) * shared / ((1 - q) * shared + q * own))
    # The shared part is the longer one, so its prior share falls with frequency.
    assert lengths[0] > lengths[1] and share[1] > share[st.N // 4]


def test_by_part_fit_reports_lengths_shares_and_band_synchrony(parts):
    data, truth = parts
    fit = GPAlign(**_options(length_scale=None)).fit(data, uncertainty="none")
    assert fit.latent == "partial" and fit.spectrum["family"] == "by_part"
    assert fit.spectrum["parts"] == ("shared", "idiosyncratic") and fit.spectrum["learned"]
    q = fit.idiosyncratic_fraction
    np.testing.assert_allclose(fit.spectrum["variances"], [1 - q, q])
    shared, own = fit.spectrum["lengths"]
    assert 2.0 <= own < shared <= 16.0
    text = fit.summary()
    assert "shared" in text and "idiosyncratic" in text and "learned" in text
    bands = fit.report()["bands"]
    assert bands["low"]["total_shared"] > bands["middle"]["total_shared"]
    assert bands["middle"]["total_shared"] > bands["high"]["total_shared"]
    latent = fit.infer_latent()["run"]
    assert set(latent["idiosyncratic"]) == set(data)
    assert np.isfinite(latent["shared"]).all()
    # The reconstructed total follows the true latent (sign is free for one factor).
    t, person = latent["times"], "s0"
    true = np.interp(t, truth["grid"], truth["shared"][:, 0] + truth["own"][person][:, 0])
    estimate = latent["shared"][:, 0] + latent["idiosyncratic"][person][:, 0]
    assert abs(np.corrcoef(true, estimate)[0, 1]) > 0.8


def test_by_part_two_factors_fit_and_report():
    data, _ = _parts(0, factors=2)
    fit = GPAlign(**_options(length_scale=None, n_factors=2)).fit(data, uncertainty="none")
    assert fit.spectrum["parts"] == ("shared", "idiosyncratic")
    report = fit.report()
    assert report["rotation"].shape == (2, 2)
    low, high = report["bands"]["low"]["shared"], report["bands"]["high"]["shared"]
    assert np.all(low > high)


def test_by_part_endpoints_learn_their_one_part():
    data, _ = _parts(2, fraction=1.0, own=1.5)
    model = GPAlign(**_options(length_scale=None))._compile(data)
    shared, idiosyncratic = model._endpoints
    for endpoint, part in ((shared, "shared"), (idiosyncratic, "idiosyncratic")):
        lik = endpoint.likelihood
        assert lik.spectrum == "by_part" and lik.spectrum_parts == (part,)
        assert lik.slices["spectrum"].stop - lik.slices["spectrum"].start == 1
        # The fitted length reaches the likelihood, for the shared drive too.
        u = np.r_[lik.problem.to_unconstrained(lik.problem.initial), lik.start_extras()]
        values = []
        for logit in (0.0, 1.0):
            u[-1] = logit
            values.append(float(lik.value_gradient(jnp.asarray(u), lik.data)[0]))
        assert values[0] != values[1]
        # Worker processes rebuild a model from its class and arguments.
        spec = dict(endpoint._init)
        rebuilt = type(endpoint)(**{k: v for k, v in spec.items() if k != "data"})
        assert rebuilt._compile(spec["data"]).likelihood.spectrum_parts == (part,)
    # An endpoint's one length starts both parts of the partial model.
    u = np.r_[idiosyncratic.problem.initial, idiosyncratic.likelihood.start_extras()]
    u[-1] = 0.7
    start = model._nested_start(idiosyncratic, u, 3.0)
    e = start[model.likelihood.n :]
    assert e[model.likelihood.slices["fraction"]] == 3.0
    np.testing.assert_array_equal(e[model.likelihood.slices["spectrum"]], [0.7, 0.7])


@pytest.mark.parametrize("length_scale", [None, 3.0])
def test_partial_rejects_unsupported_combinations(parts, length_scale):
    data, _ = parts
    for option, message in [
        (dict(cross_modal_coupling="within_subject"), "spatial factors require"),
        (dict(cross_modal_coupling="across_subject"), "spatial factors require"),
        (dict(private={"slow": 1}), "spatial factors require"),
        (dict(response_delay="partial"), "needs idiosyncratic latents"),
    ]:
        with pytest.raises(ValueError, match=message):
            GPAlign(**_options(length_scale=length_scale, **option))._compile(data)


def test_warm_start_leaves_a_response_bound(parts, monkeypatch):
    """A fixed-length companion with its lag at the bound does not trap the learned fit.

    The bounded transform is flat at a bound, so a release from there alone
    stopped with the lag in place, far above the optimum, and reported convergence.
    """
    data = parts[0]
    options = dict(n_factors=1, noise="white", latent="idiosyncratic")
    options["responses"] = {"fast": "identity", "slow": "hrf"}
    monkeypatch.setattr(gp_align, "WARM_START", False)
    full = GPAlign(**options).fit(data, uncertainty="none")
    monkeypatch.setattr(gp_align, "WARM_START", True)
    model = GPAlign(**options)._compile(data)
    companion = model._companion(model.likelihood)
    assert companion is not None
    solve, lag = model._solve, model.free["slow", "lag"]

    def at_bound(lik, d, u, **kwargs):
        fit = solve(lik, d, u, **kwargs)
        if lik is companion:
            fit["u"] = np.array(fit["u"])
            fit["u"][lag] = 30.0  # the logit of the upper bound
        return fit

    monkeypatch.setattr(model, "_solve", at_bound)
    warm = model.fit(data, uncertainty="none")
    assert warm.objective == pytest.approx(full.objective, abs=0.01)
    assert warm.peak_delay["slow"].value == pytest.approx(full.peak_delay["slow"].value, abs=0.01)


def test_mixture_quadrature_guard_and_ranges(parts):
    problem = (
        GPAlign(
            n_factors=1,
            noise="white",
            latent="idiosyncratic",
            length_scale=3.0,
            responses={"fast": "identity", "slow": "hrf"},
        )
        ._compile(parts[0])
        .problem
    )
    options = dict(latent="idiosyncratic", spectrum="two_lengths")
    CoherentWhittle(problem, "white", **options)
    with pytest.raises(ValueError, match="stable two_lengths quadrature"):
        CoherentWhittle(problem, "white", ranges=[[0.01, 3.0], [3.0, 24.0]], **options)
    with pytest.raises(ValueError, match="learned spectra only"):
        CoherentWhittle(problem, "white", latent="idiosyncratic", ranges=[[1.0, 3.0]])


@pytest.mark.parametrize("cores", ["2", "3"])
def test_few_cores_do_not_hang(cores, tmp_path):
    """XLA's transforms could all wait for one another in a pool of two or three threads."""
    import os
    import subprocess
    import sys

    script = tmp_path / "few_cores.py"
    script.write_text(
        """
import numpy as np
from multimodalsrm import TimeSeries
from multimodalsrm.gp_align import GPAlign

rng = np.random.default_rng(0)
data = {
    f"s{i}": {
        "run": {
            m: TimeSeries(rng.normal(size=(round(100 / dt), 6)), np.arange(round(100 / dt)) * dt)
            for m, dt in (("eeg", 0.25), ("fmri", 2.0))
        }
    }
    for i in range(8)
}
model = GPAlign(n_factors=1, noise="white", responses={"eeg": "identity", "fmri": "hrf"})
model._compile(data)
lik = model.likelihood
v = np.r_[model.problem.initial, lik.start_extras()]
for _ in range(20):
    lik.hessian(v, lik.data)
"""
    )
    env = dict(
        os.environ, NPROC=cores, PJRT_NPROC=cores, JAX_ENABLE_X64="true", JAX_PLATFORMS="cpu"
    )
    subprocess.run([sys.executable, str(script)], env=env, check=True, timeout=240)


def test_squared_modulus_has_a_second_derivative_at_zero():
    """JAX's own abs(z) ** 2 gives NaN there, or silently zero before jaxlib 0.12."""
    import jax

    from multimodalsrm.bayesian.whittle_likelihood import _squared

    def total(x):
        return _squared(x * (1 + 2j)).sum()

    hessian = jax.jacfwd(jax.grad(total))(jnp.array([0.0, 1.0]))
    np.testing.assert_allclose(hessian, np.diag([10.0, 10.0]))


@pytest.mark.parametrize("latent", ["shared", "idiosyncratic", "partial"])
def test_rounding_error_cannot_pass_for_the_best_fit(parts, latent):
    """With next to no noise the objective was once -2.5e92, and a search kept it."""
    data, _ = parts
    model = GPAlign(**_options(latent=latent, length_scale=None))._compile(data)
    lik, p = model.likelihood, model.problem
    noise = [i for i, name in enumerate(p.names) if name[0] == "noise"]
    rng = np.random.default_rng(0)
    for scale in (1e-3, 1e-12, 1e-30, 1e-60, 1e-90):
        for _ in range(10):
            x = p.initial.copy()
            x[: lik.nk * lik.K] = rng.normal(size=lik.nk * lik.K)
            x[noise] = scale * rng.lognormal(size=len(noise))
            e = jnp.asarray(lik.start_extras())
            value = float(lik.nll_physical(jnp.asarray(x), e, lik.data))
            floor = float(lik._noise_floor(jnp.asarray(x), e))
            # A search rejects NaN and infinity.
            assert not np.isfinite(value) or value >= floor - 1e-5 * abs(floor) - 1
            if scale == 1e-3:
                assert np.isfinite(value)
