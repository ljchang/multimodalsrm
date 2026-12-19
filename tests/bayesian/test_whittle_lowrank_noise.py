"""Rank-one private noise in the debiased Whittle likelihood."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import block_diag

from multimodalsrm import TimeSeries
from multimodalsrm.bayesian import WhittleEstimator
from multimodalsrm.bayesian.whittle import _matern32
from multimodalsrm.bayesian.whittle_likelihood import CoherentWhittle
from multimodalsrm.gp_align import GPAlign

from .test_bayesian_whittle import (
    agreement,
    gaussian_design,
    generating_latent,
    jnp,
    simulate,
    spec,
)


def dense_nll(lik, x, e):
    """Transform time-domain noise covariances and solve one dense system per alias set."""
    st = lik.struct["run"]
    w, offsets, white = (np.asarray(a) for a in lik.problem.arrays(x)[:3])
    w = w.reshape(lik.nk, lik.K)[st.keys]
    residual = st.J - offsets[st.keys, None] * st.window
    extras = {k: np.asarray(a) for k, a in lik.extras(e).items()}
    moments = np.asarray(lik._set_moments(st, x))
    noise = {}
    for g in np.unique(st.key_group):
        rows = np.flatnonzero(st.key_group == g)
        m = st.key_modality[rows[0]]
        n = st.n[m]
        t = np.arange(n) * st.steps[m]
        lag = np.abs(t[:, None] - t[None, :])
        diagonal = white[g] * np.eye(n) + extras["tau2"][g] * np.exp(-lag / extras["ell"][m])
        d = np.sqrt(3) * lag / extras["private_ell"][m]
        matern = (1 + d) * np.exp(-d)
        v = extras["V"][st.keys[rows]]
        for j in range(st.nf[m]):
            f = np.exp(-2j * np.pi * j * np.arange(n) / n) * st.g[rows[0], :n] / np.sqrt(n)
            level = (f @ diagonal @ f.conj()).real
            power = (f @ matern @ f.conj()).real
            noise[g, j] = level * np.eye(len(rows)) + power * np.outer(v, v)

    total = 0.5 * st.count * np.log(2 * np.pi)
    for s, weight in enumerate(st.set_weight):
        elements, indices, values, blocks = [], [], [], []
        for i in np.flatnonzero(st.set_present[s]):
            b, j = st.set_blk[s, i], st.set_idx[s, i]
            for g in np.unique(st.key_group[st.members[b]]):
                rows = np.flatnonzero(st.key_group == g)
                elements.extend([i] * len(rows))
                indices.extend(rows)
                r = residual[rows, j]
                values.extend(r.conj() if st.set_sgn[s, i] < 0 else r)
                blocks.append(noise[g, j])
        signal = moments[s][np.ix_(elements, elements)] * (w[indices] @ w[indices].T)
        if lik.latent != "shared":
            people = [lik.problem.groups[g][0] for g in st.key_group[indices]]
            signal *= 1 - extras.get("fraction", 1) * np.not_equal.outer(people, people)
        covariance = signal + block_diag(*blocks)
        quadratic = np.vdot(values, np.linalg.solve(covariance, values)).real
        total += weight * (np.linalg.slogdet(covariance)[1] + quadratic)
    return total


def masked_data(design, *, split=False):
    data = simulate(design, 3, participants=2, duration=40.0)
    series = data["s0"]["run"]["fast"]
    mask = np.ones(series.values.shape, bool)
    mask[9:16] = False
    if split:
        mask[9:16, 0] = True
    data["s0"]["run"]["fast"] = TimeSeries(series.values, series.times, mask)
    return data


@pytest.mark.parametrize("taper", [0.0, 0.2])
@pytest.mark.parametrize("dt, missing", [(1.0, False), (1.0, True), (2.0, True)])
@pytest.mark.parametrize("coherent", [True, False])
def test_woodbury_matches_dense(taper, dt, missing, coherent):
    design = gaussian_design(dt=dt)
    data = masked_data(design) if missing else simulate(design, 3, participants=2, duration=40.0)
    problem = WhittleEstimator(**spec(design))._compile(data).problem
    lik = CoherentWhittle(problem, "lowrank_ou", taper=taper, coherent=coherent)
    rng = np.random.default_rng(4)
    x = jnp.asarray(problem.initial + 0.05 * rng.normal(size=lik.n))
    e = jnp.asarray(lik.start_extras() + 0.5 * rng.normal(size=lik.n_extra))
    value = float(lik.nll_physical(x, e, lik.data))
    assert value == pytest.approx(dense_nll(lik, x, e), rel=1e-12)


@pytest.mark.parametrize("latent", ["partial", "idiosyncratic"])
@pytest.mark.parametrize("factors, missing", [(1, False), (2, False), (2, True)])
def test_participant_systems_match_dense(latent, factors, missing):
    design = gaussian_design(dt=2.0)
    data = simulate(design, 3, participants=2, duration=40)
    est = GPAlign(latent=latent, noise="lowrank_ou", **spec(design, factors))._compile(data)
    lik = est.likelihood
    if missing:
        # The general likelihood also handles masks. GPAlign requires complete runs.
        lik = CoherentWhittle(est._problem(masked_data(design)), "lowrank_ou", latent=latent)
    rng = np.random.default_rng(51)
    x = jnp.asarray(est.problem.initial + 0.1 * rng.normal(size=lik.n))
    e = jnp.asarray(lik.start_extras() + 0.5 * rng.normal(size=lik.n_extra))
    value = float(lik.nll_physical(x, e, lik.data))
    assert value == pytest.approx(dense_nll(lik, x, e), rel=1e-12)
    if factors == 2:
        assert est._rotations(np.r_[x, e]).shape[1] == (2 if latent == "idiosyncratic" else 1)
        # Rotate only one participant's factors.
        rows = [i for i, key in enumerate(est.problem.keys) if key[0] == "s0"]
        rotated = np.array(x)
        w = rotated[: lik.nk * 2].reshape(-1, 2)
        w[rows] = w[rows] @ [[0, 1], [-1, 0]]
        after = float(lik.nll_physical(jnp.asarray(rotated), e, lik.data))
        assert (after == pytest.approx(value, rel=1e-12)) == (latent == "idiosyncratic")


def test_zero_private_loadings_give_diag_ou():
    design = gaussian_design(dt=2.0)
    est = WhittleEstimator(noise="lowrank_ou", **spec(design))._compile(masked_data(design))
    lik = est.likelihood
    diag = CoherentWhittle(est.problem, "diag_ou")
    x = jnp.asarray(est.problem.initial)
    e = lik.start_extras()
    assert np.array_equal(e, lik.start_extras()) and np.all(e[lik.slices["V"]] != 0)
    e[lik.slices["V"]] = 0
    e[lik.slices["private_ell"]] = [-12, 12]
    hits, _ = est._bounds(x, lik.extras(e))
    assert sum("private length scale" in hit for hit in hits) == 2
    value = lik.nll_physical(x, jnp.asarray(e), lik.data)
    assert value == diag.nll_physical(x, jnp.asarray(e[: diag.n_extra]), diag.data)


def test_split_group_is_rejected():
    design = gaussian_design()
    with pytest.raises(ValueError, match="one missing-sample pattern per participant and modality"):
        WhittleEstimator(noise="lowrank_ou", **spec(design))._compile(
            masked_data(design, split=True)
        )


def test_private_prior_and_length_scale_start():
    design = gaussian_design(dt=2.0)
    args = spec(design)
    args["priors"] = replace(args["priors"], loading_sd=0.4)
    lik = WhittleEstimator(noise="lowrank_ou", **args)._compile(masked_data(design)).likelihood
    e = lik.start_extras()
    extras = lik.extras(e)
    assert np.allclose(extras["private_ell"], np.sqrt([20, 40]))
    e[lik.slices["private_ell"]] = [-1, 2]
    expected = -0.5 * (np.sum((extras["V"] / 0.4) ** 2) + 5 / 2**2)
    assert float(lik.extra_log_prior(e)) == pytest.approx(expected)


def with_private(data):
    rng = np.random.default_rng(42)
    out = {}
    for s, runs in data.items():
        out[s] = {"run": {}}
        for m, series in runs["run"].items():
            length = 4.0 if m == "fast" else 8.0
            path = _matern32(rng, series.times, length, 1)
            v = rng.normal(scale=0.6, size=series.values.shape[1])
            out[s]["run"][m] = TimeSeries(series.values + path * v, series.times)
    return out


@pytest.fixture(scope="module")
def private_data():
    return with_private(simulate(gaussian_design(), 11))


@pytest.fixture(scope="module")
def fits(private_data):
    design = gaussian_design()
    data = simulate(design, 11)
    est = WhittleEstimator(noise="lowrank_ou", scan_step=7, **spec(design))._compile(data)
    plain = est.fit(data)
    private = est.fit(private_data, bootstrap=2)
    diag = WhittleEstimator(noise="diag_ou", scan_step=7, **spec(design)).fit(data)
    return est, private, plain, diag


def test_timing_with_private_noise(fits):
    est, result, _, _ = fits
    assert result.hessian == dict(method="autodiff", dropped=0, negative=0)
    assert np.isfinite(result.covariance).all()
    delay, width = result.peak_delay["slow"], result.relative_width["slow"]
    assert abs(delay.value + 1.5) < 3 * delay.se < 0.6
    assert abs(width.value - 2.2) < 3 * width.se < 1.0
    v = result.x[est.likelihood.n :][est.likelihood.slices["V"]]
    for m, length in (("fast", 4.0), ("slow", 8.0)):
        sums = [
            sum(a**2 for a, key in zip(v, result.keys) if key[:2] == g)
            for g in est.problem.groups
            if g[1] == m
        ]
        assert result.noise[m]["private_variance"] == pytest.approx(np.median(sums))
        assert result.noise[m]["private_variance"] > 0.3
        assert result.noise[m]["private_length_scale"] == pytest.approx(length, rel=0.5)


def test_timing_without_private_noise(fits):
    _, _, plain, diag = fits
    for key, (value, se) in diag.parameters.items():
        assert abs(plain.parameters[key][0] - value) < se


def test_latent_and_bootstrap(fits):
    est, result, _, _ = fits
    assert result.bootstrap["used"] == 2 and result.bootstrap["nonfinite"] == 0
    assert np.isfinite(list(result.bootstrap["se"].values())).all()
    latent = est.infer_latent(result)["run"]
    assert np.isfinite(latent.values).all() and np.isfinite(latent.std).all()
    assert agreement(latent.values, generating_latent(11, latent.times)).min() > 0.85


def test_latent_conditioned_on_one_group_matches_dense_solve(fits, private_data):
    est, result, _, _ = fits
    lik = est._untapered()
    st = lik.struct["run"]
    x = jnp.asarray(result.x[: lik.n])
    extras = est._extras(lik, result.x)
    group = est.problem.groups.index(("s1", "fast"))
    rows = np.flatnonzero(st.key_group == group)
    block = st.block[rows[0]]
    white = est.problem.arrays(x)[2]
    noise, spectrum = lik._block_noise(st, block, np.array([group]), extras, white)
    w = result.loadings[st.keys[rows]]
    v = extras["V"][st.keys[rows]]
    # The untapered identity response observes the latent's own Fourier coefficient.
    j = 3
    power = float(lik._latent_moments(st, x)[1][j])
    covariance = noise[0, j] * np.eye(len(v)) + spectrum[j] * np.outer(v, v) + power * (w @ w.T)
    series = private_data["s1"]["run"]["fast"]
    values = np.fft.fft(series.values, axis=0)[j]
    expected = power * w.T @ np.linalg.solve(covariance, values)
    latent = est.infer_latent(result, participants=["s1"], modalities=["fast"])["run"]
    assert np.allclose(np.fft.fft(latent.values, axis=0)[j], expected, rtol=1e-10, atol=1e-10)


def test_simulated_private_noise_is_rank_one(fits):
    est, result, _, _ = fits
    zero = result.x.copy()
    v = zero[est.likelihood.n :][est.likelihood.slices["V"]]
    v[:] = 0
    noisy = est.simulate(result.x, np.random.default_rng(8))
    plain = est.simulate(zero, np.random.default_rng(8))
    for s, runs in noisy.items():
        for m, series in runs["run"].items():
            difference = series.values - plain[s]["run"][m].values
            assert np.linalg.matrix_rank(difference) == 1
