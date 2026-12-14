"""Simultaneous GP alignment, reconstruction and reporting."""

import inspect
from dataclasses import replace

import numpy as np
import pytest

from multimodalsrm import TimeSeries
from multimodalsrm.bayesian import WhittleEstimator, whittle_estimate
from multimodalsrm.gp_align import GPAlign, gp_align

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
    model = GPAlign(data, noise="white", **spec(design, 1))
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
