"""Tied haemodynamic kernels, R penalties and response fits."""

from dataclasses import fields

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from multimodalsrm import (
    DilatedDoubleGamma,
    DoubleGamma,
    Identity,
    KernelPrior,
    Response,
    estimate_responses,
    peak_delay,
    transfer_function,
)
from multimodalsrm.kernel_optimization import _kernel_penalty_gradient, kernel_penalty
from multimodalsrm.operators import observation_operator

from .test_spectral import model, simulate


@pytest.mark.parametrize("scale,ratio,lag", [(0.4, 0.001, -3), (1.0, 1 / 6, 0), (2.5, 0.6, 3)])
def test_tied_response_matches_double_gamma(scale, ratio, lag):
    k = DilatedDoubleGamma(peak_scale=scale, undershoot_ratio=ratio, lag=lag)
    old = DoubleGamma(peak_scale=scale, undershoot_scale=scale, undershoot_ratio=ratio, lag=lag)
    assert len(fields(old)) == 6
    assert set(k.parameters) == {"peak_scale", "lag", "undershoot_ratio"}
    assert k.support == old.support
    times = np.linspace(-5, 130, 301)
    assert_array_equal(k(times), old(times))
    omega = np.linspace(0, 8, 20)
    assert_array_equal(transfer_function(k, omega), transfer_function(old, omega))
    grid = np.arange(-150.0, 160)
    a, valid = observation_operator(grid, times, k)
    b, expected = observation_operator(grid, times, old)
    assert valid.all()
    assert_array_equal(valid, expected)
    assert_array_equal(a.toarray(), b.toarray())
    assert k.from_coordinates(k.to_coordinates()).undershoot_scale == pytest.approx(scale)


def test_hrf_parameters_and_envelope():
    r = Response.hrf()
    assert r.free_parameters == ("peak_scale", "lag")
    assert r.support_envelope() == (-3, DilatedDoubleGamma(peak_scale=2.5, lag=3).support[1])
    assert Response.hrf(bounds={"lag": (-1, 1)}).parameter_bounds()["peak_scale"] == (0.4, 2.5)
    assert "undershoot_ratio" in Response.hrf(free_ratio=True).free_parameters
    with pytest.raises(ValueError, match="unknown kernel"):
        r.kernel.with_parameters(undershoot_scale=0.8)
    with pytest.raises(ValueError, match="unknown bounded"):
        Response.hrf(bounds={"undershoot_scale": (0.8, 1.2)})
    with pytest.raises(ValueError, match="ratio"):
        DilatedDoubleGamma(undershoot_ratio=1.0)
    with pytest.raises(ValueError, match="positive"):
        DilatedDoubleGamma(peak_scale=0)


def test_hrf_prior_matches_physical_lognormal_and_pooling_counts_scale_once():
    r = Response.hrf(free_ratio=True, r_prior=True)
    k = DilatedDoubleGamma(peak_scale=1.2, lag=0.5, undershoot_ratio=0.25)
    kernels = {"a": {"x": k}}
    expected = 0.5 * k.lag**2
    for ratio, sd in ((1.2, 0.2), (1.5, 0.5)):
        expected += 0.5 * (np.log(ratio) / sd) ** 2 + np.log(ratio)
    baseline = kernel_penalty({"a": {"x": r.kernel}}, {"x": r})
    assert_allclose(kernel_penalty(kernels, {"x": r}) - baseline, expected)
    grad = _kernel_penalty_gradient(kernels, {"x": r})
    assert_allclose(grad["a", "x", "peak_scale"], 1 + np.log(1.2) / 0.2**2)
    with pytest.raises(ValueError, match="strengths"):
        KernelPrior({"peak_scale": 1}, {"lag": 1})
    partial = Response.hrf(pooling="partial", pooling_strength=4)
    kernels["b"] = {"x": k.with_parameters(peak_scale=1 / 1.2)}
    assert_allclose(kernel_penalty(kernels, {"x": partial}), 2 * np.log(1.2) ** 2)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_hrf_partial_pooling_and_spectral_fits():
    design = {"fast": (Identity(), 1.0, 1, 0.9), "slow": (DilatedDoubleGamma(), 2.0, 1, 0.9)}
    data = simulate(7, design, subjects=2, duration=200, factors=1)
    responses = {
        "fast": Response(Identity(), estimate=False),
        "slow": Response.hrf(pooling="partial", r_prior=True),
    }
    fitted = model(responses, factors=1).set_params(max_iter=1, kernel_max_iter=1).fit(data)
    for k in [
        fitted.group_kernels_["slow"],
        *(v["slow"] for v in fitted.subject_kernels_.values()),
    ]:
        assert k.undershoot_scale == k.peak_scale
    responses["slow"] = Response.hrf()
    fit = estimate_responses(
        model(responses, factors=1).set_params(max_iter=3), data, rounds=1, lag_starts=1
    )
    k = fit.kernels["slow"]
    assert k.undershoot_scale == k.peak_scale
    assert fit.peak_delay["slow"].value == peak_delay(k)
    assert np.isfinite(fit.objective)
