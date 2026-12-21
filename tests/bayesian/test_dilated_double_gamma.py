"""The common scale is one differentiable coordinate in each GP backend."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from multimodalsrm import DilatedDoubleGamma, DoubleGamma, Identity, Response, TimeSeries
from multimodalsrm.bayesian import (
    BayesianMultimodalSRM,
    BayesianPriors,
    Prior,
    SearchConfig,
    WhittleEstimator,
    hrf_priors,
    workflow,
)
from multimodalsrm.bayesian._backend import runtime
from multimodalsrm.bayesian.response_quadrature import ResponseQuadrature
from multimodalsrm.bayesian.response_scope import validate_posterior_responses
from multimodalsrm.bayesian.state_space_responses import ResponseStateSpace

from ..reference.hrf import hrf_recording


def test_hrf_priors_only_include_free_coordinates():
    responses = {
        "ref": Response(Identity(), estimate=False),
        "fixed": Response(DilatedDoubleGamma(), estimate=False),
        "two": Response.hrf(),
        "three": Response.hrf(free_ratio=True),
    }
    common = {"lag": Prior.normal(0, 1), "peak_scale": Prior.lognormal(0, 0.2)}
    ratio = Prior.lognormal(np.log(1 / 6), 0.5)
    assert hrf_priors(responses) == {"two": common, "three": dict(common, undershoot_ratio=ratio)}


def test_tied_quadrature_gradient_is_sum_of_both_scale_derivatives():
    jax, jnp, _, _ = runtime()
    tied = Response.hrf(free_ratio=True)
    untied = Response(
        DoubleGamma(),
        fixed={"peak_shape": 6, "undershoot_shape": 16},
        bounds={"peak_scale": (0.8, 1.3), "undershoot_scale": (0.8, 1.3)},
    )
    validate_posterior_responses({"brain": tied}, 16)
    results = []
    for response in (tied, untied):
        names = response.free_parameters
        indices = {("filter", "brain", p): i for i, p in enumerate(names)}
        q = ResponseQuadrature({"brain": response}, indices, 2.0, 16)
        x = jnp.array([1.1 if p.endswith("scale") else 0.2 for p in names])

        def integral(v):
            nodes, weights = q.nodes(v, 0)
            return weights @ jnp.cos(0.3 * nodes)

        value, gradient = jax.value_and_grad(integral)(x)
        g = dict(zip(names, gradient))
        results.append(
            [value, g["peak_scale"] + g.get("undershoot_scale", 0), g["lag"], g["undershoot_ratio"]]
        )
    assert_allclose(*results, atol=1e-12, rtol=1e-12)
    assert abs(results[0][1]) > 0.1


@pytest.mark.parametrize("free", [False, True])
def test_tied_state_space_uses_one_bank_for_both_lobes(free):
    kernel = DilatedDoubleGamma(peak_scale=1.3, undershoot_ratio=0.2)
    response = Response.hrf(free_ratio=True) if free else Response(kernel, estimate=False)
    model = ResponseStateSpace.prepare({"brain": response}, 3.0, 1e-5)
    assert model.dimension == 18
    if free:
        indices = {("filter", "brain", p): i for i, p in enumerate(response.free_parameters)}
        x = np.array([kernel.parameters[p] for p in response.free_parameters])
        F, b, C, _ = map(np.asarray, model.realize(x, indices))
    else:
        F, b, C = model.generator, model.driving, model.outputs
    for s in [0, 0.5j, 1j]:
        state = np.linalg.solve(s * np.eye(len(F)) - F, b)
        z = 1 + s * kernel.peak_scale
        expected = (z**-6 - kernel.undershoot_ratio * z**-16) / kernel._energy
        assert_allclose((C[0] @ state) / (C[-1] @ state), expected, atol=1e-11)


@pytest.fixture
def hrf_data():
    rng = np.random.default_rng(9)
    t = np.arange(48.0)
    signal = rng.normal(size=len(t))
    slow = np.convolve(signal, DilatedDoubleGamma()(t))[: len(t)]
    data = {
        "a": {
            "run": {
                "ref": TimeSeries(signal[:, None], t),
                "brain": TimeSeries(slow[::2, None], t[::2]),
            }
        }
    }
    responses = {"ref": Response(Identity(), estimate=False), "brain": Response.hrf()}
    priors = BayesianPriors(noise=Prior.lognormal(-1.0, 1.0), filters=hrf_priors(responses))
    return data, dict(
        responses=responses, priors=priors, length_scale=2.0, response_quadrature_order=16
    )


def test_hrf_map_and_archive_keep_one_scale(hrf_data, tmp_path):
    data, options = hrf_data
    model = BayesianMultimodalSRM(
        **options,
        linear_algebra="grouped",
        search=SearchConfig(starts=1, maxiter=3, refine_maxiter=0),
    ).fit(data)
    workflow.save_model(tmp_path / "hrf", model)
    saved, _ = workflow.load_model(tmp_path / "hrf")
    assert_array_equal(saved.map_parameters_, model.map_parameters_)
    assert saved.responses["brain"] == Response.hrf()
    names = [p for p in saved.problem_.names if p[0] == "filter"]
    assert names == [("filter", "brain", "peak_scale"), ("filter", "brain", "lag")]


def test_whittle_hrf_reconstructs_tied_scales(hrf_data):
    data, options = hrf_data
    estimator = WhittleEstimator(n_factors=1, noise="white", **options)._compile(data)
    fit = estimator.fit(data, uncertainty="none")
    assert np.isfinite(fit.objective)
    k = fit.kernels["brain"]
    assert k.peak_scale == k.undershoot_scale
    assert set(fit.parameters) == {("brain", "peak_scale"), ("brain", "lag")}
    assert k.undershoot_ratio == 1 / 6


def test_whittle_hrf_alignment_is_not_a_peak_claim():
    responses = dict(A=Response(Identity(), estimate=False), B=Response.hrf())
    # With a noise prior of lognormal(-1, 1) this fit stopped with its largest
    # gradient entry between 0.0007 and 0.0015, depending on the processor,
    # against the 0.001 limit for a settled fit, so the status below was
    # "not converged" on some machines. The unit-scale prior ends at 0.0003.
    estimator = WhittleEstimator(
        n_factors=1,
        responses=responses,
        priors=BayesianPriors(noise=Prior.lognormal(0.0, 1.0), filters=hrf_priors(responses)),
        length_scale=1.5,
        response_quadrature_order=16,
        noise="white",
    )
    fit = estimator.fit(hrf_recording(), coupling="blocks", uncertainty="none")
    check = fit.coupling_results["B"]
    assert check.lag_grid[0] == -1 and check.lag_grid[-1] == 11
    assert check.lag_ci[0] <= check.predicted_lag <= check.lag_ci[1]
    assert "predicted alignment" in fit.summary()
    assert fit.search["settled"] and fit.search["gradient"] < 5e-4
    assert fit.peak_delay["B"].status == "timing compatible"
    assert not fit.peak_delay["B"].established
    assert fit.relative_width["B"].status == "conditional on coupling"
