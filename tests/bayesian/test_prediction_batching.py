"""Shared state-space smoothing preserves each feature's marginal distribution."""

from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

from multimodalsrm.bayesian import prediction, state_space
from multimodalsrm.bayesian.posterior_coordinates import rotations
from multimodalsrm.bayesian.prediction import donor_data, project, selected_draws
from multimodalsrm.bayesian.problem import BayesianProblem

from .test_bayesian_multifactor_posterior import physical_model
from .test_bayesian_state_space_delays import fixture as delay_fixture
from .test_bayesian_state_space_parameters import fixture as parameter_fixture
from .test_bayesian_state_space_responses import fixture
from .test_state_space_grouped import prepared, scalar_reference


@pytest.mark.parametrize(("features", "limit", "smoothers"), [(1, 512, 2), (3, 512, 2), (3, 1, 3)])
def test_map_shares_one_smoother_per_modality_and_one_for_latent(
    features, limit, smoothers, monkeypatch
):
    # Under the key limit the two subjects' brain features cannot share a batch.
    monkeypatch.setattr(prediction, "POOLED_KEYS", limit)
    model, training, x, data = fixture(features=features, two_runs=True)
    # The second run has feature masks and no aux observations for b.
    model.targets_ = {"b": ["brain", "aux"], "a": ["brain"]}
    excluded = {(s, m) for s, ms in model.targets_.items() for m in ms}
    donors = donor_data(data, excluded, "runs")
    adapter = training.adapter
    systems, _ = adapter._systems(donors, adapter.domains_)
    problem = BayesianProblem(
        adapter,
        training.priors,
        systems=systems,
        linear_algebra="state_space",
        conventions_from=training,
    )
    model.problem_, model.adapter_ = problem, adapter
    model.parameter_draws_ = x[None, None]
    model.prediction_runs_ = {"second": adapter.domains_["second"]}
    model.sampling_diagnostics_ = None
    rotation = np.linalg.qr(np.random.default_rng(5).normal(size=(features, features)))[0]
    model.configuration_ = dict(
        inference="map",
        uncertainty="conditional_on_MAP",
        reference_convention=problem.reference_convention,
        factor_orientation=dict(rotation=rotation),
    )
    times = np.array([-10.0, 0.0, 50.0, 52.25, 58.4, 72.0, 100.0])
    with patch.object(state_space, "smoother", wraps=state_space.smoother) as smooth:
        predictions = model.predict(times=times, include_noise=True)
        assert smooth.call_count == smoothers
        latent = model.infer_latent(times=times)["second"]
        assert smooth.call_count == smoothers + 1

    for subject, modalities in model.targets_.items():
        for modality in modalities:
            out = predictions[subject]["second"][modality]
            keys = [key for key in problem.keys if key[:2] == (subject, modality)]
            for i, key in enumerate(keys):
                expected = project(problem, x[None], "second", times, key=key, include_noise=True)
                check_column(out, i, expected)
    for i in range(features):
        expected = project(
            problem,
            x[None],
            "second",
            times,
            key=None,
            include_noise=False,
            latent_loading=rotation[:, i] if features > 1 else None,
        )
        check_column(latent, i, expected)


def check_column(result, i, expected):
    for values, reference in zip((result.component_means, result.component_variances), expected):
        assert np.isnan(values[:, ~result.valid, i]).all()
        assert_allclose(
            values[:, result.valid, i], reference[:, result.valid], atol=1e-11, rtol=1e-11
        )


@pytest.mark.parametrize("learn_scale", [False, True])
def test_dynamic_responses_preserve_individual_draws(learn_scale):
    _, problem, x, _ = (parameter_fixture if learn_scale else delay_fixture)(features=3)
    draws = np.stack([x, x.copy()])
    draws[1, problem.indices["filter", "aux", "lag"]] = 1.4
    draws[1, problem.indices["offset", "b", "aux", 1]] = 0.7
    draws[1, problem.indices["noise", "b", "aux"]] = 0.6
    if learn_scale:
        draws[1, problem.indices["filter", "aux", "scale"]] = 0.85
    query = np.array([58.4, 0.0, 52.25, 58.4])
    keys = [("b", "aux", 1), ("a", "aux", 0)]
    actual = state_space.project(
        problem, draws, "train", query, keys=keys, include_noise=learn_scale
    )
    for i, key in enumerate(keys):
        expected = project(problem, draws, "train", query, key=key, include_noise=learn_scale)
        for batch, single in zip(actual, expected):
            assert_allclose(batch[..., i], single, atol=1e-11, rtol=1e-11)


def test_scalar_updates_preserve_draw_aligned_directions_across_chunks():
    state, _, x = prepared(features=3)
    problem = scalar_reference(state)
    draws = np.tile(x, (17, 1))
    draws[:, 0] += np.linspace(-0.3, 0.5, len(draws))
    directions = np.linalg.qr(np.random.default_rng(12).normal(size=(17, 3, 3)))[0]
    query = np.array([0.0, 1.0, 1.5, 4.3])
    actual = state_space.project(
        problem,
        draws,
        "first",
        query,
        keys=[None] * 3,
        include_noise=False,
        directions=directions,
    )
    for i in range(3):
        expected = project(
            problem,
            draws,
            "first",
            query,
            key=None,
            include_noise=False,
            latent_loading=directions[:, i],
        )
        for batch, single in zip(actual, expected):
            assert_allclose(batch[..., i], single, atol=1e-11, rtol=1e-11)


def test_variance_check_uses_each_output_scale(monkeypatch):
    problem, _, x = prepared(features=2)
    keys = [("a", "ref", 0), ("a", "ref", 1)]
    for key, row in zip(keys, np.diag([1e4, 1.0])):
        for i, value in enumerate(row):
            x[problem.indices["loading", *key, i]] = value
    query = np.array([1.0])

    def predict(variance):
        def smoother(*args):
            return lambda x: (np.zeros((1, 2)), np.diag([-1e-11, variance])[None])

        monkeypatch.setattr(state_space, "smoother", smoother)
        return state_space.project(problem, x[None], "first", query, keys=keys, include_noise=False)

    assert_allclose(predict(-1e-11)[1], 0.0)
    with pytest.raises(FloatingPointError, match="materially negative"):
        predict(-1e-6)
    with pytest.raises(FloatingPointError, match="nonfinite"):
        predict(np.nan)


@pytest.mark.parametrize("algebra", ["dense", "grouped"])
def test_posterior_rotations_match_per_key_projection(algebra):
    model = physical_model(algebra)
    times = np.array([5.0, 6.3, 9.0])
    draws, indices = selected_draws(model, None, return_indices=True)
    rotation = rotations(model.problem_, draws, model._factor_anchor_keys_, indices)
    result = model.infer_latent(times=times, max_draws=None)["train"]
    for i in range(model.problem_.features):
        expected = project(
            model.problem_,
            draws,
            "train",
            times,
            key=None,
            include_noise=False,
            latent_loading=rotation[..., i],
        )
        check_column(result, i, expected)
