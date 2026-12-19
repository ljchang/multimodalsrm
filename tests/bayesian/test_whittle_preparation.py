"""Whittle fits need the grouped clock but only exact MAP needs its pair lookup."""

import pickle
from unittest.mock import patch

import numpy as np

from multimodalsrm.bayesian import WhittleEstimator
from multimodalsrm.bayesian.covariance_pairs import CovariancePairs
from multimodalsrm.bayesian.grouped import GroupedSystem

from .test_bayesian_whittle import gaussian_design, simulate, spec


def test_only_exact_map_prepares_covariance_pairs():
    design = gaussian_design()
    data = simulate(design, 11, participants=2, duration=48.0)
    other = simulate(design, 12, participants=2, duration=48.0)
    with patch.object(CovariancePairs, "prepare", wraps=CovariancePairs.prepare) as prepare:
        estimator = WhittleEstimator(noise="white", **spec(design))._compile(data)
        result = estimator.fit(other, bootstrap=2)
        prepare.assert_not_called()

        exact = estimator.exact_map(result)
        assert np.isfinite(exact["objective"])
        prepare.assert_called_once()


def test_irregular_clock_caches_direct_evaluation_across_pickle():
    times = np.sort(np.random.default_rng(6).uniform(0, 50, 32))
    with patch.object(CovariancePairs, "prepare", wraps=CovariancePairs.prepare) as prepare:
        nodes = GroupedSystem.prepare(times, np.zeros(len(times), dtype=int))
        restored = pickle.loads(pickle.dumps(nodes))
        prepare.assert_not_called()
        assert restored.covariance_pairs is None
        assert pickle.loads(pickle.dumps(restored)).covariance_pairs is None
        prepare.assert_called_once()
