"""Experimental Bayesian SRM; optional runtime is loaded only when fitting."""

from .blocks import ParameterSubspace
from .calibration import ParticipantCalibration
from .fitting import SamplerConfig, SearchConfig
from .model import BayesianMultimodalSRM
from .priors import BayesianPriors, Prior, hrf_priors, lag_priors, response_priors
from .problem import BayesianProblem
from .results import GaussianMixtureSeries, TrajectorySamples
from .spectral import SpectralConfig
from .whittle import Timing, WhittleEstimator, WhittleResult, whittle_estimate

__all__ = [
    "Prior",
    "BayesianPriors",
    "hrf_priors",
    "response_priors",
    "lag_priors",
    "BayesianProblem",
    "ParameterSubspace",
    "BayesianMultimodalSRM",
    "SearchConfig",
    "SamplerConfig",
    "GaussianMixtureSeries",
    "TrajectorySamples",
    "SpectralConfig",
    "ParticipantCalibration",
    "whittle_estimate",
    "WhittleEstimator",
    "WhittleResult",
    "Timing",
]
