"""Native-time shared response models for multimodal observations."""

from ._version import __version__
from .alignment import temporal_isc, time_segment_matching
from .coupling import CouplingResult, evaluate_coupling
from .data import TimeSeries
from .estimator import MultimodalSRM
from .inspection import KernelEstimate
from .kernels import (
    BatemanSCR,
    DilatedDoubleGamma,
    DoubleGamma,
    Gamma,
    Gaussian,
    Identity,
    KernelPrior,
    Normal,
    Response,
    SampledKernel,
)
from .lags import LagScan, mean_delay, peak_delay, scan_lags
from .posterior_results import PosteriorSeriesResult
from .results import SeriesResult
from .selection import (
    ModelComparisonResult,
    ModelSelectionResult,
    NestedCrossValidationResult,
    compare_models,
    nested_cross_validate,
    select_model,
)
from .spectral import SpectralResponses, SpectralTiming, estimate_responses, transfer_function
from .validation import CrossValidationResult, LeaveOneRunOut, cross_validate

__all__ = [
    "__version__",
    "TimeSeries",
    "temporal_isc",
    "time_segment_matching",
    "Identity",
    "Gaussian",
    "Gamma",
    "DoubleGamma",
    "DilatedDoubleGamma",
    "BatemanSCR",
    "SampledKernel",
    "Response",
    "Normal",
    "KernelPrior",
    "SeriesResult",
    "PosteriorSeriesResult",
    "MultimodalSRM",
    "KernelEstimate",
    "scan_lags",
    "LagScan",
    "mean_delay",
    "peak_delay",
    "evaluate_coupling",
    "CouplingResult",
    "estimate_responses",
    "SpectralResponses",
    "SpectralTiming",
    "transfer_function",
    "LeaveOneRunOut",
    "cross_validate",
    "CrossValidationResult",
    "compare_models",
    "select_model",
    "nested_cross_validate",
    "ModelComparisonResult",
    "ModelSelectionResult",
    "NestedCrossValidationResult",
]
