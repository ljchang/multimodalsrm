"""Response families whose transfer function is integrated numerically, and the transfer functions themselves."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from multimodalsrm import (
    BatemanSCR,
    DoubleGamma,
    Gamma,
    Gaussian,
    Identity,
    Response,
    peak_delay,
)
from multimodalsrm.spectral import estimate_responses, transfer_function

from .test_spectral import TWO, TWO_RESPONSES, model, simulate

pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")


@pytest.mark.parametrize(
    "truth, start, options",
    [
        (
            DoubleGamma(peak_scale=0.9, lag=0.5),
            DoubleGamma(peak_scale=1.2, lag=0.0),
            dict(
                fixed={
                    "peak_shape": 6.0,
                    "undershoot_shape": 16.0,
                    "undershoot_scale": 1.0,
                    "undershoot_ratio": 1 / 6,
                },
                bounds={"lag": (-5.0, 5.0), "peak_scale": (0.4, 2.0)},
            ),
        ),
        (
            BatemanSCR(0.7, 3.0, 1.0),
            BatemanSCR(0.7, 2.0, 0.0),
            dict(fixed={"rise": 0.7}, bounds={"decay": (0.8, 10.0), "lag": (-5.0, 5.0)}),
        ),
    ],
)
def test_numerically_transformed_families_recover_peak_delay(truth, start, options):
    design = {"fast": TWO["fast"], "x": (truth, 1.0, 6, 0.5)}
    responses = {"fast": TWO_RESPONSES["fast"], "x": Response(start, **options)}
    # Two rounds: these transforms are integrated numerically, which makes a round slow.
    data = simulate(7, design, subjects=10, duration=400.0)
    result = estimate_responses(model(responses), data, rounds=2)
    assert abs(peak_delay(result.kernels["x"]) - peak_delay(truth)) < 0.4
    kernel, reference = result.kernels["x"], result.kernels["fast"]
    assert result.peak_delay["x"].value == peak_delay(kernel) - peak_delay(reference)

    def variance(k):
        t = np.linspace(*k.support, 8193)
        weights = np.abs(k.evaluate(t))
        return np.average((t - np.average(t, weights=weights)) ** 2, weights=weights)

    d = variance(kernel) - variance(reference)
    assert result.squared_width_difference["x"].value == pytest.approx(d)
    assert result.relative_width["x"].value == pytest.approx(np.sign(d) * np.sqrt(abs(d)))


@pytest.mark.parametrize(
    "kernel",
    [
        Gaussian(2.0, 1.5),
        Gamma(4.0, 1.2, 0.5),
        DoubleGamma(),
    ],
)
def test_transfer_function_is_the_fourier_transform_up_to_scale(kernel):
    omega = 2 * np.pi * np.linspace(0.005, 0.2, 40)
    lo, hi = kernel.support
    grid = np.arange(lo, hi, 0.002)
    direct = (kernel.evaluate(grid)[None, :] * np.exp(-1j * np.outer(omega, grid))).sum(1) * 0.002
    ratio = transfer_function(kernel, omega) / direct
    assert_allclose(ratio, ratio[0], rtol=2e-3)
    assert abs(ratio[0].imag) < 2e-3 * abs(ratio[0])


def test_transfer_function_of_identity_and_bad_input():
    assert_allclose(transfer_function(Identity(), [0.1, 1.0]), [1, 1])
    with pytest.raises(ValueError, match="response kernel"):
        transfer_function("gaussian", [0.1])
