"""Short regular-clock data with a delayed haemodynamic response."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from multimodalsrm import DilatedDoubleGamma, TimeSeries


def hrf_recording():
    rng = np.random.default_rng(0)
    t = np.arange(0, 258, 2.1)
    x = gaussian_filter1d(rng.normal(size=3200), 10)
    y = np.convolve(x, DilatedDoubleGamma()(np.arange(0, 55, 0.1)))[: len(x)]
    return {
        i: {
            "run": {
                name: TimeSeries(
                    (v[500::21][: len(t)] / v.std() + 0.25 * rng.normal(size=len(t)))[:, None], t
                )
                for name, v in zip("AB", (x, y))
            }
        }
        for i in range(6)
    }
