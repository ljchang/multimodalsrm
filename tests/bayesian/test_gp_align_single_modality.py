"""GPAlign on one modality: people aligned through a time course they share."""

import numpy as np
import pytest

from multimodalsrm import TimeSeries
from multimodalsrm.gp_align import GPAlign


def recordings(own=0.0, people=6, features=10, samples=150, step=2.0, seed=3):
    """A smooth time course everyone shares, plus an own one with variance share ``own``."""
    rng = np.random.default_rng(seed)
    times = np.arange(samples) * step

    def smooth():
        z = np.convolve(rng.normal(size=samples + 8), np.hanning(9), "valid")
        return (z - z.mean()) / z.std()

    shared, maps, data = smooth(), {}, {}
    for i in range(people):
        maps[f"s{i}"] = w = rng.normal(size=features)
        z = np.sqrt(1 - own) * shared + np.sqrt(own) * smooth()
        y = np.outer(z, w) + rng.normal(size=(samples, features))
        data[f"s{i}"] = {"run": {"fmri": TimeSeries(y, times)}}
    return data, shared, maps


def model(**options):
    return GPAlign(
        **{"n_factors": 1, "latent": "shared", "responses": {"fmri": "identity"}, **options}
    )


def test_one_modality_is_aligned_on_a_shared_time_course():
    data, shared, maps = recordings()
    fit = model().fit(data)
    assert fit.latent == "shared" and fit.peak_delay == {} and fit.mean_delay == {}
    signs = []
    for person, w in maps.items():
        r = np.corrcoef(fit.maps[person]["fmri"][:, 0], w)[0, 1]
        assert abs(r) > 0.9
        signs.append(np.sign(r))
        z = fit.time_courses["run"][person][:, 0]
        truth = np.interp(fit.times["run"], data[person]["run"]["fmri"].times, shared)
        assert abs(np.corrcoef(z, truth)[0, 1]) > 0.9
    # One time course for everyone leaves one sign for all the maps.
    assert len(set(signs)) == 1
    assert "shared latent time courses" in fit.summary()


def test_one_modality_with_a_partly_shared_time_course():
    data, _, maps = recordings(own=0.5)
    fit = model(latent="partial").fit(data)
    assert fit.latent == "partial" and 0.2 < fit.idiosyncratic_fraction < 0.8
    assert all(abs(np.corrcoef(fit.maps[s]["fmri"][:, 0], w)[0, 1]) > 0.8 for s, w in maps.items())


def test_what_one_modality_cannot_do():
    with pytest.raises(ValueError, match='latent="shared" or "partial"'):
        model(latent="idiosyncratic")
    with pytest.raises(ValueError, match="needs a fixed response"):
        model(responses={"fmri": "hrf"})
    with pytest.raises(ValueError, match="need two or more modalities"):
        model(cross_modal_coupling="across_subject")
    with pytest.raises(ValueError, match="need two or more modalities"):
        model(response_delay="partial")
