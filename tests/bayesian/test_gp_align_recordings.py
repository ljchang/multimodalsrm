"""GPAlign with missing samples, modalities and runs."""

import numpy as np
import pytest

from multimodalsrm import TimeSeries
from multimodalsrm._recordings import coverage
from multimodalsrm.gp_align import GPAlign

from .test_bayesian_whittle import gaussian_design, simulate, spec

DESIGN = gaussian_design(dt=2.0)


def recordings(participants=6, duration=240, seed=80):
    """Independent time courses for each participant."""
    return {
        f"s{i}": simulate(DESIGN, seed + i, participants=1, factors=1, duration=duration)["s0"]
        for i in range(participants)
    }


def model(**options):
    return GPAlign(**{"noise": "white", **spec(DESIGN, 1), **options})


def masked(y, start, stop):
    mask = np.ones_like(y.values, bool)
    mask[start:stop] = False
    return TimeSeries(np.where(mask, y.values, 1e3), y.times, mask)


def test_recordings_that_leave_a_delay_undetermined():
    data = recordings(3, 40)
    a, b = data["s0"]["run"]["fast"], data["s0"]["run"]["slow"]

    def compiled(first, match):
        with pytest.raises(ValueError, match=match):
            model()._compile({**data, "s0": first})

    compiled({"run": {"fast": a}}, "s0 needs two or more modalities recorded together")
    compiled({"run": {"fast": a}, "other": {"slow": b}}, "recorded together")
    compiled({"run": {"fast": a, "slow": b}, "other": {"fast": a}}, "nobody has slow in run other")
    compiled({"run": {"fast": a, "slow": TimeSeries(b.values, b.times + 100)}}, "overlap")
    compiled({"run": {"fast": a, "slow": b, "eda": b}}, "no response given for eda")
    responses = dict.fromkeys(("a", "b", "c", "d"), "identity")
    apart = {"s0": {"run": {"a": a, "b": b}}, "s1": {"run": {"c": a, "d": b}}}
    with pytest.raises(ValueError, match="nobody has together"):
        GPAlign._validate(apart, responses)
    GPAlign._validate({**apart, "s2": {"run": {"b": b, "c": a}}}, responses)


@pytest.mark.parametrize(
    "options",
    [
        dict(cross_modal_coupling="within_subject"),
        dict(cross_modal_coupling="across_subject"),
        dict(private={"slow": 1}),
        dict(response_delay="partial"),
    ],
)
def test_options_that_need_complete_recordings(options):
    data = recordings(3, 40)
    views = data["s0"]["run"]
    y = views["slow"]
    keep = np.r_[0:5, 9 : len(y.times)]
    gaps = (masked(y, 5, 9), TimeSeries(y.values[keep], y.times[keep]))
    for slow in gaps:
        views["slow"] = slow
        with pytest.raises(ValueError, match="requires complete recordings"):
            model(**options).fit(data)
    del views["slow"]
    with pytest.raises(ValueError, match="every modality"):
        model(**options).fit(data)
    data["s0"] = {"other": {"fast": views["fast"], "slow": y}}
    with pytest.raises(ValueError, match="same runs"):
        model(**options).fit(data)


def test_methods_that_need_complete_recordings():
    data = recordings(3, 40)
    data["s0"]["run"]["slow"] = masked(data["s0"]["run"]["slow"], 5, 9)
    for method in ("select_rank", "fit_conditional", "test_pairing"):
        with pytest.raises(ValueError, match=method):
            getattr(model(), method)(data)


def test_coverage():
    data = recordings(3, 40)
    n = len(data["s0"]["run"]["slow"].times)
    whole = coverage(data)
    assert whole == {m: dict(people=3, missing=0) for m in ("fast", "slow")}
    data["s0"]["run"]["slow"] = masked(data["s0"]["run"]["slow"], 2, 5)
    y = data["s1"]["run"]["slow"]
    data["s1"]["run"]["slow"] = TimeSeries(np.delete(y.values, 3, 0), np.delete(y.times, 3))
    del data["s2"]["run"]["slow"]
    found = coverage(data)
    assert found["fast"] == whole["fast"]
    assert found["slow"]["people"] == 2
    assert found["slow"]["missing"] == pytest.approx(4 / (2 * n))


def test_missing_samples():
    data = recordings()
    rng = np.random.default_rng(0)
    whole = model()
    complete = whole.fit(data)
    assert complete.mean_delay["slow"].df is None
    gapped, dropped = {}, {}
    for s, runs in data.items():
        y = runs["run"]["slow"]
        a = int(rng.integers(5, len(y.times) - 15))
        keep = np.r_[0:a, a + 8 : len(y.times)]
        gapped[s] = {"run": {**runs["run"], "slow": masked(y, a, a + 8)}}
        dropped[s] = {"run": {**runs["run"], "slow": TimeSeries(y.values[keep], y.times[keep])}}
    # The same estimator takes the new pattern of gaps.
    fit = whole.fit(gapped)
    delay = fit.mean_delay["slow"]
    assert fit.search["settled"] and abs(delay.value - complete.mean_delay["slow"].value) < 0.3
    assert delay.df == fit.peak_delay["slow"].df == 5 and 0 < delay.se < 1
    assert fit.search["recordings"]["slow"]["missing"] > 0
    assert "missing samples left out: slow" in fit.summary()
    assert "intervals from participant scores" in fit.summary()
    # A masked sample and one whose time is left out are the same, and the
    # values behind a mask do not matter.
    other = model().fit(dropped)
    np.testing.assert_allclose(other.x, fit.x, rtol=1e-6, atol=1e-8)
    # Complete recordings are fitted as before afterwards.
    again = whole.fit(data)
    assert again.mean_delay["slow"].df is None
    np.testing.assert_allclose(again.x, complete.x, rtol=1e-8)
    fit.report()


@pytest.mark.parametrize("latent", ["idiosyncratic", "shared", "partial"])
def test_missing_modality(latent):
    if latent == "idiosyncratic":
        data = recordings()
    else:
        data = simulate(DESIGN, 15, participants=6, factors=1, duration=240)
    rng = np.random.default_rng(1)
    for runs in data.values():
        y = runs["run"]["fast"]
        noise = 0.3 * rng.normal(size=y.values.shape)
        runs["run"]["third"] = TimeSeries(y.values + noise, y.times)
    # The first participant lacks one, which changes the order of the modalities.
    for s, m in (("s0", "fast"), ("s1", "slow"), ("s2", "slow"), ("s3", "third")):
        del data[s]["run"][m]
    parts = spec(DESIGN, 1)
    parts["responses"] = {**parts["responses"], "third": parts["responses"]["fast"]}
    fit = GPAlign(latent=latent, noise="white", **parts).fit(data, uncertainty="robust")
    delay = fit.mean_delay["slow"]
    assert fit.search["settled"] and 0 < delay.se < 1
    # Four participants have the slow modality.
    assert delay.df == 3
    assert fit.search["recordings"]["slow"]["people"] == 4
    assert "participants with each modality:" in fit.summary()
    assert set(fit.maps["s1"]) == {"fast", "third"}
    assert np.isfinite(list(fit.report()["total_explained_variance"].values())).all()


def test_missing_run():
    first, second = recordings(5, 160), recordings(5, 160)
    data = {s: {"a": first[s]["run"], "b": second[s]["run"]} for s in first}
    del data["s4"]["b"]
    fit = model().fit(data)
    delay = fit.mean_delay["slow"]
    assert fit.search["settled"] and delay.df is None and 0 < delay.se < 1
    assert set(fit.time_courses["a"]) == set(data)
    assert set(fit.time_courses["b"]) == set(data) - {"s4"}
    assert all(np.linalg.norm(x) > 0 for x in fit.time_courses["b"].values())
    assert "missing samples" not in fit.summary()
    assert np.isfinite(fit.report()["synchrony"]["total_shared"])


def test_robust_needs_two_people_with_each_modality():
    data = recordings(3, 120)
    data["s0"]["run"]["slow"] = masked(data["s0"]["run"]["slow"], 5, 9)
    alone = {"s0": data["s0"]}
    with pytest.raises(ValueError, match="two or more people"):
        model().fit(alone, uncertainty="robust")
    # One person has no participant scores, and keeps the Hessian.
    assert model().fit(alone).mean_delay["slow"].df is None
