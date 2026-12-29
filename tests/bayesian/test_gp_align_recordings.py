"""GPAlign with missing samples, modalities and runs."""

import numpy as np
import pytest

from multimodalsrm import Gamma, TimeSeries
from multimodalsrm._recordings import bridged, coverage
from multimodalsrm._spatial_factors import _pooled_rank
from multimodalsrm.gp_align import GPAlign
from multimodalsrm.lags import mean_delay

from .test_bayesian_whittle import gaussian_design, simulate, spec
from .test_within_person_maps import FMRI, NAMED
from .test_within_person_maps import recordings as linked

DESIGN = gaussian_design(dt=2.0)


def recordings(participants=6, duration=240, seed=80):
    """Independent time courses for each participant."""
    return {
        f"s{i}": simulate(DESIGN, seed + i, participants=1, factors=1, duration=duration)["s0"]
        for i in range(participants)
    }


def model(**options):
    return GPAlign(**{"noise": "white", **spec(DESIGN, 1), **options})


def linked_model(views, **options):
    return GPAlign(responses={m: NAMED[m] for m in views}, **options)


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
        dict(private={"slow": 1}),
        dict(private={"slow": 1}, cross_modal_coupling="across_subject"),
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


def test_bridged_recordings():
    data = recordings(2, 40)
    same, seen = bridged(data)
    assert all(
        same[s]["run"][m] is y and seen[s]["run"][m].all()
        for s, runs in data.items()
        for m, y in runs["run"].items()
    )
    y = data["s0"]["run"]["slow"]
    keep = np.r_[2:6, 9 : len(y.times)]
    data["s0"]["run"]["slow"] = TimeSeries(y.values[keep], y.times[keep])
    full, seen = bridged(data)
    x = full["s0"]["run"]["slow"]
    np.testing.assert_allclose(x.times, y.times)
    np.testing.assert_array_equal(np.flatnonzero(seen["s0"]["run"]["slow"]), keep)
    np.testing.assert_array_equal(x.values[keep], y.values[keep])
    np.testing.assert_allclose(x.values[7], (y.values[5] + y.values[9]) / 2)
    np.testing.assert_allclose(x.values[0], y.values[keep].mean(0))
    # One lost channel is bridged and the others still say what happened.
    mask = np.ones_like(y.values, bool)
    mask[4:7, 0] = False
    assert mask.shape[1] > 2
    data["s0"]["run"]["slow"] = TimeSeries(y.values, y.times, mask)
    full, seen = bridged(data)
    assert seen["s0"]["run"]["slow"].all()
    np.testing.assert_array_equal(full["s0"]["run"]["slow"].values[:, 1:], y.values[:, 1:])


VIEWS = ("eeg", "pupil", "fmri")
PUPIL = mean_delay(Gamma(6.0, 0.2, 0.0))
LACKING = {"s0": "eeg", "s1": "pupil", "s2": "pupil", "s3": "fmri"}


def lacking(data):
    """The first person lacks the reference, which also changes the order of the modalities."""
    return {
        s: {
            run: {m: y for m, y in views.items() if m != LACKING.get(s)}
            for run, views in runs.items()
        }
        for s, runs in data.items()
    }


def people(maps, seed, **options):
    """Twelve people with maps as the setting assumes them."""
    options = {"people": 12, "views": VIEWS, **options}
    return linked(seed, common=maps == "across_subject", **options)


def close(fit, within=0.4):
    assert fit.common_rank == 1 and fit.search["settled"]
    assert abs(fit.mean_delay["fmri"].value - mean_delay(FMRI)) < within
    assert abs(fit.mean_delay["pupil"].value - PUPIL) < within
    assert all(0 < d.se < 1 for d in fit.mean_delay.values())


def gapped(data, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for s, runs in data.items():
        out[s] = {}
        for run, views in runs.items():
            out[s][run] = dict(views)
            for m in views.keys() - {"eeg"}:
                y = views[m]
                a, n = int(rng.integers(5, 0.7 * len(y.times))), len(y.times) // 10
                out[s][run][m] = masked(y, a, a + n)
    return out


@pytest.mark.parametrize("maps", ["within_subject", "across_subject"])
def test_linked_maps_without_a_modality(maps):
    data = people(maps, 1)
    fit = linked_model(VIEWS, n_factors=1, length_scale=3.0, cross_modal_coupling=maps).fit(
        lacking(data)
    )
    close(fit)
    counts = {m: row["people"] for m, row in fit.search["recordings"].items()}
    assert counts == dict(eeg=11, pupil=10, fmri=11)
    assert set(fit.maps["s0"]) == {"pupil", "fmri"}
    if maps == "within_subject":
        assert (fit.mean_delay["pupil"].df, fit.mean_delay["fmri"].df) == (9, 10)
        assert set(fit.search["leave_one_out"]["fmri"]) == set(data)
    else:
        assert not fit.screen["reversed"]
    fit.report()


@pytest.mark.parametrize("maps", ["within_subject", "across_subject"])
def test_linked_maps_with_missing_samples(maps):
    data = people(maps, 2, people=8)
    gaps = gapped(data)
    estimator = linked_model(VIEWS, n_factors=1, length_scale=3.0, cross_modal_coupling=maps)
    fit = estimator.fit(gaps)
    close(fit)
    assert fit.search["recordings"]["fmri"]["missing"] > 0.05
    assert "missing samples left out: pupil" in fit.summary()
    # Leaving people out is not the same as participant scores.
    assert ("participant scores" in fit.summary()) == (maps == "across_subject")
    # What lies behind a mask does not matter.
    for runs in gaps.values():
        y = runs["run"]["fmri"]
        values = np.where(y.mask, y.values, -50.0)
        runs["run"]["fmri"] = TimeSeries(values, y.times, y.mask)
    again = estimator.fit(gaps, uncertainty="none")
    assert again.mean_delay["fmri"].value == pytest.approx(fit.mean_delay["fmri"].value, abs=1e-6)


@pytest.mark.parametrize("maps", ["within_subject", "across_subject"])
def test_linked_maps_with_uneven_runs(maps):
    whole = people(maps, 3, people=9, duration=320)

    def part(y, lo, hi):
        keep = (y.times >= lo) & (y.times < hi)
        return TimeSeries(y.values[keep], y.times[keep])

    data = {
        s: {
            run: {m: part(y, *span) for m, y in runs["run"].items()}
            for run, span in dict(a=(0, 200), b=(200, 320)).items()
        }
        for s, runs in whole.items()
    }
    del data["s0"]["b"]  # no second run
    del data["s1"]["b"]["fmri"]  # the slowest modality in one run only
    del data["s2"]["b"]["fmri"], data["s2"]["b"]["pupil"]  # one modality left there
    fit = linked_model(VIEWS, n_factors=1, length_scale=3.0, cross_modal_coupling=maps).fit(data)
    close(fit)
    assert set(fit.maps["s2"]) == set(VIEWS)


def test_linked_maps_need_people_with_each_modality():
    data = people("across_subject", 1)
    for s in list(data)[:5]:
        del data[s]["run"]["pupil"]
    with pytest.raises(ValueError, match="eight participants with each modality"):
        linked_model(VIEWS, n_factors=1, cross_modal_coupling="across_subject").fit(data)


def test_missing_modality_with_one_time_course_and_one_map():
    data = people("across_subject", 4)
    # Everybody gets the first person's activity.
    rng = np.random.default_rng(4)
    for s in list(data)[1:]:
        for m, y in data["s0"]["run"].items():
            noise = rng.normal(size=y.values.shape)
            data[s]["run"][m] = TimeSeries(y.values + noise, y.times)
    fit = linked_model(
        VIEWS, n_factors=1, latent="shared", cross_modal_coupling="across_subject"
    ).fit(lacking(data))
    assert fit.common_rank == 1 and fit.search["settled"]
    agreement = fit.search["agreement"]
    assert agreement["shared"].all() and agreement["pupil"]["correlation"][0] > 0.5


def test_functional_alignment_covers_people_with_the_modality():
    data = lacking(people("across_subject", 7))
    n = data["s0"]["run"]["fmri"].values.shape[1]
    fit = linked_model(
        VIEWS,
        n_factors=1,
        cross_modal_coupling="across_subject",
        within_modality_alignment={"fmri": np.arange(n) // 5},
    ).fit(data)
    close(fit)
    assert set(fit.alignment.transforms) == set(data) - {"s3"}


def test_extra_directions_with_uneven_recordings():
    """The common map must cancel among the people who have each pair."""
    rng = np.random.default_rng(6)
    for k in (1, 2):
        maps = {pair: 0.03 * rng.normal(size=(20, 5, 5)) for pair in ((0, 1), (0, 2), (1, 2))}
        for block in maps.values():
            block[:, :k, :k] += np.diag([1, 0.4][:k])
        maps[0, 1][:5] = maps[0, 2][:5] = 0  # five people lack the first view
        maps[0, 2][15:] = maps[1, 2][15:] = 0  # five lack the third
        screen = _pooled_rank(maps, 3)
        assert screen["rank"] == k
        assert screen["extra_threshold"] < 0.2 < screen["threshold"]
