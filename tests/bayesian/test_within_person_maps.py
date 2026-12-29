"""Maps of each person's own, read out from recordings they were not learned from."""

import numpy as np
import pytest

from multimodalsrm import DilatedDoubleGamma, Gamma, Gaussian, Identity, Response, TimeSeries
from multimodalsrm._within_person import evidence, project
from multimodalsrm.bayesian.whittle import _matern32, _respond
from multimodalsrm.gp_align import GPAlign
from multimodalsrm.lags import mean_delay, peak_delay

FMRI = DilatedDoubleGamma(lag=1.5)  # peaks at 6.5 s, away from the 5 s template
NAMED = {"eeg": "identity", "pupil": "pupil", "fmri": "hrf"}


def recordings(seed, *, people=8, share=0.5, duration=240, views=("eeg", "fmri"), common=False):
    """People with maps of their own, or one in common. ``share`` of each view's activity is coupled."""
    kernels = {
        "eeg": (Identity(), 0.5, 12),
        "pupil": (Gamma(6.0, 0.2, 0.0), 0.5, 3),
        "fmri": (FMRI, 2.0, 15),
    }
    rng = np.random.default_rng(seed)
    grid = np.arange(-40, duration + 10, 0.05)
    data, first = {}, {}
    for i in range(people):
        latent = _matern32(rng, grid, 3.0, 1)
        data[f"s{i}"] = {"run": {}}
        for m in views:
            kernel, dt, n = kernels[m]
            times = np.arange(round(duration / dt)) * dt
            drive = _respond(kernel, latent, grid, times)
            own = _matern32(rng, times, 3.0, 1)
            weights = rng.normal(size=n)
            if common:
                weights = first.setdefault(m, weights)
            x = np.sqrt(share) * drive / drive.std() * weights
            x = x + np.sqrt(1 - share) * own / own.std() * rng.normal(size=n)
            x = x + rng.normal(size=(len(times), n))
            data[f"s{i}"]["run"][m] = TimeSeries(x, times)
    return data


def model(views=("eeg", "fmri"), **options):
    responses = {m: NAMED[m] for m in views}
    return GPAlign(responses=responses, cross_modal_coupling="within_subject", **options)


def test_recovers_a_delay_away_from_the_starting_response():
    data = recordings(0)
    fit = model(n_factors=1).fit(data)
    delay = fit.peak_delay["fmri"]
    assert fit.common_rank == 1
    assert abs(delay.value - peak_delay(FMRI)) < 0.4
    assert abs(fit.mean_delay["fmri"].value - mean_delay(FMRI)) < 0.4
    # Maps are given in the features, one per person.
    assert fit.maps["s0"]["eeg"].shape == (12, 1) and fit.maps["s0"]["fmri"].shape == (15, 1)
    assert fit.search["person_screen"]["rank"] == 1


def test_no_direction_without_coupling():
    fits = [model(n_factors=1).fit(recordings(s, share=0.0), uncertainty="none") for s in range(4)]
    assert [f.common_rank for f in fits] == [0] * 4
    for fit in fits:
        assert np.isnan(fit.peak_delay["fmri"].value)
        assert fit.peak_delay["fmri"].status == "no common direction"
        assert np.isnan(fit.mean_delay["fmri"].value)
        assert fit.mean_delay["fmri"].status == "no common direction"
        assert "no common direction" in fit.summary()


def test_three_modalities():
    views = ("eeg", "pupil", "fmri")
    fit = model(views, n_factors=1).fit(recordings(1, views=views))
    assert fit.common_rank == 1
    assert abs(fit.peak_delay["fmri"].value - peak_delay(FMRI)) < 0.4
    assert abs(fit.peak_delay["pupil"].value - peak_delay(Gamma(6.0, 0.2, 0.0))) < 0.3


def test_a_stretch_does_not_shape_its_own_readout():
    """Changing the first quarter of a recording changes the maps of the others, not its own."""
    data = recordings(2, people=1)
    views = data["s0"]["run"]
    kernels = {"eeg": Identity(), "fmri": DilatedDoubleGamma()}
    names, first = ["eeg", "fmri"], slice(0, 30)
    before = project(data, names, kernels, 1)[0]["s0"]["run"]["fmri"][first, 0]
    x = np.array(views["fmri"].values)
    x[first] *= 3
    changed = {"s0": {"run": dict(views, fmri=TimeSeries(x, views["fmri"].times))}}
    after = project(changed, names, kernels, 1)[0]["s0"]["run"]["fmri"][first, 0]
    assert abs(np.corrcoef(before, after)[0, 1]) > 1 - 1e-10


def test_evidence_counts_people():
    same = {f"s{i}": np.full((4, 1), 1.0) for i in range(12)}
    split = {f"s{i}": np.full((4, 1), (-1.0) ** i) for i in range(12)}
    assert evidence(same)[0] < 0.01 < 0.2 < evidence(split)[0]


def test_short_recordings_are_refused():
    with pytest.raises(ValueError, match="slow samples"):
        model(n_factors=1).fit(recordings(3, duration=24))


def test_errors_come_from_leaving_people_out():
    data = recordings(4)
    fit = model(n_factors=1).fit(data)
    delay = fit.peak_delay["fmri"]
    left = fit.search["leave_one_out"]["fmri"]
    assert list(left) == list(data) and delay.df == len(data) - 1
    x = np.array(list(left.values()))
    assert delay.se == pytest.approx(np.sqrt(7 / 8 * np.sum((x - x.mean()) ** 2)))
    average = fit.mean_delay["fmri"]
    y = np.array(list(fit.search["leave_one_out_mean"]["fmri"].values()))
    assert average.df == len(data) - 1
    assert average.se == pytest.approx(np.sqrt(7 / 8 * np.sum((y - y.mean()) ** 2)))
    # Undo the share of each move that comes back through the maps. A warm refit
    # then reaches the solution of a separate fit of the same series.
    slope = fit.search["relearned"]["slope"][0, 0]
    left = {s: x.mean() + (v - x.mean()) * (1 - slope) for s, v in left.items()}
    names, kernels = ["eeg", "fmri"], {"eeg": Identity(), "fmri": DilatedDoubleGamma()}
    shift = delay.value - peak_delay(kernels["fmri"])
    series = project(data, names, kernels, 1, {"fmri": shift})[0]
    for s in ("s0", "s5"):  # s0 holds the sign anchor
        rest = {
            q: {"run": {m: TimeSeries(x, data[q]["run"][m].times) for m, x in v["run"].items()}}
            for q, v in series.items()
            if q != s
        }
        alone = GPAlign(n_factors=1, responses={m: NAMED[m] for m in names}).fit(
            rest, uncertainty="none"
        )
        assert left[s] == pytest.approx(alone.peak_delay["fmri"].value, abs=0.02)


def test_moving_a_recording_moves_the_delay_as_far():
    """Maps learned once at the starting response hold the delay back near it."""
    data = recordings(5, share=0.25)

    def moved(by):
        return {
            s: {
                "run": dict(
                    v["run"], fmri=TimeSeries(v["run"]["fmri"].values, v["run"]["fmri"].times + by)
                )
            }
            for s, v in data.items()
        }

    # Times are exact here, so only the starting response stays behind.
    fits = [model(n_factors=1).fit(moved(by), uncertainty="none") for by in (-2.0, 0.0)]
    assert all(f.search["relearned"]["settled"] for f in fits)
    early, late = (f.peak_delay["fmri"].value for f in fits)
    assert late - early == pytest.approx(2.0, abs=0.1)


def test_one_unsettled_refit_is_named_alone(monkeypatch):
    data = recordings(4)
    ready, solve, calls = GPAlign._ready, GPAlign._solve, []

    def refit(self, series):
        if len(series) == len(data) - 1:
            calls.append(0)
        return ready(self, series)

    def unsettled(self, lik, *args, **kwargs):
        best = solve(self, lik, *args, **kwargs)
        if lik.people == len(data) - 1:
            calls[-1] += 1
            if len(calls) == 1 and calls[-1] == 1:
                best.update(settled=False, stop="converged")  # goes on from there
            if len(calls) == 3:
                best.update(settled=False, stop="budget")
        return best

    monkeypatch.setattr(GPAlign, "_ready", refit)
    monkeypatch.setattr(GPAlign, "_solve", unsettled)
    with pytest.warns(UserWarning, match="the fit without s2 did not converge"):
        fit = model(n_factors=1).fit(data)
    assert len(calls) == len(data) and calls[0] == 2 and calls[2] == 1
    left = fit.search["leave_one_out"]["fmri"]
    assert [s for s, x in left.items() if np.isnan(x)] == ["s2"]
    assert np.isnan(fit.peak_delay["fmri"].se) and np.isnan(fit.mean_delay["fmri"].se)


def test_no_interval_when_the_delay_follows_the_maps(monkeypatch):
    monkeypatch.setattr(GPAlign, "_feedback", lambda *args: np.full((2, 1, 1), 1.2))
    with pytest.warns(UserWarning, match="as far as the delay that the maps are learned with"):
        fit = model(n_factors=1).fit(recordings(4))
    assert np.isfinite(list(fit.search["leave_one_out"]["fmri"].values())).all()
    assert np.isnan(fit.peak_delay["fmri"].se) and np.isnan(fit.mean_delay["fmri"].se)


def test_a_response_at_a_bound_keeps_the_interval_of_its_average_delay():
    """The peak has no interval there, and the other modality keeps both of its own."""
    views = ("eeg", "pupil", "fmri")
    # The simulated pupil has shape 6, outside of these bounds.
    pupil = Response(
        Gamma(12.0, 0.1), fixed={"lag": 0.0}, bounds={"shape": (11.0, 40.0), "scale": (0.02, 1.0)}
    )
    responses = {"eeg": "identity", "pupil": pupil, "fmri": "hrf"}
    data = recordings(1, views=views)
    for coupling in ("within_subject", "none"):
        fit = GPAlign(n_factors=1, responses=responses, cross_modal_coupling=coupling).fit(data)
        assert [hit.partition("=")[0] for hit in fit.search["bounds"]] == ["pupil.shape"]
        assert fit.peak_delay["pupil"].status == "at bound"
        assert np.isnan(fit.peak_delay["pupil"].se)
        average = fit.mean_delay["pupil"]
        assert average.se > 0 and abs(average.value - 1.2) < 0.3
        assert fit.peak_delay["fmri"].se > 0 and fit.mean_delay["fmri"].se > 0
        average, peak = (line for line in fit.summary().splitlines() if line.startswith("pupil "))
        assert "interval" in average and "interval" not in peak


def test_no_interval_with_the_onset_at_a_bound():
    """The response could then only move by changing its shape."""
    late = Response(DilatedDoubleGamma(), bounds={"lag": (-1.0, 0.5), "peak_scale": (0.7, 1.5)})
    responses = {"eeg": "identity", "fmri": late}  # simulated with an onset of 1.5 s
    fit = GPAlign(n_factors=1, responses=responses).fit(recordings(0))
    assert any(hit.startswith("fmri.lag=") for hit in fit.search["bounds"])
    assert np.isfinite(fit.mean_delay["fmri"].value)
    assert np.isnan(fit.mean_delay["fmri"].se) and np.isnan(fit.peak_delay["fmri"].se)


@pytest.mark.parametrize("route", ["participant blocks", "autodiff", "conjugate gradients"])
def test_a_response_pressed_against_a_bound_leaves_the_others_their_intervals(monkeypatch, route):
    """The curvature is negative along it. The others' errors are those with it fixed there."""
    from multimodalsrm.bayesian import whittle

    latent = "idiosyncratic" if route == "participant blocks" else "shared"
    if route == "conjugate gradients":
        monkeypatch.setattr(whittle, "DENSE_HESSIAN", 0)
    # The simulated pupil peaks at 1 s, well before these bounds.
    late = Gaussian(width=0.5, lag=4.0)
    free = Response(late, fixed={"width": 0.5}, bounds={"lag": (3.0, 6.0)})
    fixed = Response(late.with_parameters(lag=3.0), estimate=False)
    data = recordings(0, views=("eeg", "pupil", "fmri"))

    def fitted(pupil, **options):
        responses = {"eeg": "identity", "pupil": pupil, "fmri": "hrf"}
        model = GPAlign(n_factors=1, responses=responses, latent=latent, length_scale=3.0)
        return model, model.fit(data, **options)

    for options in ({}, {"uncertainty": "robust"}):
        model, fit = fitted(free, **options)
        _, reference = fitted(fixed, **options)
        assert fit.hessian["method"] == route
        assert fit.hessian["held"] == ["pupil.lag"] and fit.hessian["negative"] == 0
        for delays, expected in (
            (fit.mean_delay, reference.mean_delay),
            (fit.peak_delay, reference.peak_delay),
        ):
            assert delays["pupil"].status == "at bound" and np.isnan(delays["pupil"].se)
            assert delays["fmri"].status == "untested"
            assert delays["fmri"].value == pytest.approx(expected["fmri"].value, abs=0.02)
            assert delays["fmri"].se == pytest.approx(expected["fmri"].se, rel=0.03)

    # At a bound with the objective falling back inside: not a minimum, so not held.
    v = fit.x.copy()
    v[model.free["fmri", "lag"]] = model.problem.bounds[model.free["fmri", "lag"]][1]
    assert list(model._pressed(v, model._ready(data)[1])) == [("pupil", "lag")]
