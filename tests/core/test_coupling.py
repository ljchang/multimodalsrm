"""Synthetic checks of the cross-participant coupling diagnostic."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.ndimage import gaussian_filter1d

from multimodalsrm import (
    CouplingResult,
    Gamma,
    Gaussian,
    Identity,
    MultimodalSRM,
    Response,
    TimeSeries,
    estimate_responses,
    evaluate_coupling,
)
from multimodalsrm.coupling import _block_results, _block_status

from ..reference.hrf import hrf_recording


def observations(seed=0, duration=600, *, unequal=False, envelope_null=False):
    rng = np.random.default_rng(seed)
    fine = np.arange(-10, duration + 10, 0.1)
    drivers = gaussian_filter1d(rng.normal(size=(2, len(fine))), 10, axis=1)
    drivers /= drivers.std(axis=1, keepdims=True)
    data = {i: {"movie": {}} for i in range(6)}
    clocks = [(0.03, 0.1), (0.81, 2.1)] if unequal else [(0, 1), (0, 1)]
    for j, (start, dt) in enumerate(clocks):
        t = np.arange(start, duration, dt)
        signal = drivers[j if envelope_null else 0]
        if j:
            signal = gaussian_filter1d(signal, 8)
        response = np.interp(t - 1.5 * j, fine, signal)
        for runs in data.values():
            x = response[:, None] * rng.normal(size=2) + 0.3 * rng.normal(size=(len(t), 2))
            if envelope_null:
                x *= np.exp(1.35 * np.sin(2 * np.pi * t[:, None] / 180))
            runs["movie"]["AB"[j]] = TimeSeries(x, t)
    return data


def mask_gap(data, person, name, rows):
    s = data[person]["movie"][name]
    x, mask = s.values.copy(), s.mask.copy()
    mask[rows, -1] = False
    x[rows, -1] = np.nan
    data[person]["movie"][name] = TimeSeries(x, s.times, mask)


def test_spectral_block_evidence_uses_original_data_once_with_jackknife():
    data = observations()
    mask_gap(data, 0, "B", slice(65, 80))
    responses = {
        "A": Response(Identity(), estimate=False),
        "B": Response(Gaussian(1, 0), bounds={"lag": (-10, 10), "width": (0.1, 4)}),
    }
    model = MultimodalSRM(n_factors=1, latent_dt=1.0, responses=responses, random_state=0)
    options = dict(rounds=1, lag_starts=1)
    plain = estimate_responses(model, data, **options)
    with patch("multimodalsrm.coupling.evaluate_coupling", wraps=evaluate_coupling) as check:
        result = estimate_responses(model, data, coupling="blocks", jackknife=True, **options)
    check.assert_called_once()
    assert result.coupling_results == {"B": evaluate_coupling(data, "A", "B")}
    assert not plain.coupling_results and result.coupling is None
    assert result.objective == plain.objective and result.kernels == plain.kernels
    assert result.status == "tested" and result.peak_delay["B"].established
    assert np.isfinite(result.peak_delay["B"].se)
    for width in (result.squared_width_difference["B"], result.relative_width["B"]):
        assert not width.established and width.status == "conditional on coupling"
    summary = result.summary()
    assert "blocks p =" in summary and "held-out r" in summary and "delay interval" in summary
    assert "does not establish widths" in summary and "not run" not in summary


def test_block_status_requires_each_piece_of_evidence():
    kernels = {"A": Identity(), "B": Gaussian(1, 2)}
    support = dict.fromkeys(kernels, (0.5, 0.2, 0.8))
    test = CouplingResult(
        "A",
        "B",
        1,
        0,
        status="tested",
        p=0.05,
        lag=2,
        lag_ci=(1, 3),
        r=0.5,
        r_ci=(0.2, 0.8),
        support=support,
    )
    for delay in (1, 2, 3):
        assert _block_status(test, delay, kernels) == "established"
    for change, reason in [
        (dict(p=None, reason="missing B"), "unavailable (missing B)"),
        (dict(p=0.051), "not established (block test p"),
        (dict(lag_ci=None, timing_reason="ambiguous"), "unavailable (delay interval: ambiguous)"),
        (
            dict(r_ci=None, effect_reason="too short"),
            "unavailable (held-out effect interval: too short)",
        ),
        (dict(r_ci=(0, 0.8)), "not established (held-out effect interval"),
        (
            dict(support={}, support_reason="few blocks"),
            "unavailable (within-modality support: few blocks)",
        ),
        (
            dict(support={**support, "A": (0.3, 0, 0.6)}),
            "not established (insufficient within-modality support)",
        ),
    ]:
        assert _block_status(replace(test, **change), 2, kernels).startswith(reason)
    assert "outside the block delay interval" in _block_status(test, 4, kernels)
    for delay in (-7, 7):
        assert "outside the -6 to 6 s block search" in _block_status(test, delay, kernels)
    asymmetric = {**kernels, "B": Gamma(3, 1, 0)}
    assert "no interior predicted alignment" in _block_status(test, 2, asymmetric)
    assert _block_status(replace(test, predicted_lag=2.5), 7, asymmetric) == "timing compatible"
    assert "outside" in _block_status(replace(test, predicted_lag=4), 2, asymmetric)
    for change, reason in [
        (dict(p=0.9), "block test"),
        (dict(lag_ci=None), "delay interval"),
        (dict(r_ci=(-0.1, 0.5)), "held-out"),
        (dict(support={}), "support"),
    ]:
        assert reason in _block_status(replace(test, predicted_lag=2, **change), 2, asymmetric)


def test_every_split_is_disjoint_and_has_its_complement():
    result = evaluate_coupling(observations(), "A", "B")
    assert result.block_counts == {("movie", j): (6, 6) for j in range(20)}
    assert result.block_splits == {("movie", j): 20 for j in range(20)}
    assert result.support_blocks == {"A": 12, "B": 12}
    assert len(set(result.splits)) == 20  # All balanced assignments of six people.
    for a, b in result.splits:
        assert len(a) == len(b) == 3
        assert set(a).isdisjoint(b) and set(a + b) == set(range(6))
        assert (b, a) in result.splits
    assert "20 splits" in result.summary()


def test_roster_order_has_no_effect_even_with_gaps_and_mixed_ids():
    data = observations()
    mask_gap(data, 0, "A", 34)
    mask_gap(data, 2, "B", 201)
    data["person"] = data.pop(5)
    result = evaluate_coupling(data, "A", "B", rank=2)
    assert result.p is not None and result.r is not None
    for j in range(1, len(data)):
        ids = list(data)
        rotated = {i: data[i] for i in ids[j:] + ids[:j]}
        assert evaluate_coupling(rotated, "A", "B", rank=2) == result


def test_larger_odd_roster_uses_both_modalities_and_ignores_order():
    rng = np.random.default_rng(91)
    data = {
        i: {name: TimeSeries(rng.normal(size=(504, 2)), np.arange(504)) for name in "AB"}
        for i in range(27)
    }
    result = evaluate_coupling(data, "A", "B", rank=2)
    assert result.p is not None
    assert (len(result.splits), result.units, result.patterns) == (64, 8, 128)
    for i in data:
        assert sum(i in a for a, _ in result.splits) == 32
        assert sum(i in b for _, b in result.splits) == 32
    for offset in (1, 5, 9, 13):
        rotated = {i: data[i] for i in np.roll(list(data), offset).tolist()}
        assert evaluate_coupling(rotated, "A", "B", rank=2) == result


def test_native_clocks_delay_and_support():
    result = evaluate_coupling(observations(unequal=True), "A", "B")
    assert isinstance(result, CouplingResult)
    assert result.status == "tested"
    assert result.p <= 0.05
    assert result.participants == {"A": tuple(range(6)), "B": tuple(range(6))}
    assert result.subjects == (6, 6)
    assert result.clocks["movie"]["B"]["start"] == 0.81
    assert result.clocks["movie"]["B"]["rate"] == pytest.approx(1 / 2.1)
    assert result.windows[0][2] == 0.81
    assert (result.blocks, result.units, result.patterns) == (17, 9, 256)
    assert result.group == "mirror pairs"
    assert result.ntrain + 1 + result.nscore == result.blocks
    assert result.lag_ci[0] < 1.5 < result.lag_ci[1]
    assert abs(result.lag - 1.5) < 0.5
    assert result.timing_eligible
    assert set(result.support) == {"A", "B"}
    assert all(lo > 0 for _, lo, _ in result.support.values())
    assert result.r_ci[0] > 0
    assert_allclose(result.r2_ci, np.square(result.r_ci))
    assert_allclose(result.lag_grid, np.arange(-6, 6.01, 0.25))
    assert result.test_stat == max(result.lag_profile)
    assert "Held-out effect (signed cosine)" in result.summary()
    assert "Delay in seconds" in result.summary()


def test_enumerates_one_sign_per_block_up_to_global_inversion():
    result = evaluate_coupling(observations(3, duration=180), "A", "B")
    assert result.group == "single blocks"
    assert result.blocks == result.units == 6
    assert result.patterns == 2**5
    assert result.p == 1 / 32
    assert result.r is result.lag is None
    assert "seven blocks" in result.effect_reason
    assert "eight blocks" in result.timing_reason
    assert not result.timing_eligible


def test_reverse_control_needs_mirror_groups_and_suppresses_estimates():
    short = evaluate_coupling(observations(4, duration=300), "A", "B", reverse_control=True)
    assert short.p is None and "mirror" in short.reason
    result = evaluate_coupling(observations(), "A", "B", reverse_control=True)
    assert result.p is not None
    assert result.r is result.lag is None
    assert result.effect_reason == result.timing_reason == "reversal control"
    assert not result.timing_eligible


def test_masks_exclude_only_incomplete_people_in_the_affected_modality():
    data = observations()
    mask_gap(data, 0, "A", 34)
    mask_gap(data, 1, "A", 110)
    result = evaluate_coupling(data, "A", "B")
    assert result.p is not None
    assert result.clocks["movie"]["A"]["masked"] == 2
    assert result.blocks == result.proposed == 20
    assert result.dropped["mask"] == 0
    assert result.block_counts["movie", 1] == (5, 6)
    assert result.block_counts["movie", 3] == (5, 6)
    assert "5–6 of 6 and 6 participants" in result.summary()
    # Even observed features of the incomplete person are excluded for the entire block.
    s = data[0]["movie"]["A"]
    x = s.values.copy()
    x[30:60] = 1e8
    data[0]["movie"]["A"] = TimeSeries(x, s.times, s.mask)
    assert evaluate_coupling(data, "A", "B") == result


def test_only_usable_splits_contribute_and_windows_keep_original_indices():
    data = observations()
    for i in (1, 5):
        mask_gap(data, i, "B", 30)
    result = evaluate_coupling(data, "A", "B")
    assert result.blocks == 20 and result.block_splits["movie", 1] == 16
    for i in (0, 2, 3):
        mask_gap(data, i, "B", 30)
    result = evaluate_coupling(data, "A", "B")
    assert result.blocks == 19 and result.proposed == 20
    assert result.dropped["mask"] == 1
    assert result.block_counts["movie", 1] == (6, 1)
    assert result.block_splits["movie", 1] == 0
    assert [w[1] for w in result.windows[:3]] == [0, 2, 3]
    assert result.units == 10
    for i in (0, 1, 2, 3, 5):
        mask_gap(data, i, "B", slice(30, 480))
    result = evaluate_coupling(data, "A", "B")
    assert result.blocks == 5 and len(result.block_counts) == 20
    assert result.p is None and "two participants" in result.reason


def test_masks_remove_both_orientations_of_an_unusable_partition():
    data = observations()
    for i in (4, 5):
        mask_gap(data, i, "A", slice(0, 590))
    result = evaluate_coupling(data, "A", "B")
    assert result.p is not None
    # The two people missing A must be on opposite sides so that both
    # orientations have at least two people contributing A.
    assert len(result.splits) == 12
    for a, b in result.splits:
        assert (4 in a) != (5 in a)
        assert (b, a) in result.splits
    assert set(result.block_splits.values()) == {12}


def test_changing_contributors_preserve_the_exact_sign_distribution():
    # This six-block example has no ties and passes the line screen for every sign pattern.
    data = observations(3, duration=180)
    for j in range(6):
        mask_gap(data, 2 * (j % 3) + 1, "B", 30 * j + 1)
        mask_gap(data, 2 * ((j + 1) % 3), "A", 30 * j + 20)
    target = {i: data[i]["movie"]["B"] for i in data}
    probabilities = []
    for pattern in range(32):
        signs = 1 - 2 * ((pattern >> np.arange(6)) % 2)
        for i, s in target.items():
            x = s.values * np.repeat(signs, 30)[:, None]
            data[i]["movie"]["B"] = TimeSeries(x, s.times, s.mask)
        probabilities.append(evaluate_coupling(data, "A", "B").p)
    assert sorted(probabilities) == list(np.arange(1, 33) / 32)


def test_changes_in_participant_baselines_do_not_create_spectral_lines():
    data = observations(4)
    for i, runs in data.items():
        name = "AB"[i % 2]
        s = runs["movie"][name]
        if i in (0, 3):  # People need not have the same number of features.
            runs["movie"][name] = TimeSeries(s.values[:, :1], s.times)
        mask_gap(data, i, name, slice(30 * i, 30 * i + 60))
    before = evaluate_coupling(data, "A", "B")
    for i, runs in data.items():
        name = "AB"[i % 2]
        s = runs["movie"][name]
        runs["movie"][name] = TimeSeries(s.values + 1000 * (i + 1), s.times, s.mask)
    after = evaluate_coupling(data, "A", "B")
    assert before.p == after.p and before.p is not None
    assert_allclose(before.line, after.line, atol=1e-12)
    assert_allclose(before.lag_profile, after.lag_profile, atol=1e-12)


def test_rotating_gaps_on_native_clocks_keep_the_split_and_delay():
    data = observations(unequal=True)
    baseline = evaluate_coupling(data, "A", "B")
    for _, j, start, length, _ in baseline.windows:
        for name, i in (("A", 2 * (j % 3)), ("B", 2 * (j % 3) + 1)):
            times = data[i]["movie"][name].times
            mask_gap(data, i, name, np.searchsorted(times, start + length / 2))
    result = evaluate_coupling(data, "A", "B")
    assert result.participants == baseline.participants
    assert result.windows == baseline.windows
    assert set(result.block_counts.values()) == {(5, 5)}
    assert result.patterns == baseline.patterns
    assert result.lag_ci[0] < 1.5 < result.lag_ci[1]
    assert result.support_blocks == {"A": 10, "B": 10}
    assert result.timing_eligible


def test_validation_needs_two_contributors_seen_in_training():
    data = observations()
    for i in range(3):
        mask_gap(data, i + 3, "A", slice(0, 210))
        mask_gap(data, i, "A", slice(240, 360))
    result = evaluate_coupling(data, "A", "B")
    assert result.blocks == 20 and result.nscore == 8
    assert result.support_blocks == {"A": 8, "B": 8}
    assert result.r is not None
    for i in range(3):
        mask_gap(data, i, "A", slice(240, 600))
    result = evaluate_coupling(data, "A", "B")
    assert result.p <= 0.05 and result.nscore == 0
    assert result.r is None and "trained participants" in result.effect_reason
    assert not result.timing_eligible


def test_subgroups_are_fixed_even_when_a_person_is_absent():
    data = observations()
    # In every usable three-person arm, 0 and 5 are in the same subgroup.
    for i in range(1, 5):
        mask_gap(data, i, "A", slice(240, 600))
    result = evaluate_coupling(data, "A", "B")
    assert result.lag is not None and result.r_ci[0] > 0
    assert result.support_blocks == {"A": 0, "B": 12}
    assert not result.timing_eligible and "both subgroups" in result.support_reason


def test_runs_do_not_cross_boundaries_and_preserve_order():
    first, second = observations(2, 195), observations(3, 195)
    data = {i: {"z": first[i]["movie"], "a": second[i]["movie"]} for i in first}
    result = evaluate_coupling(data, "A", "B")
    assert result.p is not None
    assert (result.blocks, result.units) == (12, 6)
    assert [(run, j) for run, j, *_ in result.windows] == [
        (run, j) for run in ("z", "a") for j in range(6)
    ]


def test_rotation_and_change_of_units():
    data = observations()
    before = evaluate_coupling(data, "A", "B", rank=2)
    assert before.p is not None and before.r is not None
    rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
    for runs in data.values():
        view = runs["movie"]
        for name, scale in (("A", 75), ("B", 0.02)):
            s = view[name]
            x = s.values @ rotation if name == "A" else s.values
            view[name] = TimeSeries(scale * x, s.times)
    after = evaluate_coupling(data, "A", "B", rank=2)
    assert before.p == after.p
    assert_allclose(before.lag_profile, after.lag_profile, atol=1e-12)
    assert_allclose(before.r_ci, after.r_ci)
    assert_allclose(before.r, after.r)
    assert before.lag_ci == after.lag_ci


def test_seeded_random_patterns_reproduce():
    data = observations(duration=900, envelope_null=True)
    result = evaluate_coupling(data, "A", "B", seed=901)
    assert result.units == 15 and result.patterns == 1000
    assert result.p * 1000 == pytest.approx(round(result.p * 1000))
    assert evaluate_coupling(data, "A", "B", seed=901) == result


def test_effect_uses_frozen_directions_and_sign():
    data = observations()
    before = evaluate_coupling(data, "A", "B")
    # Invert only the target validation blocks, after seven training blocks and one guard.
    for runs in data.values():
        s = runs["movie"]["B"]
        x = s.values.copy()
        x[240:] *= -1
        runs["movie"]["B"] = TimeSeries(x, s.times)
    after = evaluate_coupling(data, "A", "B")
    assert before.train_lag == after.train_lag
    assert after.r == pytest.approx(-before.r)
    assert_allclose(after.r_ci, -np.array(before.r_ci[::-1]))
    assert_allclose(after.r2_ci, before.r2_ci)


def test_one_pair_can_pass_detection_but_lacks_within_modality_support():
    data = observations()
    rng = np.random.default_rng(879)
    for i, runs in data.items():
        for name, s in runs["movie"].items():
            if (i, name) not in [(0, "A"), (1, "B")]:
                runs["movie"][name] = TimeSeries(
                    rng.normal(scale=0.1, size=s.values.shape), s.times
                )
    result = evaluate_coupling(data, "A", "B")
    assert result.p <= 0.05 and result.lag is not None and result.r_ci[0] > 0
    assert not result.timing_eligible
    assert all(lo < 0 for _, lo, _ in result.support.values())
    assert "exploratory" in result.summary()


def test_training_rank_loss_withholds_only_the_effect():
    data = observations()
    for runs in data.values():
        for name, s in runs["movie"].items():
            x = s.values.copy()
            x[:210] = data[0]["movie"][name].values[:210, :1]
            runs["movie"][name] = TimeSeries(x, s.times)
    result = evaluate_coupling(data, "A", "B", rank=2)
    assert result.p is not None and result.lag is not None
    assert result.r is None and "rank" in result.effect_reason
    assert not result.timing_eligible


def test_boundary_delay_withholds_timing_even_when_coupled():
    data = observations()
    for runs in data.values():
        s = runs["movie"]["B"]
        runs["movie"]["B"] = TimeSeries(s.values, s.times + 4.5)
    result = evaluate_coupling(data, "A", "B")
    assert result.p <= 0.05 and result.r is not None
    assert result.lag is result.lag_ci is None
    assert "boundary" in result.timing_reason
    assert not result.timing_eligible


def test_common_envelope_without_a_common_driver():
    # Regression examples only. Calibration comes from the simulation study in the API guide.
    for seed in range(4):
        result = evaluate_coupling(observations(seed, envelope_null=True), "A", "B")
        assert result.p > 0.05
        assert result.r is not None
        assert result.lag is None and "not detected" in result.timing_reason
        assert "delay" in result.summary().lower()


@pytest.mark.parametrize(
    "case,reason",
    [
        ("missing", "missing B"),
        ("roster", "roster"),
        ("clock", "clocks differ"),
        ("irregular", "irregular clock"),
        ("tone", "periodic"),
        ("constant", "in-band variation"),
        ("rank", "rank"),
        ("mask", "six complete blocks"),
    ],
)
def test_unavailable_data(case, reason):
    data = observations()
    if case == "missing":
        del data[0]["movie"]["B"]
    elif case == "roster":
        data[1]["other"] = data[1]["movie"]
    elif case == "clock":
        s = data[2]["movie"]["A"]
        data[2]["movie"]["A"] = TimeSeries(s.values, s.times + 0.2)
    else:
        for runs in data.values():
            s = runs["movie"]["A"]
            x, t, mask = s.values.copy(), s.times.copy(), s.mask.copy()
            if case == "irregular":
                t[12] += 0.1
            elif case == "tone":
                x[:] = np.sin(2 * np.pi * 0.1 * t[:, None])
            elif case == "constant":
                x[:] = 1
            elif case == "rank":
                x[:] = np.sin(t[:, None] ** 2)
            elif case == "mask":
                mask[::30] = False
            runs["movie"]["A"] = TimeSeries(x, t, mask)
    result = evaluate_coupling(data, "A", "B", rank=2 if case == "rank" else 1)
    assert result.status == "unavailable"
    assert result.p is result.r is result.lag is None
    assert reason in result.reason and reason in result.summary()
    assert not result.timing_eligible


def test_unavailable_inputs():
    data = observations()
    assert "rank" in evaluate_coupling(data, "A", "B", rank=4).reason
    assert "different" in evaluate_coupling(data, "A", "A").reason
    assert "four" in evaluate_coupling({i: data[i] for i in range(3)}, "A", "B").reason


def study_case(index):
    """Regenerate three 960 s designs from the synthetic confirmation study."""
    rng = np.random.default_rng([99217, index, 121000])
    w = 2 * np.pi * np.fft.rfftfreq(10400, 0.1)
    z = np.fft.rfft(rng.normal(size=(5, 10400)))
    rng.uniform(0, 2 * np.pi)  # Shared draw for the envelope designs in the study.
    data = {i: {} for i in range(8)}
    for m, width in enumerate((0.7, 1.65)):
        h = np.exp(-0.5 * (width * w) ** 2 - 2.3j * m * w) / (1 + (0.85 * w) ** 2)
        h /= np.sqrt((2 * np.vdot(h, h).real - 1 - abs(h[-1]) ** 2) / 10400)
        drives = np.stack([z[0 if index == 5 else 1 + m], z[3 + m]])
        signal = np.fft.irfft(h * drives)[:, 400:-400:10]
        signal[1] *= np.sqrt(3) if index else 0
        basis = np.linalg.qr(rng.normal(size=(2, 2)))[0] * rng.choice([-1, 1], 2)
        x = rng.uniform(0.7, 1.3, (8, 1, 1)) * (basis @ signal)
        x += 0.85 * rng.normal(size=x.shape)
        for i, values in enumerate(x):
            data[i]["AB"[m]] = TimeSeries(values.T, np.arange(960))
    return data


@pytest.mark.parametrize(
    "index,p,r,interval",
    [
        (0, 0.286, -0.1468783199, (-0.3181190353, 0.0243623954)),
        (5, 0.001, 0.8222439688, (0.7956372343, 0.8488507033)),
        (14, 0.244, 0.1248777044, (-0.1172142555, 0.3669696644)),
    ],
)
def test_joint_study_cases(index, p, r, interval):
    # Joint profiles and held-out scores for w_null, w_mixed and w_mixed_null at seed 121000.
    result = evaluate_coupling(study_case(index), "A", "B", rank=2 if index else 1, seed=121000)
    assert result.p == p
    assert len(result.splits) == 70
    assert result.ntrain == 11 and result.nscore == 20
    assert_allclose(result.r, r, atol=1e-9)
    assert_allclose(result.r_ci, interval, atol=1e-9)
    if index == 5:
        assert result.lag == pytest.approx(2.1568423256)
        assert result.lag_ci == (1.875, 2.375)
        assert result.timing_eligible
    else:
        assert result.lag is None
        assert result.r2_ci[0] == 0


def test_prespecified_geometry_shifts_clocks_before_blocking():
    data = observations(2, duration=300)
    base = evaluate_coupling(data, "A", "B")
    assert base == evaluate_coupling(data, "A", "B", lag_center=0, lag_half_width=6)
    custom = evaluate_coupling(data, "A", "B", lag_half_width=4, block_seconds=36)
    for runs in data.values():
        y = runs["movie"]["B"]
        runs["movie"]["B"] = TimeSeries(y.values, y.times + 5)
    shifted = evaluate_coupling(data, "A", "B", lag_center=5, lag_half_width=4, block_seconds=36)
    assert shifted.windows == custom.windows
    assert shifted.blocks == 8 and shifted.patterns == 128
    assert shifted.lag_grid == tuple(np.arange(1, 9.01, 0.25))
    assert shifted.lag_profile == custom.lag_profile
    assert shifted.p == custom.p
    assert shifted.train_lag == custom.train_lag + 5
    assert_allclose(shifted.lag_ci, np.array(custom.lag_ci) + 5)
    assert "1 to 9 s" in shifted.summary()
    edge = evaluate_coupling(data, "A", "B", lag_center=5, lag_half_width=1)
    assert edge.p <= 0.05 and edge.lag_ci is None
    assert "boundary" in edge.timing_reason
    for bad in [
        dict(lag_center=np.nan),
        dict(lag_half_width=0.6),
        dict(block_seconds=0),
        dict(line_screen="bad"),
    ]:
        assert next(iter(bad)) in evaluate_coupling(data, "A", "B", **bad).reason


def test_spectral_asymmetric_alignment_and_reversed_reference():
    d = hrf_recording()
    responses = dict(A=Response(Identity(), estimate=False), B=Response.hrf())
    model = MultimodalSRM(
        n_factors=1,
        latent_dt=1.0,
        responses=responses,
        random_state=0,
        max_iter=30,
        init="hybrid",
        latent_timescale=1.5,
        latent_ridge=0.1,
    )
    fit = estimate_responses(model, d, coupling="blocks", lag_starts=1, rounds=1)
    check = fit.coupling_results["B"]
    assert check.lag_center == 5 and check.blocks == 8
    assert check.line_screen == "local"
    assert check.lag_ci[0] <= check.predicted_lag <= check.lag_ci[1]
    assert max(check.predicted_profile) == 1
    assert not check.lag_ci[0] <= fit.peak_delay["B"].value <= check.lag_ci[1]
    assert fit.peak_delay["B"].status == "timing compatible"
    assert not fit.peak_delay["B"].established
    assert fit.relative_width["B"].status == "conditional on coupling"
    assert "does not establish the kernel peak" in fit.summary()
    reverse = _block_results(d, "B", ["A"], 1, fit.kernels)["A"]
    assert reverse.lag_center == -5
    assert_allclose(reverse.predicted_profile, check.predicted_profile[::-1], atol=1e-11)
    assert_allclose(reverse.predicted_lag, -check.predicted_lag)


def test_local_line_screen_separates_broadband_alignment_from_tones():
    data = hrf_recording()
    for runs in data.values():
        y = runs["run"]["B"]
        runs["run"]["A"] = y
    legacy = evaluate_coupling(data, "A", "B", block_seconds=30)
    assert legacy.coincident and legacy.p is None
    result = evaluate_coupling(data, "A", "B", block_seconds=30, line_screen="local")
    assert result.p <= 0.05
    for runs in data.values():
        for m in "AB":
            s = runs["run"][m]
            v = s.values + 1.0 * np.cos(2 * np.pi * 0.094 * s.times[:, None])
            runs["run"][m] = TimeSeries(v, s.times)
    result = evaluate_coupling(data, "A", "B", block_seconds=30, line_screen="local")
    assert result.coincident and result.p is None


def test_local_screen_with_a_short_second_run():
    data = observations(2, duration=300)
    for runs in data.values():
        runs["short"] = {
            name: TimeSeries(s.values[:32], s.times[:32]) for name, s in runs["movie"].items()
        }
    result = evaluate_coupling(data, "A", "B", line_screen="local")
    assert result.blocks == 11 and result.p is not None
