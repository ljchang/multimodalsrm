"""Standalone, synthetic checks of the cross-participant coupling diagnostic."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.ndimage import gaussian_filter1d

from multimodalsrm import CouplingResult, TimeSeries, evaluate_coupling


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


def test_complete_data_matches_original_diagnostic():
    # Complete-data reference from 1e4b3cd. Allow for floating-point differences across BLASes.
    result = evaluate_coupling(observations(), "A", "B")
    assert result.block_counts == {("movie", j): (3, 3) for j in range(20)}
    assert result.support_blocks == {"A": 12, "B": 12}
    assert (result.ntrain, result.nscore, result.train_lag) == (7, 12, 1.5)
    assert result.p == 1 / 512
    assert result.lag_ci == (1.375, 1.625)
    assert result.timing_eligible
    assert_allclose(
        [result.line, result.test_stat, result.r, *result.r_ci, result.lag],
        [
            0.097393496821,
            0.934740098850,
            0.967036205441,
            0.951070523797,
            0.983001887085,
            1.450443847671,
        ],
        rtol=1e-11,
    )


def test_native_clocks_delay_and_support():
    result = evaluate_coupling(observations(unequal=True), "A", "B")
    assert isinstance(result, CouplingResult)
    assert result.status == "tested"
    assert result.p <= 0.05
    assert result.participants == {"A": (0, 2, 4), "B": (1, 3, 5)}
    assert result.subjects == (3, 3)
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


def test_masks_exclude_only_incomplete_people_in_the_assigned_arm():
    data = observations()
    mask_gap(data, 0, "A", 34)
    mask_gap(data, 1, "A", 110)
    result = evaluate_coupling(data, "A", "B")
    assert result.p is not None
    assert result.clocks["movie"]["A"]["masked"] == 1
    assert result.blocks == result.proposed == 20
    assert result.dropped["mask"] == 0
    assert result.block_counts["movie", 1] == (2, 3)
    assert result.block_counts["movie", 3] == (3, 3)
    assert "2–3 of 3 and 3 participants" in result.summary()
    # Even observed features of the incomplete person are excluded for the entire block.
    s = data[0]["movie"]["A"]
    x = s.values.copy()
    x[30:60] = 1e8
    data[0]["movie"]["A"] = TimeSeries(x, s.times, s.mask)
    assert evaluate_coupling(data, "A", "B") == result
    # Changing all unused participants' measurements cannot change either PCA or the screen.
    for i, runs in data.items():
        name = "B" if i % 2 == 0 else "A"
        t = runs["movie"][name].times
        runs["movie"][name] = TimeSeries(1e4 * np.cos(t[:, None]), t)
    assert evaluate_coupling(data, "A", "B") == result


def test_blocks_need_two_people_on_each_side_and_keep_original_indices():
    data = observations()
    for i in (1, 5):
        mask_gap(data, i, "B", 30)
    result = evaluate_coupling(data, "A", "B")
    assert result.blocks == 19 and result.proposed == 20
    assert result.dropped["mask"] == 1
    assert result.block_counts["movie", 1] == (3, 1)
    assert [w[1] for w in result.windows[:3]] == [0, 2, 3]
    assert result.units == 10
    for i in (1, 5):
        mask_gap(data, i, "B", slice(30, 480))
    result = evaluate_coupling(data, "A", "B")
    assert result.blocks == 5 and len(result.block_counts) == 20
    assert result.p is None and "two complete participants" in result.reason


def test_changing_contributors_preserve_the_exact_sign_distribution():
    # This six-block example has no ties and passes the line screen for every sign pattern.
    data = observations(3, duration=180)
    for j in range(6):
        mask_gap(data, 2 * (j % 3) + 1, "B", 30 * j + 1)
        mask_gap(data, 2 * ((j + 1) % 3), "A", 30 * j + 20)
    target = {i: data[i]["movie"]["B"] for i in (1, 3, 5)}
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
    assert set(result.block_counts.values()) == {(2, 2)}
    assert result.patterns == baseline.patterns
    assert result.lag_ci[0] < 1.5 < result.lag_ci[1]
    assert result.support_blocks == {"A": 6, "B": 6}
    assert result.timing_eligible


def test_validation_needs_two_contributors_seen_in_training():
    data = observations()
    mask_gap(data, 0, "A", slice(0, 210))
    mask_gap(data, 4, "A", slice(240, 360))
    result = evaluate_coupling(data, "A", "B")
    assert result.blocks == 20 and result.nscore == 8
    assert result.support_blocks == {"A": 8, "B": 8}
    assert result.r is not None
    mask_gap(data, 4, "A", slice(240, 600))
    result = evaluate_coupling(data, "A", "B")
    assert result.p <= 0.05 and result.nscore == 0
    assert result.r is None and "trained participants" in result.effect_reason
    assert not result.timing_eligible


def test_subgroups_are_fixed_even_when_a_person_is_absent():
    data = observations()
    # Person 2 alone forms the second subgroup of (0, 2, 4).
    mask_gap(data, 2, "A", slice(240, 600))
    result = evaluate_coupling(data, "A", "B")
    assert result.lag is not None and result.r_ci[0] > 0
    assert result.support_blocks == {"A": 0, "B": 12}
    assert not result.timing_eligible and "both subgroups in A" in result.support_reason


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
    for participant in range(2, len(data)):
        view = data[participant]["movie"]
        for name, s in view.items():
            view[name] = TimeSeries(np.zeros_like(s.values), s.times)
    result = evaluate_coupling(data, "A", "B")
    assert result.p <= 0.05 and result.lag is not None and result.r_ci[0] > 0
    assert not result.timing_eligible
    assert "zero projected power" in result.support_reason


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
        (0, 0.218, -0.1238584790, (-0.2980975681, 0.0503806100)),
        (5, 0.001, 0.8458061312, (0.8162544272, 0.8753578351)),
        (14, 0.180, 0.1368333941, (-0.1178038318, 0.3914706200)),
    ],
)
def test_prototype_parity(index, p, r, interval):
    # Frozen decision.py results for w_null, w_mixed and w_mixed_null at seed 121000.
    result = evaluate_coupling(study_case(index), "A", "B", rank=2 if index else 1, seed=121000)
    assert result.p == p
    assert result.ntrain == 11 and result.nscore == 20
    assert_allclose(result.r, r, atol=1e-9)
    assert_allclose(result.r_ci, interval, atol=1e-9)
    if index == 5:
        assert result.lag == pytest.approx(2.1631131942)
        assert result.lag_ci == (1.875, 2.375)
        assert result.timing_eligible
    else:
        assert result.lag is None
        assert result.r2_ci[0] == 0
