"""Tests of the pure H2 loss and band functions."""

import numpy as np
import pytest

from h2_visualizations import h2_data

TIME_DAYS = np.array([0.0, 0.6, 1.2, 1.8])
# Three runs. H2 is 0 at t=0, as in the real data. The last run has almost
# no H2, so it has no relative loss.
H2 = np.array(
    [
        [0.0, 2.0, 1.5, 1.0],
        [0.0, 4.0, 3.0, 3.0],
        [0.0, 1e-9, 1e-9, 5e-10],
    ]
)


def test_time_index_finds_a_float_day():
    assert h2_data.time_index(TIME_DAYS, 0.6) == 1
    assert h2_data.time_index(np.linspace(0, 180, 301), 180.0) == 300


def test_time_index_rejects_a_missing_day():
    with pytest.raises(ValueError, match="No time step"):
        h2_data.time_index(TIME_DAYS, 0.7)


def test_compute_run_losses_gives_absolute_and_relative_loss():
    losses = h2_data.compute_run_losses(H2, 1, 3, min_start_mol=1e-6)
    np.testing.assert_allclose(losses.start_mol, [2.0, 4.0, 1e-9])
    np.testing.assert_allclose(losses.absolute_mol, [1.0, 1.0, 5e-10])
    np.testing.assert_allclose(losses.relative_percent[:2], [50.0, 25.0])
    assert np.isnan(losses.relative_percent[2])
    np.testing.assert_array_equal(losses.valid, [True, True, False])


def test_compute_run_losses_marks_a_zero_start_invalid():
    h2 = np.array([[0.0, 0.0, 0.0]])
    losses = h2_data.compute_run_losses(h2, 1, 2, min_start_mol=1e-6)
    assert not losses.valid[0]
    assert np.isnan(losses.relative_percent[0])


def test_compute_run_losses_does_not_change_the_input():
    h2 = H2.copy()
    h2.setflags(write=False)
    h2_data.compute_run_losses(h2, 1, 3, min_start_mol=1e-6)
    np.testing.assert_array_equal(h2, H2)


@pytest.mark.parametrize(("start", "end"), [(3, 1), (1, 1), (1, 4), (-1, 2)])
def test_compute_run_losses_rejects_bad_indices(start, end):
    with pytest.raises(ValueError, match="start_index < end_index"):
        h2_data.compute_run_losses(H2, start, end, min_start_mol=1e-6)


def test_compute_run_losses_rejects_a_1d_array():
    with pytest.raises(ValueError, match=r"shape \(N, T\)"):
        h2_data.compute_run_losses(H2[0], 1, 3, min_start_mol=1e-6)


def test_run_losses_rejects_shapes_that_differ():
    one, two = np.zeros(1), np.zeros(2)
    with pytest.raises(ValueError, match="RunLosses.end_mol"):
        h2_data.RunLosses(one, two, one, one, one.astype(bool))


def test_relative_change_starts_at_zero_and_drops_with_the_loss():
    change = h2_data.relative_change_percent(H2[:2], 1)
    assert change.shape == (2, 3)
    np.testing.assert_allclose(change, [[0.0, -25.0, -50.0], [0, -25, -25]])


def test_relative_change_rejects_a_zero_start():
    with pytest.raises(ValueError, match="positive"):
        h2_data.relative_change_percent(np.array([[0.0, 0.0]]), 0)


def test_trajectory_bands_gives_the_median_and_ordered_bands():
    values = np.arange(1.0, 6.0)[:, None] * np.ones((5, 2))
    bands = h2_data.trajectory_bands(
        values, np.array([0.0, 1.0]), "Calcite", [(10, 90), (25, 75)]
    )
    assert bands.n_runs == 5
    np.testing.assert_allclose(bands.median, [3.0, 3.0])
    (outer_low, outer_high), (inner_low, inner_high) = bands.bands
    np.testing.assert_allclose(inner_low, [2.0, 2.0])
    np.testing.assert_allclose(inner_high, [4.0, 4.0])
    assert np.all(outer_low <= inner_low)
    assert np.all(outer_high >= inner_high)
    assert bands.band_percentiles == ((10, 90), (25, 75))


def test_trajectory_bands_of_one_run_is_that_run():
    run = np.array([[1.0, 2.0, 3.0]])
    bands = h2_data.trajectory_bands(run, np.arange(3.0), "Halite", [(5, 95)])
    np.testing.assert_allclose(bands.median, run[0])
    np.testing.assert_allclose(bands.bands[0][0], run[0])


def test_trajectory_bands_rejects_no_run():
    with pytest.raises(ValueError, match="no run"):
        h2_data.trajectory_bands(np.zeros((0, 2)), np.zeros(2), "X", [(5, 95)])


def test_trajectory_bands_rejects_a_wrong_time_axis():
    with pytest.raises(ValueError, match="time steps"):
        h2_data.trajectory_bands(np.zeros((2, 3)), np.zeros(2), "X", [(5, 95)])


def test_box_stats_uses_percentile_whiskers_and_ignores_nan():
    values = np.append(np.arange(101.0), np.nan)
    box = h2_data.box_stats(values, (5, 95), "Trona")
    assert box["med"] == 50.0
    assert (box["q1"], box["q3"]) == (25.0, 75.0)
    assert (box["whislo"], box["whishi"]) == (5.0, 95.0)
    assert box["fliers"].size == 0
    assert box["label"] == "Trona"


def test_box_stats_rejects_only_nan():
    with pytest.raises(ValueError, match="no finite value"):
        h2_data.box_stats(np.array([np.nan]), (5, 95), "Trona")


def test_summarize_losses_uses_only_valid_runs_in_rock_order():
    rocks = np.array(["B", "A", "B"])
    losses = h2_data.compute_run_losses(H2, 1, 3, min_start_mol=1e-6)
    summary = h2_data.summarize_losses(rocks, ["A", "B"], losses)
    assert summary["rock"].tolist() == ["A", "B"]
    assert summary["n_runs"].tolist() == [1, 2]
    assert summary["n_valid"].tolist() == [1, 1]
    # Rock B has one valid run (run 0) and one invalid run (run 2).
    row_b = summary.set_index("rock").loc["B"]
    assert row_b["median_relative_loss_percent"] == 50.0
    assert row_b["median_absolute_loss_mol"] == 1.0


def test_summarize_losses_rejects_a_rock_without_a_valid_run():
    rocks = np.array(["A", "A", "C"])
    losses = h2_data.compute_run_losses(H2, 1, 3, min_start_mol=1e-6)
    with pytest.raises(ValueError, match=r"\['C'\]"):
        h2_data.summarize_losses(rocks, ["A", "C"], losses)


def test_summarize_losses_rejects_a_length_mismatch():
    losses = h2_data.compute_run_losses(H2, 1, 3, min_start_mol=1e-6)
    with pytest.raises(ValueError, match="same length"):
        h2_data.summarize_losses(np.array(["A"]), ["A"], losses)
