"""Tests of the figure functions and the make_figures pipeline."""

import dataclasses
import pathlib

import numpy as np
import pandas as pd
import pytest

from h2_visualizations import (
    cache_source,
    config,
    h2_data,
    h2_figures,
    make_figures,
)

PNG_SIGNATURE = b"\x89PNG"
ROCKS = ("Calcite", "Halite")
TIME_DAYS = np.array([0.0, 0.6, 1.2, 1.8])


def _bands(rock):
    values = np.array([[0.0, -1.0, -2.0], [0.0, -2.0, -3.0]])
    return h2_data.trajectory_bands(
        values, TIME_DAYS[1:], rock, [(10, 90), (25, 75)]
    )


def _synthetic_runs():
    # Run 4 has almost no H2, so the pipeline must drop it.
    h2 = np.array(
        [
            [0.0, 2.0, 1.9, 1.8],
            [0.0, 4.0, 3.9, 3.9],
            [0.0, 8.0, 7.99, 7.98],
            [0.0, 6.0, 5.9, 5.95],
            [0.0, 1e-9, 1e-9, 1e-9],
        ]
    )
    rocks = np.array(["Calcite", "Calcite", "Halite", "Halite", "Halite"])
    return cache_source.FeatureRuns(ROCKS, rocks, TIME_DAYS, h2)


def _settings(output_dir):
    return config.VisualizationConfig(
        cache_dir=pathlib.Path("unused"),
        rock_config=pathlib.Path("unused"),
        output_dir=output_dir,
        feature="H2_g_mol",
        start_days=0.6,
        end_days=1.8,
        min_start_mol=1e-6,
        band_percentiles=((10.0, 90.0), (25.0, 75.0)),
        whisker_percentiles=(5.0, 95.0),
    )


def _is_png(path):
    return path.read_bytes()[:4] == PNG_SIGNATURE


def test_plot_trajectory_grid_writes_a_png(tmp_path):
    path = h2_figures.plot_trajectory_grid(
        [_bands(rock) for rock in ROCKS], "y", "title", tmp_path / "a.png"
    )
    assert _is_png(path)


def test_plot_trajectory_grid_rejects_too_many_rocks(tmp_path):
    with pytest.raises(ValueError, match="1 to 8 rocks"):
        h2_figures.plot_trajectory_grid(
            [_bands("X")] * 9, "y", "title", tmp_path / "a.png"
        )


def test_plot_loss_boxes_writes_a_png(tmp_path):
    values = np.array([0.1, 0.2, 0.3, 0.4])
    boxes = [h2_data.box_stats(values, (5, 95), rock) for rock in ROCKS]
    path = h2_figures.plot_loss_boxes(boxes, boxes, "t", tmp_path / "b.png")
    assert _is_png(path)


def test_plot_loss_boxes_rejects_a_length_mismatch(tmp_path):
    box = h2_data.box_stats(np.array([1.0]), (5, 95), "A")
    with pytest.raises(ValueError, match="same, non-zero number"):
        h2_figures.plot_loss_boxes([box], [], "t", tmp_path / "b.png")


def test_make_all_writes_three_figures_and_the_summary(tmp_path):
    paths = make_figures.make_all(_settings(tmp_path), _synthetic_runs())
    assert [path.name for path in paths] == [
        "1_h2_relative_change_by_rock.png",
        "2_h2_amount_by_rock.png",
        "3_h2_loss_by_rock.png",
        "h2_loss_summary.csv",
    ]
    assert all(_is_png(path) for path in paths[:3])
    summary = pd.read_csv(paths[3]).set_index("rock")
    assert summary.index.tolist() == list(ROCKS)
    assert summary.loc["Halite", "n_runs"] == 3
    assert summary.loc["Halite", "n_valid"] == 2
    # Calcite losses: 0.2 / 2 = 10 % and 0.1 / 4 = 2.5 %.
    assert summary.loc["Calcite", "median_relative_loss_percent"] == (
        pytest.approx(6.25)
    )


def test_make_all_rejects_an_end_day_off_the_time_axis(tmp_path):
    settings = dataclasses.replace(_settings(tmp_path), end_days=1.7)
    with pytest.raises(ValueError, match="No time step at 1.7"):
        make_figures.make_all(settings, _synthetic_runs())


def test_plot_trajectory_grid_rejects_more_bands_than_colors(tmp_path):
    values = np.zeros((2, 3))
    three_bands = h2_data.trajectory_bands(
        values, TIME_DAYS[1:], "X", [(5, 95), (10, 90), (25, 75)]
    )
    with pytest.raises(ValueError, match="at most 2 bands"):
        h2_figures.plot_trajectory_grid(
            [three_bands], "y", "t", tmp_path / "a.png"
        )


def test_plot_trajectory_grid_rejects_different_band_percentiles(tmp_path):
    other = h2_data.trajectory_bands(
        np.zeros((2, 3)), TIME_DAYS[1:], "X", [(5, 95), (25, 75)]
    )
    with pytest.raises(ValueError, match="same band percentiles"):
        h2_figures.plot_trajectory_grid(
            [_bands("A"), other], "y", "t", tmp_path / "a.png"
        )


def test_plot_loss_boxes_rejects_a_non_positive_value(tmp_path):
    box = h2_data.box_stats(np.array([-1.0, 1.0]), (5, 95), "A")
    with pytest.raises(ValueError, match="log axis"):
        h2_figures.plot_loss_boxes([box], [box], "t", tmp_path / "b.png")


def test_trajectory_bands_rejects_a_curve_of_the_wrong_shape():
    with pytest.raises(ValueError, match="Every curve"):
        h2_data.TrajectoryBands(
            "X", 1, np.zeros(3), np.zeros(2), (), band_percentiles=()
        )


def test_trajectory_bands_rejects_a_band_count_mismatch():
    with pytest.raises(ValueError, match="percentile pairs"):
        h2_data.TrajectoryBands(
            "X", 1, np.zeros(2), np.zeros(2), (), band_percentiles=((5, 95),)
        )
