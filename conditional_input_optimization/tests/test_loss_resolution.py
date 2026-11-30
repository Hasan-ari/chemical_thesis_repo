"""Tests of conditional_input_optimization.optimization.loss_resolution."""

from __future__ import annotations

import dataclasses
import math
import pathlib

import numpy as np
import pandas as pd
import pytest
import yaml

from conditional_input_optimization.optimization import (
    loss_resolution,
    objectives,
    predict,
    result_figures,
)
from conditional_input_optimization.run_data import run_table
from conditional_input_optimization.tests import optimization_fakes

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_ROCKS = ("RockA", "RockB")
_TEST = "test"
_TRAIN = "train"
# 6 runs of each rock. Run 0 of each rock is a train run. Run 1 has a start
# H2 below min_start_mol (0.1). Runs 2 to 5 are eligible test runs.
_RUNS_PER_ROCK = 6
_LOW_START_RUN = 1
_N_ELIGIBLE_PER_ROCK = 4


def _read_only(values: np.ndarray) -> np.ndarray:
    values = np.ascontiguousarray(values)
    values.setflags(write=False)
    return values


def _fake_table() -> tuple[run_table.RunTable, np.ndarray]:
    """Return a tiny run table of 2 rocks and the split label of each run."""
    time_days = optimization_fakes.TIME_DAYS
    n_runs = _RUNS_PER_ROCK * len(_ROCKS)
    h2 = optimization_fakes.fake_h2(n_runs, time_days, seed=3)
    h2[_LOW_START_RUN::_RUNS_PER_ROCK, 1] = 0.05
    outputs = np.zeros((len(run_table.OUTPUT_FEATURES), n_runs, len(time_days)))
    outputs[optimization_fakes.H2_INDEX] = h2
    table = run_table.RunTable(
        rocks=_read_only(np.repeat(np.array(_ROCKS), _RUNS_PER_ROCK)),
        run_ids=_read_only(np.array([str(100 + i) for i in range(n_runs)])),
        conditions=_read_only(optimization_fakes.fake_conditions(n_runs, 0)),
        time_days=_read_only(time_days),
        outputs=_read_only(outputs),
    )
    labels = np.full(n_runs, _TEST, dtype=object)
    labels[::_RUNS_PER_ROCK] = _TRAIN
    return table, labels


@pytest.fixture
def fake_result() -> loss_resolution.LossResolution:
    table, labels = _fake_table()
    surrogate = optimization_fakes.tiny_surrogate(table.conditions).surrogate
    config = dataclasses.replace(optimization_fakes.tiny_config(), rocks=_ROCKS)
    return loss_resolution.compute_loss_resolution(
        table, labels, surrogate, config
    )


def _assert_png(path: pathlib.Path) -> None:
    assert path.is_file()
    assert path.stat().st_size > 0
    assert path.read_bytes()[: len(_PNG_SIGNATURE)] == _PNG_SIGNATURE


def test_run_loss_table_gives_known_rmse_and_losses():
    real = np.array([[0.0, 2.0, 1.5, 1.0]])
    predicted = np.array([[0.0, 2.1, 1.7, 1.2]])
    window = objectives.TimeWindow(start_index=1, end_index=3)

    table = loss_resolution.run_loss_table(
        np.array(["RockA"]), np.array(["7"]), real, predicted, window
    )

    row = table.iloc[0]
    assert list(table.columns) == list(loss_resolution.TABLE_COLUMNS)
    assert row["real_loss_mol"] == pytest.approx(1.0)
    assert row["predicted_loss_mol"] == pytest.approx(0.9)
    assert row["loss_abs_error_mol"] == pytest.approx(0.1)
    # RMSE over all 4 points: sqrt((0 + 0.01 + 0.04 + 0.04) / 4) = 0.15.
    assert row["trajectory_rmse_mol"] == pytest.approx(0.15)
    assert row["start_abs_error_mol"] == pytest.approx(0.1)
    assert row["end_abs_error_mol"] == pytest.approx(0.2)


def test_run_loss_table_with_equal_curves_gives_zero_errors():
    curve = np.array([[0.0, 3.0, 2.0], [0.0, 1.0, 1.0]])
    window = objectives.TimeWindow(start_index=1, end_index=2)

    table = loss_resolution.run_loss_table(
        np.array(["A", "A"]), np.array(["1", "2"]), curve, curve, window
    )

    assert table["trajectory_rmse_mol"].tolist() == [0.0, 0.0]
    assert table["loss_abs_error_mol"].tolist() == [0.0, 0.0]
    assert table["real_loss_mol"].tolist() == [1.0, 0.0]


def test_run_loss_table_rejects_different_shapes():
    window = objectives.TimeWindow(start_index=0, end_index=1)

    with pytest.raises(ValueError, match="shape"):
        loss_resolution.run_loss_table(
            np.array(["A"]),
            np.array(["1"]),
            np.ones((1, 3)),
            np.ones((1, 4)),
            window,
        )


def test_eligible_test_rows_keeps_test_runs_above_min_start():
    rocks = np.array(["A", "A", "A", "B", "C"])
    labels = np.array([_TEST, _TRAIN, _TEST, _TEST, _TEST])
    starts = np.array([0.5, 0.5, 0.05, 0.1, 0.9])

    rows = loss_resolution.eligible_test_rows(
        rocks, labels, starts, ("A", "B"), 0.1
    )

    # Row 1 is a train run, row 2 is below 0.1, row 4 is not selected.
    np.testing.assert_array_equal(rows, [0, 3])


def test_summarize_gives_medians_and_ratio_in_rock_order():
    table = pd.DataFrame(
        {
            "rock": ["B", "A", "A", "A"],
            "real_loss_mol": [0.5, 0.1, 0.2, 0.3],
            "loss_abs_error_mol": [0.5, 0.4, 0.6, 0.8],
        }
    )
    for column in loss_resolution._MEDIAN_COLUMNS:
        if column not in table:
            table[column] = 1.0

    summary = loss_resolution.summarize(table, ("A", "B"))

    assert summary["rock"].tolist() == ["A", "B"]
    assert summary["n_runs"].tolist() == [3, 1]
    assert summary["real_loss_mol"].tolist() == pytest.approx([0.2, 0.5])
    assert summary["error_over_loss"].tolist() == pytest.approx([3.0, 1.0])


def test_summarize_rejects_rock_without_runs():
    table = pd.DataFrame(
        {"rock": ["A"]} | dict.fromkeys(loss_resolution._MEDIAN_COLUMNS, 1.0)
    )

    with pytest.raises(ValueError, match="'B'"):
        loss_resolution.summarize(table, ("A", "B"))


def test_median_error_run_picks_closest_to_median():
    table = pd.DataFrame(
        {
            "rock": ["A", "A", "B", "A", "A", "A"],
            "loss_abs_error_mol": [0.1, 0.5, 0.31, 0.2, 0.9, 0.3],
        }
    )

    # Rock A errors: 0.1, 0.5, 0.2, 0.9, 0.3. The median is 0.3 (row 5).
    assert loss_resolution.median_error_run(table, "A") == 5
    assert loss_resolution.median_error_run(table, "B") == 2


def test_median_error_run_tie_goes_to_first_row():
    table = pd.DataFrame(
        {"rock": ["A", "A"], "loss_abs_error_mol": [0.25, 0.75]}
    )

    assert loss_resolution.median_error_run(table, "A") == 0


def test_median_error_run_rejects_unknown_rock():
    table = pd.DataFrame({"rock": ["A"], "loss_abs_error_mol": [0.1]})

    with pytest.raises(ValueError, match="'B'"):
        loss_resolution.median_error_run(table, "B")


def test_compute_uses_eligible_test_runs_and_the_surrogate(
    fake_result: loss_resolution.LossResolution,
):
    table, labels = _fake_table()
    surrogate = optimization_fakes.tiny_surrogate(table.conditions).surrogate
    rows = [
        rock * _RUNS_PER_ROCK + run
        for rock in range(len(_ROCKS))
        for run in range(_LOW_START_RUN + 1, _RUNS_PER_ROCK)
    ]
    expected = predict.predict_output(
        surrogate,
        np.asarray(table.conditions[rows]),
        output_index=optimization_fakes.H2_INDEX,
        batch_size=100,
    )

    result = fake_result

    assert result.table["run_id"].tolist() == [str(100 + r) for r in rows]
    np.testing.assert_allclose(result.predicted_h2, expected, rtol=1e-6)
    np.testing.assert_array_equal(
        result.real_h2, table.output("H2_g_mol")[rows]
    )
    assert result.summary["rock"].tolist() == list(_ROCKS)
    assert result.summary["n_runs"].tolist() == [_N_ELIGIBLE_PER_ROCK] * 2
    assert (result.window.start_index, result.window.end_index) == (1, 4)


def test_loss_resolution_rejects_curves_of_other_shape(
    fake_result: loss_resolution.LossResolution,
):
    with pytest.raises(ValueError, match="real_h2"):
        dataclasses.replace(fake_result, real_h2=fake_result.real_h2[:1])


def test_plot_writes_non_empty_png(
    fake_result: loss_resolution.LossResolution, tmp_path: pathlib.Path
):
    path = tmp_path / "nested" / loss_resolution.FIGURE_FILE_NAME

    written = loss_resolution.plot_loss_resolution(fake_result, "RockB", path)

    assert written == path
    _assert_png(path)


def test_write_outputs_writes_csv_png_and_readme_entry(
    fake_result: loss_resolution.LossResolution, tmp_path: pathlib.Path
):
    figures = tmp_path / result_figures.FIGURES_DIR_NAME
    figures.mkdir()
    (figures / "README.md").write_text("# Figures\n\n- `01_a.png`: text.\n")

    for _ in range(2):
        paths = loss_resolution.write_outputs(fake_result, tmp_path, "RockA")

    table = pd.read_csv(paths[0], dtype={"run_id": str})
    summary = pd.read_csv(paths[1])
    readme = (figures / "README.md").read_text()
    assert paths[0].name == loss_resolution.TABLE_FILE_NAME
    assert len(table) == len(fake_result.table)
    assert summary["rock"].tolist() == list(_ROCKS)
    assert not math.isnan(summary["error_over_loss"].iloc[0])
    _assert_png(figures / loss_resolution.FIGURE_FILE_NAME)
    assert readme.startswith("# Figures\n\n- `01_a.png`: text.\n")
    assert readme.count(loss_resolution.FIGURE_FILE_NAME) == 1


def test_missing_results_folder_raises_clear_error(tmp_path: pathlib.Path):
    missing = tmp_path / "no_such_run"

    with pytest.raises(FileNotFoundError, match="no_such_run"):
        loss_resolution.write_loss_resolution(missing, tmp_path)


def test_missing_config_raises_clear_error(tmp_path: pathlib.Path):
    with pytest.raises(FileNotFoundError, match="config.yaml"):
        loss_resolution.main(["--results", str(tmp_path)])


def test_unknown_example_rock_raises_before_loading_data(
    tmp_path: pathlib.Path,
):
    config_path = tmp_path / result_figures.CONFIG_FILE_NAME
    config_path.write_text(yaml.safe_dump(optimization_fakes.raw_config()))

    with pytest.raises(ValueError, match="Calcite"):
        loss_resolution.write_loss_resolution(tmp_path, tmp_path, "Calcite")


def test_add_readme_entry_replaces_old_entry_in_place(tmp_path: pathlib.Path):
    later = "- `08_b.png`: later text.\n"
    old = "- `07_rmse_vs_loss.png`: old text\n  old line.\n"
    (tmp_path / "README.md").write_text("# Figures\n\n" + old + later)

    path = loss_resolution.add_readme_entry(tmp_path)

    expected = "# Figures\n\n" + loss_resolution.README_ENTRY + later
    assert path.read_text() == expected


def test_add_readme_entry_rejects_entry_of_other_file(tmp_path: pathlib.Path):
    with pytest.raises(ValueError, match="08_b.png"):
        loss_resolution.add_readme_entry(
            tmp_path, "08_b.png", loss_resolution.README_ENTRY
        )
