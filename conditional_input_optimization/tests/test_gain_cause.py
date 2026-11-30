"""Tests of conditional_input_optimization.optimization.gain_cause."""

from __future__ import annotations

import math
import pathlib

import pandas as pd
import pytest
import yaml

from conditional_input_optimization.optimization import (
    gain_cause,
    loss_resolution,
    result_figures,
)
from conditional_input_optimization.tests import optimization_fakes

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# The display order differs from the order in the table on purpose.
_ROCKS = ("RockC", "RockA", "RockB")
_WINDOW_DAYS = (0.6, 180.0)
_OLD_README = (
    "# Figures\n\n- `01_a.png`: text.\n" + loss_resolution.README_ENTRY
)
# (rock, real start, real end, predicted start, predicted end), in mol.
# The real loss is 0.1 mol in each run.
_RUNS = (
    # RockA: 3 gain runs and 1 run without a gain.
    ("RockA", 1.0, 0.9, 0.8, 0.85),  # start -0.2, end -0.05
    ("RockA", 1.0, 0.9, 1.0, 1.1),  # start 0, end +0.2
    ("RockA", 1.0, 0.9, 0.9, 1.0),  # start -0.1, end +0.1
    ("RockA", 1.0, 0.9, 1.0, 0.9),  # no gain
    # RockB: 1 gain run with a too-low start and a too-low end.
    ("RockB", 1.0, 0.9, 0.5, 0.6),  # start -0.5, end -0.3
    # RockC: no gain run.
    ("RockC", 1.0, 0.9, 1.0, 0.95),
    ("RockC", 1.0, 0.9, 1.1, 1.0),
)


def _loss_table() -> pd.DataFrame:
    """Return a tiny loss_resolution table with the runs of _RUNS."""
    table = pd.DataFrame(
        _RUNS,
        columns=[
            "rock",
            "real_start_mol",
            "real_end_mol",
            "predicted_start_mol",
            "predicted_end_mol",
        ],
    )
    table.insert(1, "run_id", [str(100 + i) for i in range(len(table))])
    table["real_loss_mol"] = table["real_start_mol"] - table["real_end_mol"]
    table["predicted_loss_mol"] = (
        table["predicted_start_mol"] - table["predicted_end_mol"]
    )
    return table


def _results_folder(tmp_path: pathlib.Path) -> pathlib.Path:
    """Write config.yaml, loss_resolution.csv, and an old README."""
    raw = optimization_fakes.raw_config()
    raw["rocks"] = list(_ROCKS)
    config_path = tmp_path / result_figures.CONFIG_FILE_NAME
    config_path.write_text(yaml.safe_dump(raw))
    table_path = tmp_path / loss_resolution.TABLE_FILE_NAME
    _loss_table().to_csv(table_path, index=False)
    figures = tmp_path / result_figures.FIGURES_DIR_NAME
    figures.mkdir()
    (figures / loss_resolution.README_FILE_NAME).write_text(_OLD_README)
    return tmp_path


def _assert_png(path: pathlib.Path) -> None:
    assert path.is_file()
    assert path.read_bytes()[: len(_PNG_SIGNATURE)] == _PNG_SIGNATURE


def test_gain_run_errors_keeps_only_negative_predicted_loss():
    errors = gain_cause.gain_run_errors(_loss_table())

    assert list(errors.columns) == list(gain_cause.ERROR_COLUMNS)
    assert errors["rock"].tolist() == ["RockA"] * 3 + ["RockB"]
    assert errors["start_error_mol"].tolist() == pytest.approx(
        [-0.2, 0.0, -0.1, -0.5]
    )
    assert errors["end_error_mol"].tolist() == pytest.approx(
        [-0.05, 0.2, 0.1, -0.3]
    )


def test_summary_gives_counts_shares_and_medians_in_rock_order():
    summary = gain_cause.summarize_gain_cause(_loss_table(), _ROCKS)

    assert list(summary.columns) == list(gain_cause.SUMMARY_COLUMNS)
    assert summary["rock"].tolist() == list(_ROCKS)
    assert summary["n_runs"].tolist() == [2, 4, 1]
    assert summary["n_gain_runs"].tolist() == [0, 3, 1]
    rock_a = summary.set_index("rock").loc["RockA"]
    # A zero start error is not "too low".
    assert rock_a["start_too_low_percent"] == pytest.approx(200 / 3)
    assert rock_a["end_too_high_percent"] == pytest.approx(200 / 3)
    assert rock_a["median_start_error_mol"] == pytest.approx(-0.1)
    assert rock_a["median_end_error_mol"] == pytest.approx(0.1)
    rock_b = summary.set_index("rock").loc["RockB"]
    assert rock_b["start_too_low_percent"] == pytest.approx(100.0)
    assert rock_b["end_too_high_percent"] == pytest.approx(0.0)


def test_summary_of_rock_without_gain_runs_has_zero_count_and_nan():
    summary = gain_cause.summarize_gain_cause(_loss_table(), _ROCKS)

    rock_c = summary.set_index("rock").loc["RockC"]
    assert rock_c["n_gain_runs"] == 0
    assert math.isnan(rock_c["start_too_low_percent"])
    assert math.isnan(rock_c["median_end_error_mol"])


def test_summary_rejects_rock_without_runs():
    with pytest.raises(ValueError, match="RockD"):
        gain_cause.summarize_gain_cause(_loss_table(), ("RockA", "RockD"))


def test_summary_rejects_missing_columns():
    table = _loss_table().drop(columns="predicted_end_mol")

    with pytest.raises(ValueError, match="predicted_end_mol"):
        gain_cause.summarize_gain_cause(table, _ROCKS)


def test_read_loss_table_without_file_tells_to_run_loss_resolution(
    tmp_path: pathlib.Path,
):
    with pytest.raises(FileNotFoundError, match="loss_resolution"):
        gain_cause.read_loss_table(tmp_path)


def test_read_loss_table_rejects_missing_columns(tmp_path: pathlib.Path):
    path = tmp_path / loss_resolution.TABLE_FILE_NAME
    _loss_table().drop(columns="real_end_mol").to_csv(path, index=False)

    with pytest.raises(ValueError, match="real_end_mol"):
        gain_cause.read_loss_table(tmp_path)


def test_read_loss_table_keeps_run_id_as_text(tmp_path: pathlib.Path):
    path = tmp_path / loss_resolution.TABLE_FILE_NAME
    _loss_table().to_csv(path, index=False)

    table = gain_cause.read_loss_table(tmp_path)

    assert table["run_id"].iloc[0] == "100"


def test_plot_writes_png(tmp_path: pathlib.Path):
    table = _loss_table()
    summary = gain_cause.summarize_gain_cause(table, _ROCKS)
    path = tmp_path / "nested" / gain_cause.FIGURE_FILE_NAME

    written = gain_cause.plot_gain_cause(
        table, summary, "RockA", _WINDOW_DAYS, path
    )

    assert written == path
    _assert_png(path)


def test_plot_rejects_example_rock_without_gain_runs(tmp_path: pathlib.Path):
    table = _loss_table()
    summary = gain_cause.summarize_gain_cause(table, _ROCKS)

    with pytest.raises(ValueError, match="RockC"):
        gain_cause.plot_gain_cause(
            table, summary, "RockC", _WINDOW_DAYS, tmp_path / "a.png"
        )


def test_write_gain_cause_writes_summary_png_and_readme(
    tmp_path: pathlib.Path,
):
    results = _results_folder(tmp_path)

    for _ in range(2):
        paths = gain_cause.write_gain_cause(results, "RockA")

    summary = pd.read_csv(paths[0])
    readme = (
        results / result_figures.FIGURES_DIR_NAME / "README.md"
    ).read_text()
    assert paths[0].name == gain_cause.SUMMARY_FILE_NAME
    assert summary["rock"].tolist() == list(_ROCKS)
    _assert_png(paths[1])
    assert readme == _OLD_README + gain_cause.README_ENTRY


def test_write_gain_cause_rejects_unknown_example_rock(tmp_path: pathlib.Path):
    results = _results_folder(tmp_path)

    with pytest.raises(ValueError, match="Calcite"):
        gain_cause.write_gain_cause(results, "Calcite")


def test_main_writes_figure(tmp_path: pathlib.Path):
    results = _results_folder(tmp_path)

    gain_cause.main(["--results", str(results), "--example-rock", "RockB"])

    _assert_png(
        results / result_figures.FIGURES_DIR_NAME / gain_cause.FIGURE_FILE_NAME
    )
