r"""Show why a low trajectory RMSE does not resolve the H2 loss.

The surrogate predicts the full H2 curve with a small error (RMSE). But
the H2 loss (H2 at t_start minus H2 at t_end) is a small difference of two
large values. The error of the loss is often larger than the real loss.
This module measures this on the eligible test runs of each rock. It
writes one table, one summary, and figure 07.

Usage, from the repository root:

    PYTHONPATH=. env312/bin/python -m \
        conditional_input_optimization.optimization.loss_resolution \
        --results conditional_input_optimization/results/<run>

NOTE: Figure 07 is not part of result_figures.write_all_figures. This
figure needs the frozen surrogate and the run data, but result_figures
reads only the CSV files of a results folder.

NOTE: result_figures.write_all_figures writes a new figures/README.md
without the figure 07 entry. Run this module again after it.

This module uses the private style helpers and the palette of
result_figures, and experiment._load_checked_surrogate. Reason: figure 07
must look like figures 01 to 06, and the surrogate must pass the same
split check as in the experiment. A copy of this code would drift.

Pattern: Facade. write_loss_resolution hides the config, the run data,
the split, the surrogate, the table, and the figure behind one call.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import pathlib
import re
from collections.abc import Sequence

import matplotlib.axes
import matplotlib.backends.backend_agg
import matplotlib.figure
import matplotlib.patches
import matplotlib.transforms
import numpy as np
import pandas as pd

from conditional_input_optimization.optimization import (
    experiment,
    experiment_config,
    objectives,
    predict,
    result_figures,
)
from conditional_input_optimization.optimization import (
    surrogate as surrogate_lib,
)
from conditional_input_optimization.run_data import (
    rock_source,
    run_table,
    run_table_cache,
)

_LOGGER = logging.getLogger(__name__)

TABLE_FILE_NAME = "loss_resolution.csv"
SUMMARY_FILE_NAME = "loss_resolution_summary.csv"
FIGURE_FILE_NAME = "07_rmse_vs_loss.png"
README_FILE_NAME = "README.md"
DEFAULT_EXAMPLE_ROCK = "Calcite"
README_ENTRY = (
    f"- `{FIGURE_FILE_NAME}`: why a low curve error (RMSE) does not give a\n"
    "  correct H2 loss. A shows one test run with the median loss error, and\n"
    "  B shows the medians of each rock (module `loss_resolution`).\n"
)
_README_HEADER = "# Figures\n"

TABLE_COLUMNS = (
    "rock",
    "run_id",
    "real_start_mol",
    "real_end_mol",
    "predicted_start_mol",
    "predicted_end_mol",
    "trajectory_rmse_mol",
    "real_loss_mol",
    "predicted_loss_mol",
    "start_abs_error_mol",
    "end_abs_error_mol",
    "loss_abs_error_mol",
)
_MEDIAN_COLUMNS = (
    "real_start_mol",
    "trajectory_rmse_mol",
    "real_loss_mol",
    "start_abs_error_mol",
    "end_abs_error_mol",
    "loss_abs_error_mol",
)

_REAL_COLOR = result_figures._SERIES_COLORS[0]
_PREDICTED_COLOR = result_figures._SERIES_COLORS[1]
_REAL_NAME = "Real"
_RMSE_COLOR = result_figures._SERIES_COLORS[2]
_ERROR_COLOR = result_figures._CRITICAL
_PREDICTED_DASH = (0, (5, 2))
_CURVE_WIDTH = 1.8
_ARROW_WIDTH = 1.5
_FIGURE_HEIGHT = 8.0
_HEIGHT_RATIOS = (1.0, 1.3)
_WIDTH_RATIOS = (1.0, 1.4)
# The zoom view shows the 4 window points with this padding, as a fraction
# of their range. The minimum padding is a fraction of the largest point.
_ZOOM_PADDING = 0.6
_MIN_ZOOM_FRACTION = 0.01
# Extra room above and below the points for the arrow labels, in padding
# units. The real label stands above the points, the predicted one below.
_LABEL_HEADROOM = 1.8
_FULL_VIEW_HEADROOM = 1.3
# The arrows stand right of t_end, at these fractions of the window length.
_ARROW_OFFSETS = (0.08, 0.32)
_ANNOTATION_ROOM = 0.47
_LABEL_OFFSET_POINTS = 5
_ZOOM_TICK_COUNT = 4
_BAR_STEP = 0.26
_BAR_FILL = 0.9
_RATIO_COLUMN_X = 1.02


@dataclasses.dataclass(frozen=True, eq=False)
class LossResolution:
    """The loss table and the H2 curves of the eligible test runs.

    Attributes:
        table: One row for each run, columns TABLE_COLUMNS. Row i belongs
            to real_h2[i] and predicted_h2[i].
        summary: One row for each rock. See summarize.
        time_days: The time axis, shape (T,), in days.
        real_h2: The real (PHREEQC) H2 amount, shape (n, T), in mol.
        predicted_h2: The predicted H2 amount, shape (n, T), in mol.
        window: The time indices of the loss.

    Raises:
        ValueError: If the shapes do not agree.
    """

    table: pd.DataFrame
    summary: pd.DataFrame
    time_days: np.ndarray
    real_h2: np.ndarray
    predicted_h2: np.ndarray
    window: objectives.TimeWindow

    def __post_init__(self) -> None:
        """Check that the table and the curves have the same runs."""
        expected = (len(self.table), len(self.time_days))
        for name in ("real_h2", "predicted_h2"):
            if getattr(self, name).shape != expected:
                raise ValueError(
                    f"LossResolution.{name} has shape "
                    f"{getattr(self, name).shape}, expected {expected}."
                )


def eligible_test_rows(
    rocks: np.ndarray,
    labels: np.ndarray,
    real_start_mol: np.ndarray,
    selected_rocks: Sequence[str],
    min_start_mol: float,
) -> np.ndarray:
    """Return the rows of the eligible test runs of the selected rocks.

    A run is eligible if its real H2 at t_start is >= min_start_mol. The
    same rule selects the runs of experiment.check_rock.

    Time and memory: O(N).

    Args:
        rocks: The rock of each run, shape (N,).
        labels: The split label of each run, shape (N,).
        real_start_mol: The real H2 at t_start, shape (N,), in mol.
        selected_rocks: The rocks to keep.
        min_start_mol: The smallest eligible H2 at t_start, in mol.

    Returns:
        The row indices, shape (n,), in increasing order.
    """
    mask = (
        np.isin(rocks, list(selected_rocks))
        & (labels == experiment.SPLIT_TEST)
        & (real_start_mol >= min_start_mol)
    )
    return np.flatnonzero(mask)


def run_loss_table(
    rocks: np.ndarray,
    run_ids: np.ndarray,
    real_h2: np.ndarray,
    predicted_h2: np.ndarray,
    window: objectives.TimeWindow,
) -> pd.DataFrame:
    """Compare the real and the predicted H2 curve and loss of each run.

    The loss is H2(t_start) - H2(t_end), in mol. The RMSE uses all T time
    points of the curve.

    Time: O(n * T). Memory: O(n * T) for one temporary difference array.

    Args:
        rocks: The rock of each run, shape (n,).
        run_ids: The run id of each run, shape (n,).
        real_h2: The real H2 amount, shape (n, T), in mol.
        predicted_h2: The predicted H2 amount, shape (n, T), in mol.
        window: The time indices of t_start and t_end.

    Returns:
        One row for each run, columns TABLE_COLUMNS, values in mol.

    Raises:
        ValueError: If the curve shapes are not equal.
    """
    if real_h2.shape != predicted_h2.shape:
        raise ValueError(
            f"real_h2 shape {real_h2.shape} is not equal to predicted_h2 "
            f"shape {predicted_h2.shape}."
        )
    start, end = window.start_index, window.end_index
    real_loss = real_h2[:, start] - real_h2[:, end]
    predicted_loss = predicted_h2[:, start] - predicted_h2[:, end]
    rmse = np.sqrt(np.mean((predicted_h2 - real_h2) ** 2, axis=1))
    columns = {
        "rock": rocks,
        "run_id": run_ids,
        "real_start_mol": real_h2[:, start],
        "real_end_mol": real_h2[:, end],
        "predicted_start_mol": predicted_h2[:, start],
        "predicted_end_mol": predicted_h2[:, end],
        "trajectory_rmse_mol": rmse,
        "real_loss_mol": real_loss,
        "predicted_loss_mol": predicted_loss,
        "start_abs_error_mol": np.abs(
            predicted_h2[:, start] - real_h2[:, start]
        ),
        "end_abs_error_mol": np.abs(predicted_h2[:, end] - real_h2[:, end]),
        "loss_abs_error_mol": np.abs(predicted_loss - real_loss),
    }
    return pd.DataFrame(columns, columns=list(TABLE_COLUMNS))


def summarize(table: pd.DataFrame, rocks: Sequence[str]) -> pd.DataFrame:
    """Return the median values of each rock.

    error_over_loss is the median loss error divided by the median real
    loss. A value above 1 means that the error is larger than the signal.

    Time: O(n log n) for the medians. Memory: O(n).

    Args:
        table: The rows of run_loss_table.
        rocks: The rocks, in the display order.

    Returns:
        One row for each rock, in the order of rocks. Columns: rock,
        n_runs, the median of each column in _MEDIAN_COLUMNS, and
        error_over_loss.

    Raises:
        ValueError: If a rock has no eligible test run.
    """
    groups = table.groupby("rock")
    medians = groups[list(_MEDIAN_COLUMNS)].median()
    counts = groups.size().rename("n_runs")
    missing = sorted(set(rocks) - set(medians.index))
    if missing:
        raise ValueError(f"The rocks {missing} have no eligible test runs.")
    summary = pd.concat([counts, medians], axis=1).loc[list(rocks)]
    summary["error_over_loss"] = (
        summary["loss_abs_error_mol"] / summary["real_loss_mol"]
    )
    return summary.rename_axis("rock").reset_index()


def median_error_run(table: pd.DataFrame, rock: str) -> int:
    """Return the run whose loss error is the closest to the rock median.

    This rule gives a typical run, not a dramatic one. A tie goes to the
    first row, so the choice is the same in each call.

    Time: O(n).

    Args:
        table: The rows of run_loss_table.
        rock: The rock of the run.

    Returns:
        The index label of the chosen row in table.

    Raises:
        ValueError: If the rock has no row.
    """
    errors = table.loc[table["rock"] == rock, "loss_abs_error_mol"]
    if errors.empty:
        raise ValueError(f"The table has no runs of the rock {rock!r}.")
    return int((errors - errors.median()).abs().idxmin())


def compute_loss_resolution(
    table: run_table.RunTable,
    labels: np.ndarray,
    surrogate: surrogate_lib.FrozenSurrogate,
    config: experiment_config.ExperimentConfig,
) -> LossResolution:
    """Predict the eligible test runs and compare them with the real runs.

    Time: O(n * T * H^2) for the LSTM (H = hidden size), with n eligible
    test runs. Memory: O(n * T) for the two curve arrays plus one model
    batch (predict.predict_output, under torch.no_grad).

    Args:
        table: All runs of all rocks.
        labels: The split label of each run, shape (N,).
        surrogate: The frozen surrogate.
        config: The experiment config. It gives the rocks, the target,
            and the batch size.

    Returns:
        The table, the summary, and the curves.

    Raises:
        ValueError: If a time is not on the axis or a rock has no runs.
    """
    target = config.target
    window = objectives.TimeWindow.from_days(
        table.time_days, target.start_days, target.end_days
    )
    real_all = table.output(target.output)
    rows = eligible_test_rows(
        table.rocks,
        labels,
        real_all[:, window.start_index],
        config.rocks,
        target.min_start_mol,
    )
    real = np.asarray(real_all[rows])
    predicted = predict.predict_output(
        surrogate,
        np.asarray(table.conditions[rows]),
        output_index=run_table.OUTPUT_FEATURES.index(target.output),
        batch_size=config.report.batch_size,
    )
    frame = run_loss_table(
        table.rocks[rows], table.run_ids[rows], real, predicted, window
    )
    return LossResolution(
        table=frame,
        summary=summarize(frame, config.rocks),
        time_days=np.asarray(table.time_days),
        real_h2=real,
        predicted_h2=predicted,
        window=window,
    )


def _window_days(result: LossResolution) -> tuple[float, float]:
    """Return t_start and t_end, in days."""
    window = result.window
    return (
        float(result.time_days[window.start_index]),
        float(result.time_days[window.end_index]),
    )


def _window_points(result: LossResolution, row: int) -> np.ndarray:
    """Return H2 at t_start and t_end, shape (2, 2): (real, predicted)."""
    indices = [result.window.start_index, result.window.end_index]
    return np.stack(
        [result.real_h2[row, indices], result.predicted_h2[row, indices]]
    )


def _zoom_limits(result: LossResolution, row: int) -> tuple[float, float]:
    """Return the y limits of the zoom view of one run, in mol.

    The limits use only the 4 window points. Thus an early peak of a curve
    cannot squeeze the view. The full view shows that peak.
    """
    points = _window_points(result, row)
    low, high = float(points.min()), float(points.max())
    padding = max((high - low) * _ZOOM_PADDING, abs(high) * _MIN_ZOOM_FRACTION)
    room = padding * _LABEL_HEADROOM
    return low - room, high + room


def _draw_curves(
    axes: matplotlib.axes.Axes, result: LossResolution, row: int
) -> None:
    """Draw the real and the predicted H2 curve of one run."""
    axes.plot(
        result.time_days,
        result.real_h2[row],
        color=_REAL_COLOR,
        lw=_CURVE_WIDTH,
        label="Real H2 (PHREEQC)",
    )
    axes.plot(
        result.time_days,
        result.predicted_h2[row],
        color=_PREDICTED_COLOR,
        lw=_CURVE_WIDTH,
        ls=_PREDICTED_DASH,
        label="Predicted H2 (LSTM surrogate)",
    )
    axes.set_xlabel("Time (days)")
    axes.set_ylabel("H2 gas (mol)")
    result_figures._style_axes(axes, "y")


def _metrics_note(row: pd.Series) -> str:
    """Return the note with the RMSE, the real loss, and the loss error."""
    return (
        f"Curve error (RMSE): {row['trajectory_rmse_mol']:.3f} mol\n"
        f"Real loss: {row['real_loss_mol']:.3f} mol\n"
        f"Loss error: {row['loss_abs_error_mol']:.3f} mol"
    )


def _draw_full_view(
    axes: matplotlib.axes.Axes, result: LossResolution, row: int
) -> None:
    """Draw the full curves, a box around the zoom area, and a note."""
    _draw_curves(axes, result, row)
    start_day, end_day = _window_days(result)
    low, high = _zoom_limits(result, row)
    axes.add_patch(
        matplotlib.patches.Rectangle(
            (start_day, low),
            end_day - start_day,
            high - low,
            fill=False,
            edgecolor=result_figures._INK_SECONDARY,
            lw=result_figures._HAIRLINE,
            ls=result_figures._THRESHOLD_DASH,
        )
    )
    axes.annotate(
        "zoom →",
        (end_day, high),
        xytext=(0, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=result_figures._SMALL_FONT,
        color=result_figures._INK_SECONDARY,
    )
    peak = max(result.real_h2[row].max(), result.predicted_h2[row].max())
    axes.set_ylim(0, peak * _FULL_VIEW_HEADROOM)
    axes.legend(loc="upper right")
    axes.text(
        0.98,
        0.03,
        _metrics_note(result.table.loc[row]),
        transform=axes.transAxes,
        ha="right",
        va="bottom",
        fontsize=result_figures._SMALL_FONT,
    )


def _draw_loss_arrow(
    axes: matplotlib.axes.Axes,
    days: tuple[float, float],
    amounts: np.ndarray,
    x_position: float,
    color: str,
) -> None:
    """Draw dots at the window points and an arrow from start to end.

    Args:
        axes: The zoom plot.
        days: t_start and t_end, in days.
        amounts: H2 at t_start and t_end, shape (2,), in mol.
        x_position: The x value of the arrow, in days.
        color: The color of the curve.
    """
    start, end = float(amounts[0]), float(amounts[1])
    axes.scatter(
        days,
        amounts,
        s=result_figures._MARKER_AREA,
        color=color,
        zorder=4,
        edgecolors=result_figures._BACKGROUND,
    )
    for day, level in zip(days, (start, end), strict=True):
        axes.plot(
            (day, x_position),
            (level, level),
            color=color,
            lw=result_figures._HAIRLINE,
            ls=":",
        )
    axes.annotate(
        "",
        xy=(x_position, end),
        xytext=(x_position, start),
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": _ARROW_WIDTH,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def _draw_loss_label(
    axes: matplotlib.axes.Axes,
    anchor: tuple[float, float],
    text: str,
    color: str,
    above: bool,
) -> None:
    """Write a loss label above or below the points, centered on its arrow.

    Args:
        axes: The zoom plot.
        anchor: The x value of the arrow (days) and the y value of the
            highest or the lowest window point (mol).
        text: The label.
        color: The color of the curve.
        above: True puts the label above the anchor, False below it.
    """
    sign = 1 if above else -1
    axes.annotate(
        text,
        anchor,
        xytext=(0, sign * _LABEL_OFFSET_POINTS),
        textcoords="offset points",
        ha="center",
        va="bottom" if above else "top",
        fontsize=result_figures._SMALL_FONT,
        fontweight="bold",
        color=color,
    )


def _draw_zoom_view(
    axes: matplotlib.axes.Axes, result: LossResolution, row: int
) -> None:
    """Draw the zoomed curves with the real and the predicted loss arrows."""
    _draw_curves(axes, result, row)
    days = _window_days(result)
    span = days[1] - days[0]
    points = _window_points(result, row)
    curves = ((_REAL_NAME, _REAL_COLOR), ("Predicted", _PREDICTED_COLOR))
    for amounts, (name, color), offset in zip(
        points, curves, _ARROW_OFFSETS, strict=True
    ):
        x_position = days[1] + span * offset
        _draw_loss_arrow(axes, days, amounts, x_position, color)
        loss = float(amounts[0] - amounts[1])
        above = name == _REAL_NAME
        anchor = (x_position, float(points.max() if above else points.min()))
        label = f"{name} loss\n{loss:.3f} mol"
        _draw_loss_label(axes, anchor, label, color, above)
    axes.axvline(days[1], color=result_figures._GRIDLINE, lw=1)
    ticks = [days[0], *np.linspace(0, days[1], _ZOOM_TICK_COUNT)[1:]]
    axes.set_xticks(ticks, labels=[f"{tick:g}" for tick in ticks])
    axes.set_xlim(days[0], days[1] + span * _ANNOTATION_ROOM)
    axes.set_ylim(*_zoom_limits(result, row))


def _draw_rock_bars(axes: matplotlib.axes.Axes, summary: pd.DataFrame) -> None:
    """Draw the grouped median bars of each rock, in mol."""
    series = (
        ("real_loss_mol", "Median real loss", _REAL_COLOR),
        ("loss_abs_error_mol", "Median loss error", _ERROR_COLOR),
        ("trajectory_rmse_mol", "Median curve error (RMSE)", _RMSE_COLOR),
    )
    positions = np.arange(len(summary))
    for index, (column, label, color) in enumerate(series):
        axes.barh(
            positions + (index - 1) * _BAR_STEP,
            summary[column],
            height=_BAR_STEP * _BAR_FILL,
            color=color,
            label=label,
        )
    axes.set_xlim(0, None)
    axes.set_xlabel("H2 amount (mol)")
    result_figures._rock_axis(axes, summary["rock"].tolist())
    result_figures._style_axes(axes, "x")
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3)


def _draw_ratio_column(
    axes: matplotlib.axes.Axes, summary: pd.DataFrame
) -> None:
    """Write the loss error / real loss ratio right of each rock row."""
    transform = matplotlib.transforms.blended_transform_factory(
        axes.transAxes, axes.transData
    )
    axes.text(
        _RATIO_COLUMN_X,
        -0.5,
        "Error / real loss",
        transform=transform,
        ha="left",
        va="bottom",
        fontsize=result_figures._SMALL_FONT,
        color=result_figures._INK_SECONDARY,
    )
    for position, ratio in enumerate(summary["error_over_loss"]):
        axes.text(
            _RATIO_COLUMN_X,
            position,
            f"{ratio:.1f}×",
            transform=transform,
            ha="left",
            va="center",
            color=_ERROR_COLOR,
            fontweight="bold",
        )


def _new_mosaic() -> tuple[matplotlib.figure.Figure, dict]:
    """Return a figure on an Agg canvas: 2 views of A on top, B below."""
    figure = matplotlib.figure.Figure(
        figsize=(result_figures._FIGURE_WIDTH, _FIGURE_HEIGHT),
        layout="constrained",
    )
    matplotlib.backends.backend_agg.FigureCanvasAgg(figure)
    panels = figure.subplot_mosaic(
        [["full", "zoom"], ["rocks", "rocks"]],
        height_ratios=_HEIGHT_RATIOS,
        width_ratios=_WIDTH_RATIOS,
    )
    return figure, panels


def _figure_title(result: LossResolution, row: int) -> str:
    """Return the figure title with the run id and the choice rule of A."""
    run = result.table.loc[row]
    n_runs = int((result.table["rock"] == run["rock"]).sum())
    rock = str(run["rock"]).replace("_", " ")
    return (
        "Low curve error, but the loss is smaller than the error\n"
        f"A: {rock} test run {run['run_id']}. Rule: of the {n_runs} "
        f"{rock} test runs, its loss error is the closest to the median."
    )


@result_figures._style
def plot_loss_resolution(
    result: LossResolution, example_rock: str, output_path: pathlib.Path
) -> pathlib.Path:
    """Draw figure 07: one example run (A) and the medians of each rock (B).

    Args:
        result: The loss resolution of the eligible test runs.
        example_rock: The rock of the example run in panel A.
        output_path: The PNG file to write.

    Returns:
        The path of the written PNG file.

    Raises:
        ValueError: If example_rock has no run.
    """
    row = median_error_run(result.table, example_rock)
    figure, panels = _new_mosaic()
    _draw_full_view(panels["full"], result, row)
    _draw_zoom_view(panels["zoom"], result, row)
    _draw_rock_bars(panels["rocks"], result.summary)
    _draw_ratio_column(panels["rocks"], result.summary)
    start_day, end_day = _window_days(result)
    panels["full"].set_title("A. The two curves almost match")
    panels["zoom"].set_title(
        f"A, zoom. Loss = H2({start_day:g} d) − H2({end_day:g} d)"
    )
    ratios = result.summary["error_over_loss"]
    panels["rocks"].set_title(
        "B. All rocks, median of the test runs: the loss error is "
        f"{ratios.min():.1f}× to {ratios.max():.1f}× the real loss"
    )
    figure.suptitle(
        _figure_title(result, row), fontsize=result_figures._BASE_FONT + 1
    )
    return result_figures._save(figure, output_path)


def _readme_entry_pattern(file_name: str) -> re.Pattern[str]:
    """Return the pattern of one README entry of a figure file.

    An entry is the first line and its indented continuation lines.
    """
    return re.compile(
        rf"^- `{re.escape(file_name)}`.*\n(?:  .*\n)*", re.MULTILINE
    )


def add_readme_entry(
    figures_dir: pathlib.Path,
    file_name: str = FIGURE_FILE_NAME,
    entry: str = README_ENTRY,
) -> pathlib.Path:
    """Add or replace the entry of one figure in the figures README.md.

    An old entry keeps its position. A new entry goes to the end. Other
    modules (for example, gain_cause for figure 08) use this function, so
    that all entries have the same format.

    Args:
        figures_dir: The figures folder.
        file_name: The PNG file name of the figure.
        entry: The entry text. It starts with "- `<file_name>`" and each
            continuation line starts with two spaces.

    Returns:
        The path of README.md.

    Raises:
        ValueError: If the entry does not have the entry format.
    """
    pattern = _readme_entry_pattern(file_name)
    if not pattern.fullmatch(entry):
        raise ValueError(
            f"The README entry must start with '- `{file_name}`', indent "
            f"each next line with two spaces, and end with a newline: "
            f"{entry!r}"
        )
    path = pathlib.Path(figures_dir) / README_FILE_NAME
    text = path.read_text() if path.is_file() else _README_HEADER
    match = pattern.search(text)
    if match:
        rest = pattern.sub("", text[match.end() :])
        text = text[: match.start()] + entry + rest
    else:
        if not text.endswith("\n"):
            text += "\n"
        text += entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def write_outputs(
    result: LossResolution, results_dir: pathlib.Path, example_rock: str
) -> list[pathlib.Path]:
    """Write the table, the summary, figure 07, and the README entry.

    Args:
        result: The loss resolution.
        results_dir: The results folder.
        example_rock: The rock of the example run in panel A.

    Returns:
        The paths of the table, the summary, and the PNG file.
    """
    results_dir = pathlib.Path(results_dir)
    figures_dir = results_dir / result_figures.FIGURES_DIR_NAME
    table_path = results_dir / TABLE_FILE_NAME
    summary_path = results_dir / SUMMARY_FILE_NAME
    result.table.to_csv(table_path, index=False)
    result.summary.to_csv(summary_path, index=False)
    figure_path = plot_loss_resolution(
        result, example_rock, figures_dir / FIGURE_FILE_NAME
    )
    add_readme_entry(figures_dir)
    return [table_path, summary_path, figure_path]


def read_results_config(
    results_dir: pathlib.Path,
) -> experiment_config.ExperimentConfig:
    """Read config.yaml of a results folder.

    Args:
        results_dir: The results folder of one experiment.

    Returns:
        The config of the experiment.

    Raises:
        FileNotFoundError: If the folder or config.yaml does not exist.
    """
    results_dir = pathlib.Path(results_dir)
    if not results_dir.is_dir():
        raise FileNotFoundError(
            f"The results folder {results_dir} does not exist."
        )
    config_path = results_dir / result_figures.CONFIG_FILE_NAME
    if not config_path.is_file():
        raise FileNotFoundError(f"{config_path} does not exist.")
    return experiment_config.load_config(config_path)


def _load_run_data(
    config: experiment_config.ExperimentConfig, repo_root: pathlib.Path
) -> tuple[run_table.RunTable, np.ndarray, surrogate_lib.FrozenSurrogate]:
    """Load the run table, the split labels, and the checked surrogate."""
    sources = rock_source.load_rock_sources(
        repo_root / config.data.rock_config, repo_root
    )
    table = run_table_cache.load_or_build_run_table(
        sources, repo_root / config.data.cache_dir
    )
    labels = experiment.split_labels(table.rocks, config.split)
    surrogate, _ = experiment._load_checked_surrogate(
        config, repo_root, table, labels == experiment.SPLIT_TRAIN
    )
    return table, labels, surrogate


def write_loss_resolution(
    results_dir: pathlib.Path,
    repo_root: pathlib.Path,
    example_rock: str = DEFAULT_EXAMPLE_ROCK,
) -> list[pathlib.Path]:
    """Compute the loss resolution of a results folder and write it.

    Pattern: Facade.

    Args:
        results_dir: The results folder. It must contain config.yaml.
        repo_root: The folder that the config paths start from.
        example_rock: The rock of the example run in panel A.

    Returns:
        The paths of the table, the summary, and the PNG file.

    Raises:
        FileNotFoundError: If the folder, config.yaml, or a model file
            does not exist.
        ValueError: If example_rock is not a config rock, or a rock has no
            eligible test run.
    """
    config = read_results_config(results_dir)
    if example_rock not in config.rocks:
        raise ValueError(
            f"The example rock {example_rock!r} is not in the config rocks "
            f"{list(config.rocks)}."
        )
    table, labels, surrogate = _load_run_data(config, pathlib.Path(repo_root))
    result = compute_loss_resolution(table, labels, surrogate, config)
    return write_outputs(result, results_dir, example_rock)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=pathlib.Path, required=True)
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path.cwd(),
        help="The folder that the config paths start from. Default: cwd.",
    )
    parser.add_argument(
        "--example-rock",
        default=DEFAULT_EXAMPLE_ROCK,
        help=f"The rock of panel A. Default: {DEFAULT_EXAMPLE_ROCK}.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the loss resolution table, summary, and figure 07.

    Args:
        argv: The command line arguments. None uses sys.argv.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    paths = write_loss_resolution(
        args.results, args.repo_root, args.example_rock
    )
    for path in paths:
        _LOGGER.info("Wrote %s", path)


if __name__ == "__main__":
    main()
