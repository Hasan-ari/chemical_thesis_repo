r"""Show why the surrogate predicts an H2 gain that does not happen.

The real (PHREEQC) H2 loss is above 0 in the test runs. But in some test
runs, the predicted loss is below 0 (a predicted H2 gain). The loss is
H2(t_start) - H2(t_end). Thus a predicted gain comes from a too-low
predicted start, a too-high predicted end, or both. This module counts
the two errors in the predicted-gain runs of each rock. It writes one
summary and figure 08.

Usage, from the repository root:

    PYTHONPATH=. env312/bin/python -m \
        conditional_input_optimization.optimization.gain_cause \
        --results conditional_input_optimization/results/<run>

NOTE: Run loss_resolution first. This module reads only its table
(loss_resolution.csv) and config.yaml. It does not load the surrogate.

NOTE: result_figures.write_all_figures writes a new figures/README.md
without the figure 08 entry. Run this module again after it.

This module uses the private style helpers and the palette of
result_figures, and the table name, the config reader, and the README
helper of loss_resolution. Reason: figure 08 must look like figures 01 to
07, and it reads the table that loss_resolution writes. A copy of this
code would drift.

Pattern: Facade. write_gain_cause hides the files, the summary, and the
figure behind one call.
"""

from __future__ import annotations

import argparse
import logging
import pathlib
from collections.abc import Sequence

import matplotlib.axes
import matplotlib.backends.backend_agg
import matplotlib.figure
import matplotlib.transforms
import numpy as np
import pandas as pd

from conditional_input_optimization.optimization import (
    loss_resolution,
    result_figures,
)

_LOGGER = logging.getLogger(__name__)

SUMMARY_FILE_NAME = "gain_cause_summary.csv"
FIGURE_FILE_NAME = "08_predicted_gain_cause.png"
README_ENTRY = (
    f"- `{FIGURE_FILE_NAME}`: why the surrogate predicts an H2 gain (loss\n"
    "  below 0) that does not happen. A shows the start and the end error of\n"
    "  the predicted-gain runs of one rock, and B shows the share of each\n"
    "  error for each rock (module `gain_cause`).\n"
)
REQUIRED_COLUMNS = (
    "rock",
    "run_id",
    "real_start_mol",
    "real_end_mol",
    "predicted_start_mol",
    "predicted_end_mol",
    "real_loss_mol",
    "predicted_loss_mol",
)
ERROR_COLUMNS = ("rock", "run_id", "start_error_mol", "end_error_mol")
SUMMARY_COLUMNS = (
    "rock",
    "n_runs",
    "n_gain_runs",
    "start_too_low_percent",
    "end_too_high_percent",
    "median_start_error_mol",
    "median_end_error_mol",
)

_PERCENT = 100.0
_START_COLOR = result_figures._SERIES_COLORS[0]
_END_COLOR = result_figures._SERIES_COLORS[1]
# Panel A drops the outer tails, so that the core of the errors is wide.
_CLIP_PERCENTILES = (1.0, 99.0)
_HISTOGRAM_BINS = 40
# Room above the highest bar for the row note, as a factor of its height.
_HISTOGRAM_HEADROOM = 1.6
_FIGURE_HEIGHT = 9.0
_HEIGHT_RATIOS = (1.0, 1.0, 2.8)
_TITLE_PAD = 16
_ZERO_LINE_WIDTH = 1.0
_REGION_OFFSET_POINTS = 4
_BAR_STEP = 0.38
_BAR_FILL = 0.9
_VALUE_OFFSET = 1.5
_SHARE_AXIS_RIGHT = 110.0
_SHARE_TICKS = np.arange(0, 101, 25)
_HALF_SHARE = 50.0
_LABEL_BOX = {
    "facecolor": result_figures._BACKGROUND,
    "edgecolor": "none",
    "pad": 0.5,
}


def read_loss_table(results_dir: pathlib.Path) -> pd.DataFrame:
    """Read loss_resolution.csv of a results folder.

    Args:
        results_dir: The results folder of one experiment.

    Returns:
        One row for each eligible test run. The run_id column is text.

    Raises:
        FileNotFoundError: If loss_resolution.csv does not exist.
        ValueError: If a column of REQUIRED_COLUMNS is missing.
    """
    path = pathlib.Path(results_dir) / loss_resolution.TABLE_FILE_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist. Run "
            "conditional_input_optimization.optimization.loss_resolution "
            "on this results folder first."
        )
    table = pd.read_csv(path, dtype={"run_id": str})
    result_figures._require_columns(table, REQUIRED_COLUMNS, path.name)
    return table


def gain_run_errors(table: pd.DataFrame) -> pd.DataFrame:
    """Return the start and the end error of each predicted-gain run.

    A predicted-gain run has a predicted loss below 0. An error is the
    predicted H2 minus the real H2. Below 0, the model is too low. Above
    0, the model is too high.

    Time and memory: O(n), vectorized.

    Args:
        table: The rows of loss_resolution.csv, with REQUIRED_COLUMNS.

    Returns:
        One row for each predicted-gain run, columns ERROR_COLUMNS, errors
        in mol.

    Raises:
        ValueError: If a column of REQUIRED_COLUMNS is missing.
    """
    result_figures._require_columns(table, REQUIRED_COLUMNS, "The table")
    gain = table[table["predicted_loss_mol"] < 0]
    errors = pd.DataFrame(
        {
            "rock": gain["rock"],
            "run_id": gain["run_id"],
            "start_error_mol": gain["predicted_start_mol"]
            - gain["real_start_mol"],
            "end_error_mol": gain["predicted_end_mol"] - gain["real_end_mol"],
        },
        columns=list(ERROR_COLUMNS),
    )
    return errors.reset_index(drop=True)


def summarize_gain_cause(
    table: pd.DataFrame, rocks: Sequence[str]
) -> pd.DataFrame:
    """Return the share and the median of each error, for each rock.

    The shares and the medians use only the predicted-gain runs. A rock
    without a predicted-gain run has n_gain_runs = 0 and NaN shares and
    medians.

    Time: O(n log n) for the medians. Memory: O(n).

    Args:
        table: The rows of loss_resolution.csv, with REQUIRED_COLUMNS.
        rocks: The rocks, in the display order.

    Returns:
        One row for each rock, in the order of rocks, columns
        SUMMARY_COLUMNS. Shares in percent, errors in mol.

    Raises:
        ValueError: If a column is missing or a rock has no runs.
    """
    errors = gain_run_errors(table)
    missing = sorted(set(rocks) - set(table["rock"]))
    if missing:
        raise ValueError(
            f"The rocks {missing} have no runs in the table. Run "
            "loss_resolution again with the same config."
        )
    flags = pd.DataFrame(
        {
            "rock": errors["rock"],
            "start_too_low": errors["start_error_mol"] < 0,
            "end_too_high": errors["end_error_mol"] > 0,
            "start_error": errors["start_error_mol"],
            "end_error": errors["end_error_mol"],
        }
    )
    per_rock = flags.groupby("rock").agg(
        n_gain_runs=("rock", "size"),
        start_too_low_percent=("start_too_low", "mean"),
        end_too_high_percent=("end_too_high", "mean"),
        median_start_error_mol=("start_error", "median"),
        median_end_error_mol=("end_error", "median"),
    )
    summary = per_rock.reindex(list(rocks))
    summary[["start_too_low_percent", "end_too_high_percent"]] *= _PERCENT
    summary["n_gain_runs"] = summary["n_gain_runs"].fillna(0).astype(int)
    summary["n_runs"] = table.groupby("rock").size().reindex(list(rocks))
    return summary.rename_axis("rock").reset_index()[list(SUMMARY_COLUMNS)]


def _signed(value: float) -> str:
    """Return the value with 3 decimals and a true minus sign."""
    return f"{value:.3f}".replace("-", "\N{MINUS SIGN}")


def _clip_range(values: np.ndarray) -> tuple[float, float]:
    """Return the x range of panel A: the clip percentiles and 0, in mol."""
    low, high = np.percentile(values, _CLIP_PERCENTILES)
    low, high = min(float(low), 0.0), max(float(high), 0.0)
    if low == high:
        return -1.0, 1.0
    return low, high


def _row_note(name: str, row: pd.Series, error: str) -> str:
    """Return the row note of panel A: the share and the median."""
    if error == "start":
        share, side = row["start_too_low_percent"], "too low"
    else:
        share, side = row["end_too_high_percent"], "too high"
    median = row[f"median_{error}_error_mol"]
    return f"{name}: {share:.0f} % {side}, median {_signed(median)} mol"


def _draw_histogram(
    axes: matplotlib.axes.Axes,
    values: pd.Series,
    edges: np.ndarray,
    color: str,
    note: str,
) -> None:
    """Draw one histogram row of panel A with a zero line and a note.

    Args:
        axes: The row.
        values: The errors of the row, shape (n,), in mol.
        edges: The bin edges, shape (bins + 1,), in mol.
        color: The color of the bars.
        note: The text in the top left corner.
    """
    counts, _, _ = axes.hist(values, bins=edges, color=color)
    axes.axvline(0, color=result_figures._INK_SECONDARY, lw=_ZERO_LINE_WIDTH)
    axes.set_ylim(0, max(float(counts.max()), 1.0) * _HISTOGRAM_HEADROOM)
    axes.set_ylabel("Runs")
    axes.text(
        0.01,
        0.95,
        note,
        transform=axes.transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )
    result_figures._style_axes(axes, "y")


def _draw_region_labels(axes: matplotlib.axes.Axes) -> None:
    """Write "model too low" and "model too high" above the zero line."""
    transform = matplotlib.transforms.blended_transform_factory(
        axes.transData, axes.transAxes
    )
    for text, sign, align in (
        ("\N{LEFTWARDS ARROW} model too low", -1, "right"),
        ("model too high \N{RIGHTWARDS ARROW}", 1, "left"),
    ):
        axes.annotate(
            text,
            (0, 1),
            xycoords=transform,
            xytext=(sign * _REGION_OFFSET_POINTS, 2),
            textcoords="offset points",
            ha=align,
            va="bottom",
            fontsize=result_figures._SMALL_FONT,
            color=result_figures._INK_SECONDARY,
        )


def _clip_note(n_outside: int, n_values: int) -> str:
    """Return the note on the values outside the x range of panel A."""
    low, high = _CLIP_PERCENTILES
    return (
        f"(x range: percentile {low:g} to {high:g} of the errors. "
        f"{n_outside} of {n_values} errors are outside and not shown.)"
    )


def _draw_error_rows(
    panels: dict,
    errors: pd.DataFrame,
    summary_row: pd.Series,
    window_days: tuple[float, float],
) -> None:
    """Draw panel A: the start and the end error of one rock.

    Time: O(n) for the histograms, O(n log n) for the percentiles.
    """
    start, end = errors["start_error_mol"], errors["end_error_mol"]
    values = np.concatenate([start.to_numpy(), end.to_numpy()])
    low, high = _clip_range(values)
    edges = np.linspace(low, high, _HISTOGRAM_BINS + 1)
    rows = (
        (panels["start"], start, _START_COLOR, "start", window_days[0]),
        (panels["end"], end, _END_COLOR, "end", window_days[1]),
    )
    for axes, row_values, color, error, day in rows:
        name = f"{error.capitalize()} ({day:g} d)"
        note = _row_note(name, summary_row, error)
        _draw_histogram(axes, row_values, edges, color, note)
        axes.set_xlim(low, high)
    _draw_region_labels(panels["start"])
    panels["start"].tick_params(labelbottom=False)
    n_outside = int(((values < low) | (values > high)).sum())
    panels["end"].set_xlabel(
        "Model \N{MINUS SIGN} real H2 (mol)\n"
        + _clip_note(n_outside, len(values))
    )


def _draw_share_labels(
    axes: matplotlib.axes.Axes, positions: np.ndarray, shares: pd.Series
) -> None:
    """Write the share at the end of each bar, or a note for no bar."""
    for position, share in zip(positions, shares, strict=True):
        text = "no gain run" if np.isnan(share) else f"{share:.0f} %"
        x_value = 0.0 if np.isnan(share) else share
        axes.text(
            x_value + _VALUE_OFFSET,
            position,
            text,
            ha="left",
            va="center",
            fontsize=result_figures._SMALL_FONT,
            color=result_figures._INK_SECONDARY,
            # The background box keeps a label readable on the 50 % line.
            bbox=_LABEL_BOX,
        )


def _draw_half_line(axes: matplotlib.axes.Axes) -> None:
    """Draw the dashed 50 % line with its label above the plot."""
    axes.axvline(
        _HALF_SHARE,
        color=result_figures._INK_MUTED,
        lw=result_figures._LINE_WIDTH,
        ls=result_figures._THRESHOLD_DASH,
    )
    transform = matplotlib.transforms.blended_transform_factory(
        axes.transData, axes.transAxes
    )
    axes.text(
        _HALF_SHARE,
        1.0,
        f"{_HALF_SHARE:.0f} %",
        transform=transform,
        ha="center",
        va="bottom",
        fontsize=result_figures._SMALL_FONT,
        color=result_figures._INK_SECONDARY,
    )


def _draw_share_bars(axes: matplotlib.axes.Axes, summary: pd.DataFrame) -> None:
    """Draw panel B: the share of each error, for each rock, in percent."""
    series = (
        ("start_too_low_percent", "Start too low", _START_COLOR, -1),
        ("end_too_high_percent", "End too high", _END_COLOR, 1),
    )
    positions = np.arange(len(summary))
    for column, label, color, side in series:
        rows = positions + side * _BAR_STEP / 2
        shares = summary[column].astype(float)
        axes.barh(
            rows,
            shares.fillna(0),
            height=_BAR_STEP * _BAR_FILL,
            color=color,
            label=f"% of gain runs with {label.lower()}",
        )
        _draw_share_labels(axes, rows, shares)
    _draw_half_line(axes)
    labels = [
        f"{rock} (n={n})"
        for rock, n in zip(summary["rock"], summary["n_gain_runs"], strict=True)
    ]
    result_figures._rock_axis(axes, labels)
    axes.set_xlim(0, _SHARE_AXIS_RIGHT)
    axes.set_xticks(_SHARE_TICKS)
    axes.set_xlabel("Share of the predicted-gain runs of the rock (%)")
    result_figures._style_axes(axes, "x")
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=2)


def _figure_title(table: pd.DataFrame) -> str:
    """Return the figure title and the count of runs with a real loss."""
    n_real_loss = int((table["real_loss_mol"] > 0).sum())
    if n_real_loss == len(table):
        real_note = "Real loss > 0 in all runs."
    else:
        real_note = f"Real loss > 0 in {n_real_loss} of {len(table)} runs."
    return (
        "Why the surrogate predicts an H2 gain that does not happen\n"
        "Test runs with a predicted gain (predicted loss < 0). " + real_note
    )


def _new_mosaic() -> tuple[matplotlib.figure.Figure, dict]:
    """Return a figure on an Agg canvas: 2 rows of A on top, B below."""
    figure = matplotlib.figure.Figure(
        figsize=(result_figures._FIGURE_WIDTH, _FIGURE_HEIGHT),
        layout="constrained",
    )
    matplotlib.backends.backend_agg.FigureCanvasAgg(figure)
    panels = figure.subplot_mosaic(
        [["start"], ["end"], ["rocks"]], height_ratios=_HEIGHT_RATIOS
    )
    return figure, panels


@result_figures._style
def plot_gain_cause(
    table: pd.DataFrame,
    summary: pd.DataFrame,
    example_rock: str,
    window_days: tuple[float, float],
    output_path: pathlib.Path,
) -> pathlib.Path:
    """Draw figure 08: the errors of one rock (A) and of all rocks (B).

    Args:
        table: The rows of loss_resolution.csv, with REQUIRED_COLUMNS.
        summary: The rows of summarize_gain_cause.
        example_rock: The rock of panel A.
        window_days: t_start and t_end of the loss, in days.
        output_path: The PNG file to write.

    Returns:
        The path of the written PNG file.

    Raises:
        ValueError: If example_rock is not in the summary or has no
            predicted-gain run.
    """
    by_rock = summary.set_index("rock")
    if example_rock not in by_rock.index:
        raise ValueError(f"The summary has no rock {example_rock!r}.")
    summary_row = by_rock.loc[example_rock]
    n_gain = int(summary_row["n_gain_runs"])
    if n_gain == 0:
        raise ValueError(
            f"The rock {example_rock!r} has no predicted-gain run. Select "
            "another example rock."
        )
    errors = gain_run_errors(table)
    errors = errors[errors["rock"] == example_rock]
    figure, panels = _new_mosaic()
    _draw_error_rows(panels, errors, summary_row, window_days)
    _draw_share_bars(panels["rocks"], summary)
    rock_name = example_rock.replace("_", " ")
    panels["start"].set_title(
        f"A. {rock_name}: the {n_gain} runs with a predicted gain\n"
        "Loss = start \N{MINUS SIGN} end. A too-low start or a too-high end "
        "makes the predicted loss negative.",
        pad=_TITLE_PAD,
    )
    panels["rocks"].set_title(
        "B. All rocks: share of the predicted-gain runs with each error. "
        "A run can have both errors.",
        pad=_TITLE_PAD,
    )
    figure.suptitle(
        _figure_title(table), fontsize=result_figures._BASE_FONT + 1
    )
    return result_figures._save(figure, output_path)


def write_gain_cause(
    results_dir: pathlib.Path,
    example_rock: str = loss_resolution.DEFAULT_EXAMPLE_ROCK,
) -> list[pathlib.Path]:
    """Write the gain cause summary, figure 08, and its README entry.

    Pattern: Facade.

    Args:
        results_dir: The results folder. It must contain config.yaml and
            loss_resolution.csv.
        example_rock: The rock of panel A.

    Returns:
        The paths of the summary and the PNG file.

    Raises:
        FileNotFoundError: If the folder, config.yaml, or
            loss_resolution.csv does not exist.
        ValueError: If a column is missing, a rock has no runs, or the
            example rock has no predicted-gain run.
    """
    results_dir = pathlib.Path(results_dir)
    config = loss_resolution.read_results_config(results_dir)
    if example_rock not in config.rocks:
        raise ValueError(
            f"The example rock {example_rock!r} is not in the config rocks "
            f"{list(config.rocks)}."
        )
    table = read_loss_table(results_dir)
    summary = summarize_gain_cause(table, config.rocks)
    summary_path = results_dir / SUMMARY_FILE_NAME
    summary.to_csv(summary_path, index=False)
    figures_dir = results_dir / result_figures.FIGURES_DIR_NAME
    window_days = (config.target.start_days, config.target.end_days)
    figure_path = plot_gain_cause(
        table,
        summary,
        example_rock,
        window_days,
        figures_dir / FIGURE_FILE_NAME,
    )
    loss_resolution.add_readme_entry(
        figures_dir, FIGURE_FILE_NAME, README_ENTRY
    )
    return [summary_path, figure_path]


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=pathlib.Path, required=True)
    parser.add_argument(
        "--example-rock",
        default=loss_resolution.DEFAULT_EXAMPLE_ROCK,
        help="The rock of panel A. Default: "
        f"{loss_resolution.DEFAULT_EXAMPLE_ROCK}.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the gain cause summary and figure 08.

    Args:
        argv: The command line arguments. None uses sys.argv.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    for path in write_gain_cause(args.results, args.example_rock):
        _LOGGER.info("Wrote %s", path)


if __name__ == "__main__":
    main()
