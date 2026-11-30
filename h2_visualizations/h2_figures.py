"""Draw the H2 trajectory and the H2 loss figures as PNG files.

The colors are the validated default palette of the data-viz guide, light
mode. Each figure has one data hue (categorical slot 1, blue). The panel
title, not a color, names the rock, so eight rocks need no eight-color
palette.
"""

from __future__ import annotations

import functools
import pathlib
from collections.abc import Callable, Sequence
from typing import ParamSpec, TypeVar

import matplotlib
import matplotlib.artist
import matplotlib.axes
import matplotlib.backends.backend_agg
import matplotlib.figure
import matplotlib.lines
import matplotlib.patches
import numpy as np

from h2_visualizations import h2_data

_P = ParamSpec("_P")
_R = TypeVar("_R")

_DPI = 150
_SERIES = "#2a78d6"
_INK_PRIMARY = "#0b0b0b"
_INK_SECONDARY = "#52514e"
_INK_MUTED = "#898781"
_GRIDLINE = "#e1e0d9"
_AXIS_LINE = "#c3c2b7"
_BACKGROUND = "#ffffff"
# Band opacity, outer band first. An inner band is drawn over the outer one,
# so the inner region looks darker.
_BAND_ALPHAS = (0.16, 0.30)
_LINE_WIDTH = 1.6
_HAIRLINE = 0.6
_BASE_FONT = 9
_SMALL_FONT = 7.5
_GRID_SHAPE = (2, 4)
_GRID_FIGSIZE = (11.0, 5.6)
_BOX_FIGSIZE = (11.0, 4.4)
_BOX_WIDTH = 0.55
_BOX_ALPHA = 0.35
_LABEL_GAP = 1.15
# The x-axis ends at the largest whisker times this factor (log axis).
_ROOM = 6.0
_RC_PARAMS = {
    "font.size": _BASE_FONT,
    "font.family": "sans-serif",
    "text.color": _INK_PRIMARY,
    "axes.edgecolor": _AXIS_LINE,
    "axes.labelcolor": _INK_SECONDARY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": _BASE_FONT,
    "axes.titlelocation": "left",
    "xtick.color": _INK_MUTED,
    "ytick.color": _INK_MUTED,
    "xtick.labelcolor": _INK_SECONDARY,
    "ytick.labelcolor": _INK_SECONDARY,
    "legend.frameon": False,
    "figure.facecolor": _BACKGROUND,
    "savefig.facecolor": _BACKGROUND,
}


def _style(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Run a figure function inside the module rcParams.

    Decorator pattern: the rcParams change only inside the call.
    """

    @functools.wraps(function)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with matplotlib.rc_context(_RC_PARAMS):
            return function(*args, **kwargs)

    return wrapper


@_style
def plot_trajectory_grid(
    trajectories: Sequence[h2_data.TrajectoryBands],
    y_label: str,
    title: str,
    output_path: pathlib.Path,
) -> pathlib.Path:
    """Draw one panel for each rock: the median line and the bands.

    Each panel has its own y range. A shared range hides the small Halite
    change next to the large Sandstone change.

    Args:
        trajectories: The bands of each rock, at most 8, in panel order.
            All rocks must have the same band percentiles.
        y_label: The y-axis label with its unit.
        title: The figure title.
        output_path: The PNG file to write.

    Returns:
        The path of the PNG file.

    Raises:
        ValueError: If there are more rocks than panels, no rock, more bands
            than band colors, or band percentiles that differ by rock.
    """
    _check_trajectories(trajectories)
    figure = matplotlib.figure.Figure(
        figsize=_GRID_FIGSIZE, layout="constrained"
    )
    axes = figure.subplots(*_GRID_SHAPE, sharex=True)
    for panel, trajectory in zip(axes.flat, trajectories, strict=False):
        _draw_bands(panel, trajectory)
    for panel in axes.flat[len(trajectories) :]:
        panel.set_visible(False)
    for panel in axes[-1]:
        panel.set_xlabel("Time (days)")
    for panel in axes[:, 0]:
        panel.set_ylabel(y_label)
    figure.legend(
        handles=_band_legend(trajectories[0].band_percentiles),
        loc="outside lower center",
        ncols=len(trajectories[0].band_percentiles) + 1,
    )
    figure.suptitle(title, x=0.01, ha="left", fontsize=_BASE_FONT + 2)
    return _save(figure, output_path)


@_style
def plot_loss_boxes(
    absolute_boxes: Sequence[dict[str, object]],
    relative_boxes: Sequence[dict[str, object]],
    title: str,
    output_path: pathlib.Path,
) -> pathlib.Path:
    """Draw the absolute and the relative H2 loss as box plots per rock.

    Each row is one rock. Both x axes are logarithmic, because the losses
    span several powers of ten.

    Args:
        absolute_boxes: h2_data.box_stats dicts of the loss in mol, in row
            order from top to bottom. All values must be positive.
        relative_boxes: The same for the loss in percent.
        title: The figure title.
        output_path: The PNG file to write.

    Returns:
        The path of the PNG file.

    Raises:
        ValueError: If the two lists differ in length or are empty, or a
            whisker end is not positive (a log axis cannot show it).
    """
    if not absolute_boxes or len(absolute_boxes) != len(relative_boxes):
        raise ValueError("Need the same, non-zero number of boxes per panel.")
    for box in (*absolute_boxes, *relative_boxes):
        if float(box["whislo"]) <= 0:
            raise ValueError(
                f"Box {box['label']!r} has a value <= 0. A log axis cannot "
                "show it."
            )
    figure = matplotlib.figure.Figure(
        figsize=_BOX_FIGSIZE, layout="constrained"
    )
    left, right = figure.subplots(1, 2, sharey=True)
    _draw_boxes(left, absolute_boxes, "Absolute H2 loss (mol), log scale")
    _draw_boxes(right, relative_boxes, "Relative H2 loss (%), log scale")
    left.invert_yaxis()
    figure.suptitle(title, x=0.01, ha="left", fontsize=_BASE_FONT + 2)
    return _save(figure, output_path)


def _check_trajectories(
    trajectories: Sequence[h2_data.TrajectoryBands],
) -> None:
    """Raise ValueError if the trajectories do not fit the grid figure."""
    n_panels = _GRID_SHAPE[0] * _GRID_SHAPE[1]
    if not 0 < len(trajectories) <= n_panels:
        raise ValueError(
            f"Need 1 to {n_panels} rocks, got {len(trajectories)}."
        )
    percentiles = {trajectory.band_percentiles for trajectory in trajectories}
    if len(percentiles) != 1:
        raise ValueError("All rocks must have the same band percentiles.")
    n_bands = len(trajectories[0].band_percentiles)
    if n_bands > len(_BAND_ALPHAS):
        raise ValueError(
            f"Need at most {len(_BAND_ALPHAS)} bands, got {n_bands}."
        )


def _draw_bands(
    axes: matplotlib.axes.Axes, trajectory: h2_data.TrajectoryBands
) -> None:
    """Draw the bands of one rock, outer band first, then the median."""
    alphas = _BAND_ALPHAS[: len(trajectory.bands)]
    for (low, high), alpha in zip(trajectory.bands, alphas, strict=True):
        axes.fill_between(
            trajectory.time_days, low, high, color=_SERIES, alpha=alpha, lw=0
        )
    axes.plot(
        trajectory.time_days, trajectory.median, color=_SERIES, lw=_LINE_WIDTH
    )
    axes.set_title(
        f"{trajectory.rock.replace('_', ' ')}  (n = {trajectory.n_runs:,})"
    )
    _style_axes(axes, "both")


def _band_legend(
    band_percentiles: Sequence[tuple[float, float]],
) -> list[matplotlib.artist.Artist]:
    """Return the legend handles: the median line and one patch per band."""
    handles = [
        matplotlib.lines.Line2D(
            [], [], color=_SERIES, lw=_LINE_WIDTH, label="Median of the runs"
        )
    ]
    alphas = _BAND_ALPHAS[: len(band_percentiles)]
    for (low, high), alpha in zip(band_percentiles, alphas, strict=True):
        handles.append(
            matplotlib.patches.Patch(
                color=_SERIES,
                alpha=alpha,
                label=f"{low:g}th to {high:g}th percentile of the runs",
            )
        )
    return handles


def _draw_boxes(
    axes: matplotlib.axes.Axes, boxes: Sequence[dict[str, object]], label: str
) -> None:
    """Draw horizontal boxes and write the median value next to each box."""
    positions = np.arange(len(boxes))
    axes.bxp(
        [
            {**box, "label": str(box["label"]).replace("_", " ")}
            for box in boxes
        ],
        positions=positions,
        orientation="horizontal",
        widths=_BOX_WIDTH,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": _SERIES, "alpha": _BOX_ALPHA, "lw": 0},
        medianprops={"color": _SERIES, "lw": _LINE_WIDTH},
        whiskerprops={"color": _INK_MUTED, "lw": _HAIRLINE * 2},
        capprops={"color": _INK_MUTED, "lw": _HAIRLINE * 2},
    )
    for position, box in zip(positions, boxes, strict=True):
        axes.text(
            float(box["whishi"]) * _LABEL_GAP,
            position,
            f"median {float(box['med']):.3g}",
            va="center",
            fontsize=_SMALL_FONT,
            color=_INK_SECONDARY,
        )
    axes.set_xscale("log")
    # Leave room on the right for the median labels.
    axes.set_xlim(right=max(float(box["whishi"]) for box in boxes) * _ROOM)
    axes.set_xlabel(label)
    _style_axes(axes, "x")


def _style_axes(axes: matplotlib.axes.Axes, grid_axis: str) -> None:
    """Draw a hairline grid behind the data and hide the tick marks."""
    axes.grid(axis=grid_axis, color=_GRIDLINE, linewidth=_HAIRLINE)
    axes.set_axisbelow(True)
    axes.tick_params(length=0)


def _save(
    figure: matplotlib.figure.Figure, output_path: pathlib.Path
) -> pathlib.Path:
    """Write the figure on an Agg canvas as a PNG file and return its path."""
    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib.backends.backend_agg.FigureCanvasAgg(figure)
    figure.savefig(output_path, dpi=_DPI)
    return output_path
