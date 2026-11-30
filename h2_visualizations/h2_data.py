"""Compute the H2 loss and the H2 trajectory bands from run arrays.

The functions are pure. They take NumPy arrays and return new values, so the
tests use small synthetic arrays. Only make_figures.py reads the cache.

Shapes: N runs, T time steps. One row of h2 is one run.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import pandas as pd

_MEDIAN = 50.0
_QUARTILES = (25.0, 75.0)
_PERCENT = 100.0


@dataclasses.dataclass(frozen=True, eq=False)
class RunLosses:
    """The H2 loss of each run between two time steps.

    Attributes:
        start_mol: H2 at the start time step, shape (N,), mol.
        end_mol: H2 at the end time step, shape (N,), mol.
        absolute_mol: start_mol - end_mol, shape (N,), mol.
        relative_percent: absolute_mol / start_mol * 100, shape (N,).
            NaN for a run that is not valid.
        valid: True if start_mol >= the minimum start, shape (N,).

    Raises:
        ValueError: If the arrays do not have the same shape (N,).
    """

    start_mol: np.ndarray
    end_mol: np.ndarray
    absolute_mol: np.ndarray
    relative_percent: np.ndarray
    valid: np.ndarray

    def __post_init__(self) -> None:
        """Check that all arrays are one-dimensional with the same length."""
        shape = self.start_mol.shape
        for field in dataclasses.fields(self):
            array = getattr(self, field.name)
            if array.ndim != 1 or array.shape != shape:
                raise ValueError(
                    f"RunLosses.{field.name} shape {array.shape}, "
                    f"expected {shape} with one dimension."
                )


@dataclasses.dataclass(frozen=True, eq=False)
class TrajectoryBands:
    """The median and the percentile bands of many runs of one rock.

    Attributes:
        rock: The rock name.
        n_runs: The number of runs in the bands.
        time_days: The time axis, shape (T,), days.
        median: The median over the runs, shape (T,).
        bands: One (low, high) pair of arrays for each band, each shape
            (T,), outer band first.
        band_percentiles: The (low, high) percentiles of each band.

    Raises:
        ValueError: If a curve does not have the shape of time_days, or the
            number of bands and percentile pairs differ.
    """

    rock: str
    n_runs: int
    time_days: np.ndarray
    median: np.ndarray
    bands: tuple[tuple[np.ndarray, np.ndarray], ...]
    band_percentiles: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        """Check that all curves match the time axis."""
        if len(self.bands) != len(self.band_percentiles):
            raise ValueError(
                f"{len(self.bands)} bands, but "
                f"{len(self.band_percentiles)} percentile pairs."
            )
        curves = [self.median, *(c for pair in self.bands for c in pair)]
        if any(curve.shape != self.time_days.shape for curve in curves):
            raise ValueError(
                f"Every curve must have the shape {self.time_days.shape}."
            )


def time_index(time_days: np.ndarray, day: float) -> int:
    """Return the index of the time step at a given day.

    Args:
        time_days: The time axis, shape (T,), days.
        day: The time to find, days.

    Returns:
        The index i with time_days[i] close to day.

    Raises:
        ValueError: If no time step is close to day.
    """
    matches = np.flatnonzero(np.isclose(time_days, day))
    if matches.size == 0:
        raise ValueError(f"No time step at {day} days in the time axis.")
    return int(matches[0])


def compute_run_losses(
    h2: np.ndarray, start_index: int, end_index: int, min_start_mol: float
) -> RunLosses:
    """Compute the absolute and the relative H2 loss of each run.

    Complexity: O(N) time and memory. The whole operation is vectorized.

    Args:
        h2: H2 of each run, shape (N, T), mol.
        start_index: The time step of the start value.
        end_index: The time step of the end value. It is after the start.
        min_start_mol: A run with a smaller start has no relative loss.

    Returns:
        The losses of all N runs.

    Raises:
        ValueError: If h2 is not 2D or the indices are not in order.
    """
    if h2.ndim != 2:  # noqa: PLR2004 - runs x time steps.
        raise ValueError(f"h2 must have shape (N, T), got {h2.shape}.")
    if not 0 <= start_index < end_index < h2.shape[1]:
        raise ValueError(
            f"Need 0 <= start_index < end_index < {h2.shape[1]}, got "
            f"{start_index} and {end_index}."
        )
    start = np.array(h2[:, start_index])
    end = np.array(h2[:, end_index])
    absolute = start - end
    valid = start >= min_start_mol
    # The divisor 1.0 only avoids a division by zero. Those rows become NaN.
    divisor = np.where(valid, start, 1.0)
    relative = np.where(valid, absolute / divisor * _PERCENT, np.nan)
    return RunLosses(start, end, absolute, relative, valid)


def relative_change_percent(h2: np.ndarray, start_index: int) -> np.ndarray:
    """Return the H2 change of each run from its start value, in percent.

    The value at the start step is 0. A value of -1 means that 1 % of the
    start H2 went away.

    Complexity: O(N * T) time and memory.

    Args:
        h2: H2 of each run, shape (N, T), mol. Every start value must be
            positive. Select the valid runs first.
        start_index: The time step of the start value.

    Returns:
        The change from the start, shape (N, T - start_index), percent.

    Raises:
        ValueError: If a start value is not positive.
    """
    start = h2[:, start_index : start_index + 1]
    if np.any(start <= 0):
        raise ValueError("All start values must be positive.")
    return (h2[:, start_index:] / start - 1.0) * _PERCENT


def trajectory_bands(
    values: np.ndarray,
    time_days: np.ndarray,
    rock: str,
    band_percentiles: Sequence[tuple[float, float]],
) -> TrajectoryBands:
    """Compute the median and the percentile bands over the runs.

    Complexity: O(P * N * T) time for P percentiles, because numpy.percentile
    uses a partial sort. O(N * T) memory for the working copy.

    Args:
        values: One row for each run, shape (N, T).
        time_days: The time axis, shape (T,), days.
        rock: The rock name.
        band_percentiles: The (low, high) pairs, outer band first.

    Returns:
        The bands of the rock.

    Raises:
        ValueError: If values is empty or the shapes do not agree.
    """
    if values.shape[0] == 0:
        raise ValueError(f"Rock {rock!r} has no run to summarize.")
    if values.shape[1] != time_days.shape[0]:
        raise ValueError(
            f"values has {values.shape[1]} time steps, time_days has "
            f"{time_days.shape[0]}."
        )
    flat = [_MEDIAN, *(p for pair in band_percentiles for p in pair)]
    curves = np.percentile(values, flat, axis=0)
    bands = tuple(
        (curves[1 + 2 * i], curves[2 + 2 * i])
        for i in range(len(band_percentiles))
    )
    return TrajectoryBands(
        rock=rock,
        n_runs=values.shape[0],
        time_days=time_days,
        median=curves[0],
        bands=bands,
        band_percentiles=tuple(tuple(pair) for pair in band_percentiles),
    )


def box_stats(
    values: np.ndarray, whisker_percentiles: tuple[float, float], label: str
) -> dict[str, object]:
    """Return the box plot statistics in the matplotlib Axes.bxp format.

    The whiskers end at percentiles, not at 1.5 times the IQR. No flier is
    drawn, because a rock has thousands of runs.

    Complexity: O(N) time and memory for the five percentiles (partial
    sort).

    Args:
        values: One value for each run, shape (N,). NaN values are ignored.
        whisker_percentiles: The (low, high) percentiles of the whisker ends.
        label: The name of the box.

    Returns:
        A dict with the keys med, q1, q3, whislo, whishi, fliers and label.

    Raises:
        ValueError: If no value is finite.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError(f"Box {label!r} has no finite value.")
    whisker_low, whisker_high = whisker_percentiles
    quartile_low, quartile_high = _QUARTILES
    low, q1, med, q3, high = np.percentile(
        finite,
        [whisker_low, quartile_low, _MEDIAN, quartile_high, whisker_high],
    )
    return {
        "med": med,
        "q1": q1,
        "q3": q3,
        "whislo": low,
        "whishi": high,
        "fliers": np.empty(0),
        "label": label,
    }


def summarize_losses(
    rocks: np.ndarray, rock_order: Sequence[str], losses: RunLosses
) -> pd.DataFrame:
    """Return one row of loss statistics for each rock.

    Only the valid runs go into the medians and the quartiles.

    Complexity: O(N log N) time in the worst case, because the pandas
    groupby quantiles sort the values in each group. O(N) memory.

    Args:
        rocks: The rock name of each run, shape (N,).
        rock_order: The rocks in the row order of the result.
        losses: The losses of the same N runs.

    Returns:
        A DataFrame with the columns rock, n_runs, n_valid,
        median_start_mol, median_absolute_loss_mol,
        q25_absolute_loss_mol, q75_absolute_loss_mol,
        median_relative_loss_percent, q25_relative_loss_percent and
        q75_relative_loss_percent.

    Raises:
        ValueError: If the lengths differ or a rock has no valid run.
    """
    if rocks.shape != losses.start_mol.shape:
        raise ValueError("rocks and losses must have the same length.")
    frame = pd.DataFrame(
        {
            "rock": rocks,
            "start": losses.start_mol,
            "absolute": losses.absolute_mol,
            "relative": losses.relative_percent,
        }
    )
    n_runs = frame.groupby("rock").size()
    grouped = frame[losses.valid].groupby("rock")
    missing = set(rock_order) - set(grouped.groups)
    if missing:
        raise ValueError(f"No valid run for the rocks {sorted(missing)}.")
    low, high = (q / _PERCENT for q in _QUARTILES)
    summary = pd.DataFrame(
        {
            "n_runs": n_runs,
            "n_valid": grouped.size(),
            "median_start_mol": grouped["start"].median(),
            "median_absolute_loss_mol": grouped["absolute"].median(),
            "q25_absolute_loss_mol": grouped["absolute"].quantile(low),
            "q75_absolute_loss_mol": grouped["absolute"].quantile(high),
            "median_relative_loss_percent": grouped["relative"].median(),
            "q25_relative_loss_percent": grouped["relative"].quantile(low),
            "q75_relative_loss_percent": grouped["relative"].quantile(high),
        }
    )
    return summary.loc[list(rock_order)].rename_axis("rock").reset_index()
