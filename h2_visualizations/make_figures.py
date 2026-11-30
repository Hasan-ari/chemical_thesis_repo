"""Make the H2 trajectory and H2 loss figures of the eight rocks.

Run from the repository root:

    env312/bin/python -m h2_visualizations.make_figures

The script writes three PNG files and one CSV file to the output_dir of the
config.
"""

from __future__ import annotations

import argparse
import pathlib
from collections.abc import Sequence

import numpy as np

from h2_visualizations import cache_source, config, h2_data, h2_figures

_DEFAULT_CONFIG = pathlib.Path(
    "h2_visualizations/configs/h2_visualizations.yaml"
)
_RELATIVE_FILE = "1_h2_relative_change_by_rock.png"
_AMOUNT_FILE = "2_h2_amount_by_rock.png"
_LOSS_FILE = "3_h2_loss_by_rock.png"
_SUMMARY_FILE = "h2_loss_summary.csv"


def make_all(
    settings: config.VisualizationConfig, runs: cache_source.FeatureRuns
) -> list[pathlib.Path]:
    """Compute the losses and the bands, and write all output files.

    Design pattern: Facade. One call runs the whole pipeline.

    Complexity: O(R * N * T) time for R band percentiles, N runs and T time
    steps. O(N * T) extra memory for the relative change of one rock.

    Args:
        settings: The checked config.
        runs: The H2 values of all runs.

    Returns:
        The paths of the written files.
    """
    start = h2_data.time_index(runs.time_days, settings.start_days)
    end = h2_data.time_index(runs.time_days, settings.end_days)
    losses = h2_data.compute_run_losses(
        runs.values, start, end, settings.min_start_mol
    )
    out = settings.output_dir
    out.mkdir(parents=True, exist_ok=True)
    summary = h2_data.summarize_losses(runs.rocks, runs.rock_order, losses)
    summary.to_csv(out / _SUMMARY_FILE, index=False)
    relative, amount = _rock_bands(settings, runs, losses.valid, start)
    window = f"{settings.start_days:g} to {settings.end_days:g} days"
    return [
        h2_figures.plot_trajectory_grid(
            relative,
            "H2 change from the start (%)",
            f"H2 change from t = {settings.start_days:g} days, per rock. "
            "Each panel has its own y range.",
            out / _RELATIVE_FILE,
        ),
        h2_figures.plot_trajectory_grid(
            amount,
            "H2 gas (mol)",
            "H2 gas amount, per rock. Each panel has its own y range.",
            out / _AMOUNT_FILE,
        ),
        _plot_losses(settings, runs, losses, window, out / _LOSS_FILE),
        out / _SUMMARY_FILE,
    ]


def _rock_bands(
    settings: config.VisualizationConfig,
    runs: cache_source.FeatureRuns,
    valid: np.ndarray,
    start: int,
) -> tuple[list[h2_data.TrajectoryBands], list[h2_data.TrajectoryBands]]:
    """Return the relative change bands and the amount bands of each rock.

    Only the valid runs are used. The time axis starts at the start step,
    because H2 is 0 at t=0 in all runs.
    """
    time_days = runs.time_days[start:]
    relative, amount = [], []
    for rock in runs.rock_order:
        rows = runs.values[(runs.rocks == rock) & valid]
        relative.append(
            h2_data.trajectory_bands(
                h2_data.relative_change_percent(rows, start),
                time_days,
                rock,
                settings.band_percentiles,
            )
        )
        amount.append(
            h2_data.trajectory_bands(
                rows[:, start:], time_days, rock, settings.band_percentiles
            )
        )
    return relative, amount


def _plot_losses(
    settings: config.VisualizationConfig,
    runs: cache_source.FeatureRuns,
    losses: h2_data.RunLosses,
    window: str,
    output_path: pathlib.Path,
) -> pathlib.Path:
    """Draw the loss box plots of the valid runs of each rock."""
    absolute, relative = [], []
    for rock in runs.rock_order:
        rows = (runs.rocks == rock) & losses.valid
        whiskers = settings.whisker_percentiles
        absolute.append(
            h2_data.box_stats(losses.absolute_mol[rows], whiskers, rock)
        )
        relative.append(
            h2_data.box_stats(losses.relative_percent[rows], whiskers, rock)
        )
    low, high = settings.whisker_percentiles
    return h2_figures.plot_loss_boxes(
        absolute,
        relative,
        f"H2 loss from {window}. Box: 25th to 75th percentile. "
        f"Whiskers: {low:g}th to {high:g}th percentile.",
        output_path,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Read the config and the cache, then write the figures.

    Args:
        argv: The command line arguments. None uses sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=pathlib.Path, default=_DEFAULT_CONFIG)
    parser.add_argument(
        "--repo-root", type=pathlib.Path, default=pathlib.Path()
    )
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    settings = config.load_config(root / args.config, root)
    runs = cache_source.load_feature_runs(
        settings.cache_dir, settings.rock_config, root, settings.feature
    )
    for path in make_all(settings, runs):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
