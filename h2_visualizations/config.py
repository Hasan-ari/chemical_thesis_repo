"""Read and check the settings of the H2 figures."""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Mapping
from typing import Any

import yaml

_PERCENT_MAX = 100.0


@dataclasses.dataclass(frozen=True)
class VisualizationConfig:
    """The settings of the H2 figures. See configs/h2_visualizations.yaml.

    Attributes:
        cache_dir: The RunTable cache folder.
        rock_config: The YAML file with the rock list.
        output_dir: The folder for the PNG and CSV files.
        feature: The output feature name, for example "H2_g_mol".
        start_days: The start time of the loss, in days.
        end_days: The end time of the loss, in days.
        min_start_mol: The smallest start value that gives a relative loss,
            in mol.
        band_percentiles: The (low, high) percentile pairs of the
            trajectory bands, outer band first.
        whisker_percentiles: The (low, high) percentiles of the box plot
            whiskers.

    Raises:
        ValueError: If a value is out of range.
    """

    cache_dir: pathlib.Path
    rock_config: pathlib.Path
    output_dir: pathlib.Path
    feature: str
    start_days: float
    end_days: float
    min_start_mol: float
    band_percentiles: tuple[tuple[float, float], ...]
    whisker_percentiles: tuple[float, float]

    def __post_init__(self) -> None:
        """Check the time window, the limit and the percentiles."""
        if not 0 <= self.start_days < self.end_days:
            raise ValueError(
                f"Need 0 <= start_days < end_days, got {self.start_days} "
                f"and {self.end_days}."
            )
        if self.min_start_mol <= 0:
            raise ValueError(
                f"min_start_mol must be positive, got {self.min_start_mol}."
            )
        if not self.band_percentiles:
            raise ValueError("band_percentiles must not be empty.")
        for pair in (*self.band_percentiles, self.whisker_percentiles):
            _check_percentile_pair(pair)


def load_config(
    config_path: pathlib.Path, repo_root: pathlib.Path
) -> VisualizationConfig:
    """Read the YAML config file.

    Args:
        config_path: The YAML file.
        repo_root: The folder that the relative paths start from.

    Returns:
        The checked config. The paths are absolute.

    Raises:
        ValueError: If the file is not a mapping, a key is missing, or a
            value is out of range.
    """
    raw = yaml.safe_load(pathlib.Path(config_path).read_text())
    if not isinstance(raw, Mapping):
        raise ValueError(f"{config_path} must contain a YAML mapping.")
    return VisualizationConfig(
        cache_dir=repo_root / _required(raw, "cache_dir"),
        rock_config=repo_root / _required(raw, "rock_config"),
        output_dir=repo_root / _required(raw, "output_dir"),
        feature=str(_required(raw, "feature")),
        start_days=float(_required(raw, "start_days")),
        end_days=float(_required(raw, "end_days")),
        min_start_mol=float(_required(raw, "min_start_mol")),
        band_percentiles=tuple(
            _to_pair(pair) for pair in _required(raw, "band_percentiles")
        ),
        whisker_percentiles=_to_pair(_required(raw, "whisker_percentiles")),
    )


def _required(raw: Mapping[str, Any], key: str) -> Any:
    """Return raw[key], or raise a clear error if the key is missing."""
    if key not in raw:
        raise ValueError(f"The config has no key {key!r}.")
    return raw[key]


def _to_pair(values: Any) -> tuple[float, float]:
    """Convert a two-item list to a (low, high) float tuple."""
    if len(values) != 2:  # noqa: PLR2004 - a pair has two items.
        raise ValueError(f"Expected a [low, high] pair, got {values!r}.")
    return float(values[0]), float(values[1])


def _check_percentile_pair(pair: tuple[float, float]) -> None:
    """Raise ValueError if the pair is not 0 <= low < high <= 100."""
    low, high = pair
    if not 0 <= low < high <= _PERCENT_MAX:
        raise ValueError(f"Need 0 <= low < high <= 100, got {pair}.")
