"""Read one output feature of all runs from the RunTable cache.

Design pattern: Adapter. The figures need three arrays (rock names, time
axis, one feature). This module hides the RunTable cache format behind one
call.

Cross work stream import: this module imports the cache loader of
conditional_input_optimization. Reason: the cache format and its source
fingerprint are defined there. A second reader would copy that format and
could silently read a stale cache. The import is read-only. This module
never builds or changes the cache.
"""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np

from conditional_input_optimization.run_data import (
    rock_source,
    run_table_cache,
)


@dataclasses.dataclass(frozen=True, eq=False)
class FeatureRuns:
    """One output feature of all runs.

    Attributes:
        rock_order: The rock names in the order of the rock config.
        rocks: The rock name of each run, shape (N,).
        time_days: The time axis, shape (T,), days.
        values: The feature of each run, shape (N, T), in memory.

    Raises:
        ValueError: If the shapes do not agree, or a run has a rock that is
            not in rock_order.
    """

    rock_order: tuple[str, ...]
    rocks: np.ndarray
    time_days: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        """Check the shapes and the rock names."""
        expected = (self.rocks.shape[0], self.time_days.shape[0])
        if self.rocks.ndim != 1 or self.values.shape != expected:
            raise ValueError(
                f"values shape {self.values.shape}, expected {expected}."
            )
        unknown = set(np.unique(self.rocks).tolist()) - set(self.rock_order)
        if unknown:
            raise ValueError(f"Rocks not in rock_order: {sorted(unknown)}.")


def load_feature_runs(
    cache_dir: pathlib.Path,
    rock_config: pathlib.Path,
    repo_root: pathlib.Path,
    feature: str,
) -> FeatureRuns:
    """Load one output feature of all runs from the cache.

    The function checks the source fingerprint first. It does not rebuild a
    stale cache, because a rebuild reads about 110,000 text files.

    Complexity: one stat call for each source file, plus O(N * T) to read
    the feature. For H2 that is 55,122 x 301 float64 values, about 133 MB.

    Args:
        cache_dir: The RunTable cache folder.
        rock_config: The YAML file with the rock list.
        repo_root: The folder that the data_root of rock_config starts from.
        feature: The output feature name, for example "H2_g_mol".

    Returns:
        The feature of all runs.

    Raises:
        run_table_cache.CacheMismatchError: If the cache is absent or stale.
        KeyError: If the feature is not an output feature.
    """
    sources = rock_source.load_rock_sources(rock_config, repo_root)
    fingerprint = run_table_cache.source_fingerprint(sources)
    table = run_table_cache.load_run_table(cache_dir, fingerprint)
    # np.array reads the memory-mapped rows once into memory.
    values = np.array(table.output(feature))
    values.setflags(write=False)
    return FeatureRuns(
        rock_order=tuple(source.name for source in sources),
        rocks=table.rocks,
        time_days=table.time_days,
        values=values,
    )
