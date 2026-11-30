"""Tests of the cache adapter and of the make_figures command line.

Cross work stream import: the tests build a small real cache with the
builder and the synthetic run writer of conditional_input_optimization.
Reason: the adapter must read that exact format.
"""

import concurrent.futures

import numpy as np
import pytest

from conditional_input_optimization.run_data import (
    rock_source,
    run_table,
    run_table_cache,
)
from conditional_input_optimization.tests import synthetic_runs
from h2_visualizations import cache_source, make_figures

ROCKS = ("Halite", "Calcite")
# H2 is 0 at t=0, then it drops, as in the real runs.
H2_SHAPE = (0.0, 2.0, 1.5)


def _write_run(folder, run_id):
    scale = float(run_id)
    synthetic_runs.write_input(
        folder, run_id, synthetic_runs.required_input_values()
    )
    columns = synthetic_runs.output_columns(len(H2_SHAPE), scale)
    columns["H2_g_mol"] = [value * scale for value in H2_SHAPE]
    synthetic_runs.write_output(folder, run_id, columns)


def _write_rocks(tmp_path):
    for rock in ROCKS:
        for run_id in ("1", "2"):
            _write_run(tmp_path / "data" / rock, run_id)
    config_path = tmp_path / "rocks.yaml"
    lines = ["data_root: data", "rocks:"]
    for rock in ROCKS:
        lines += [f"  - name: {rock}", "    input_units: mol_kgw"]
    config_path.write_text("\n".join(lines) + "\n")
    return config_path


def _build_cache(config_path, tmp_path):
    sources = rock_source.load_rock_sources(config_path, tmp_path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        table = run_table.build_run_table(sources, executor)
    cache_dir = tmp_path / "cache"
    run_table_cache.save_run_table(
        table, cache_dir, run_table_cache.source_fingerprint(sources)
    )
    return cache_dir, table


def test_loads_the_feature_in_rock_config_order(tmp_path):
    config_path = _write_rocks(tmp_path)
    cache_dir, table = _build_cache(config_path, tmp_path)
    runs = cache_source.load_feature_runs(
        cache_dir, config_path, tmp_path, "H2_g_mol"
    )
    assert runs.rock_order == ROCKS
    assert runs.values.shape == (4, len(table.time_days))
    np.testing.assert_array_equal(runs.values, table.output("H2_g_mol"))
    assert not isinstance(runs.values, np.memmap)


def test_raises_for_an_absent_cache(tmp_path):
    config_path = _write_rocks(tmp_path)
    with pytest.raises(run_table_cache.CacheMismatchError):
        cache_source.load_feature_runs(
            tmp_path / "no_cache", config_path, tmp_path, "H2_g_mol"
        )


def test_raises_for_a_stale_cache_and_does_not_rebuild(tmp_path):
    config_path = _write_rocks(tmp_path)
    cache_dir, _ = _build_cache(config_path, tmp_path)
    synthetic_runs.write_run(tmp_path / "data" / "Halite", "3", scale=3.0)
    manifest_before = (cache_dir / "manifest.json").read_text()
    with pytest.raises(run_table_cache.CacheMismatchError):
        cache_source.load_feature_runs(
            cache_dir, config_path, tmp_path, "H2_g_mol"
        )
    assert (cache_dir / "manifest.json").read_text() == manifest_before


def test_raises_for_an_unknown_feature(tmp_path):
    config_path = _write_rocks(tmp_path)
    cache_dir, _ = _build_cache(config_path, tmp_path)
    with pytest.raises(KeyError, match="NOT_A_FEATURE"):
        cache_source.load_feature_runs(
            cache_dir, config_path, tmp_path, "NOT_A_FEATURE"
        )


def test_loaded_values_are_read_only(tmp_path):
    config_path = _write_rocks(tmp_path)
    cache_dir, _ = _build_cache(config_path, tmp_path)
    runs = cache_source.load_feature_runs(
        cache_dir, config_path, tmp_path, "H2_g_mol"
    )
    with pytest.raises(ValueError, match="read-only"):
        runs.values[0, 0] = 1.0


def test_feature_runs_rejects_a_shape_mismatch():
    with pytest.raises(ValueError, match="values shape"):
        cache_source.FeatureRuns(
            ("A",), np.array(["A"]), np.zeros(3), np.zeros((1, 2))
        )


def test_feature_runs_rejects_an_unknown_rock():
    with pytest.raises(ValueError, match=r"\['B'\]"):
        cache_source.FeatureRuns(
            ("A",), np.array(["B"]), np.zeros(2), np.zeros((1, 2))
        )


def test_main_writes_all_files_from_the_cache(tmp_path, capsys):
    config_path = _write_rocks(tmp_path)
    _build_cache(config_path, tmp_path)
    settings = tmp_path / "h2.yaml"
    settings.write_text(
        "cache_dir: cache\n"
        "rock_config: rocks.yaml\n"
        "output_dir: out\n"
        "feature: H2_g_mol\n"
        "start_days: 0.6\n"
        "end_days: 1.2\n"
        "min_start_mol: 1.0e-6\n"
        "band_percentiles: [[10, 90]]\n"
        "whisker_percentiles: [5, 95]\n"
    )
    make_figures.main(["--config", "h2.yaml", "--repo-root", str(tmp_path)])
    written = sorted(path.name for path in (tmp_path / "out").iterdir())
    assert written == [
        "1_h2_relative_change_by_rock.png",
        "2_h2_amount_by_rock.png",
        "3_h2_loss_by_rock.png",
        "h2_loss_summary.csv",
    ]
    assert capsys.readouterr().out.count("Wrote ") == len(written)
