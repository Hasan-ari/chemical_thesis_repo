"""Tests of the config reader."""

import pathlib

import pytest

from h2_visualizations import config

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
REAL_CONFIG = REPO_ROOT / "h2_visualizations/configs/h2_visualizations.yaml"

VALID = {
    "cache_dir": pathlib.Path("cache"),
    "rock_config": pathlib.Path("rocks.yaml"),
    "output_dir": pathlib.Path("out"),
    "feature": "H2_g_mol",
    "start_days": 0.6,
    "end_days": 180.0,
    "min_start_mol": 1e-6,
    "band_percentiles": ((10.0, 90.0),),
    "whisker_percentiles": (5.0, 95.0),
}


def test_the_real_config_loads_with_absolute_paths():
    settings = config.load_config(REAL_CONFIG, REPO_ROOT)
    assert settings.start_days == 0.6
    assert settings.min_start_mol == 1e-6
    assert settings.band_percentiles == ((10.0, 90.0), (25.0, 75.0))
    assert settings.cache_dir.is_absolute()


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("start_days", 180.0, "start_days < end_days"),
        ("start_days", -1.0, "start_days < end_days"),
        ("min_start_mol", 0.0, "positive"),
        ("band_percentiles", (), "must not be empty"),
        ("band_percentiles", ((90.0, 10.0),), "low < high"),
        ("whisker_percentiles", (5.0, 101.0), "low < high"),
    ],
)
def test_config_rejects_bad_values(key, value, message):
    with pytest.raises(ValueError, match=message):
        config.VisualizationConfig(**{**VALID, key: value})


def test_load_config_rejects_a_missing_key(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("cache_dir: x\n")
    with pytest.raises(ValueError, match="rock_config"):
        config.load_config(path, tmp_path)


def test_load_config_rejects_a_non_mapping(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("- a\n- b\n")
    with pytest.raises(ValueError, match="mapping"):
        config.load_config(path, tmp_path)


def test_load_config_rejects_a_bad_pair(tmp_path):
    text = REAL_CONFIG.read_text().replace(
        "whisker_percentiles: [5, 95]", "whisker_percentiles: [5]"
    )
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="pair"):
        config.load_config(path, tmp_path)
