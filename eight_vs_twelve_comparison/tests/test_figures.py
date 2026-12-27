"""Check the comparison that readers receive."""

import csv
import dataclasses
import itertools
import json
import os
import pathlib
import unittest.mock
from typing import Any

import matplotlib.colors
import matplotlib.figure
import matplotlib.patches
import pytest
from PIL import Image

from eight_vs_twelve_comparison import comparison_data as data
from eight_vs_twelve_comparison import figures, make_figures

_PLOTS = (
    "1_schema_and_channel_budget.png",
    "2_mineral_vocabulary_matrix.png",
    "3_scalar_contract_and_units.png",
    "4_dataset_scale_and_balance.png",
)
_OUTPUTS = (*_PLOTS, "comparison_summary.json", "comparison_summary.csv")


def test_report(tmp_path: pathlib.Path) -> None:
    make_figures.make_all(tmp_path)
    assert {file.name for file in tmp_path.iterdir()} == set(_OUTPUTS)
    for name in _PLOTS:
        with Image.open(tmp_path / name) as image:
            assert image.format == "PNG"
            assert image.width >= 2000
            assert round(image.info["dpi"][0]) == 180
            assert any(image.convert("L").histogram()[:80])
    with (tmp_path / "comparison_summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert sum(int(row["v2_matched_runs"] or 0) for row in rows) == 55122
    assert [row["v2_input_units"] for row in rows].count("mg_L") == 3
    assert {row["v4_input_units"] for row in rows} == {"mol_kgw"}
    assert rows[6]["v2_matched_runs"] == "1346"
    assert rows[6]["matched_runs"] == "7885"
    assert rows[6]["v4_h2_default"] == "1.1843"
    assert rows[8]["v2_matched_runs"] == ""
    assert rows[8]["h2_source"] == "input_file_2.0"
    assert rows[8]["matched_runs_kind"] == "estimated_from_txt_count"
    report = json.loads((tmp_path / "comparison_summary.json").read_text())
    assert report["scalar_diff"]["added"] == ["HCO3", "SO4", "S(6)"]
    assert len(report["scalar_diff"]["kept"]) == 17
    assert len(report["scalar_diff"]["removed"]) == 6
    assert report["v4_total_kind"] == "estimated"
    _check_summary(report)


def _check_summary(report: dict[str, dict[str, int]]) -> None:
    assert report["v2"]["conditions"] == 57
    assert report["v4"]["conditions"] == 68
    assert report["v2"]["inputs"] == 58
    assert report["v4"]["inputs"] == 69
    assert report["v2"]["outputs"] == report["v4"]["outputs"] == 26
    assert report["v4"]["log1p"] == 19
    assert report["v4"]["minerals"] == 24
    assert report["totals"]["v4_confirmed"] == 46688
    assert report["totals"]["v4_estimated"] == 39132
    assert report["totals"]["v4_matched"] == 85820
    assert report["totals"]["compressed_bytes"] == 4476994582
    assert report["totals"]["uncompressed_bytes"] == 17558625798


def _labels(figure: matplotlib.figure.Figure) -> list[str]:
    """Check T text boxes in O(T²) time and O(T) space."""
    figure.canvas.draw()
    labels = figure.axes[0].texts
    boxes = [label.get_window_extent() for label in labels]
    for first, second in itertools.combinations(boxes, 2):
        assert not first.overlaps(second)
    return [label.get_text() for label in labels]


def test_model_channels() -> None:
    labels = _labels(figures._schema(data.load_comparison()))
    assert {
        "Model inputs and outputs",
        "58 inputs",
        "69 inputs",
        "Kept (17)",
        "Removed in v4 (6)",
        "Added in v4 (3)",
    }.issubset(labels)


def test_mineral_tiles() -> None:
    figure = figures._minerals(data.load_comparison())
    labels = _labels(figure)
    assert "Mineral coverage by rock" in labels
    assert "Sampled minerals" in labels
    ax = figure.axes[0]
    texts = {t.get_text(): t for t in ax.texts}
    title = texts["Sampled minerals"].get_window_extent()
    assert title.x1 <= ax.transData.transform((figures._RIGHT, 0))[0]
    y = texts["Beypazari"].get_position()[1]
    for name, expected in (("ILLITE", "#206bc4"), ("NORTHUPITE", "#00796d")):
        x = texts[name].get_position()[0]
        colors = [
            matplotlib.colors.to_hex(tile.get_facecolor())
            for tile in ax.patches
            if isinstance(tile, matplotlib.patches.Rectangle)
            and tile.get_bbox().contains(x, y)
        ]
        assert colors == [expected]


def test_scalar_defaults() -> None:
    report = data.load_comparison()
    labels = _labels(figures._scalars(report))
    assert "Scalar coverage and solution units" in labels
    assert "YAML default (H₂ = 1.1843)" in labels
    first, second, *other = report.rocks
    changed = dataclasses.replace(
        second, v4_h2_default=1.9, h2_source="yaml_default_1.9"
    )
    mixed = data.Comparison((first, changed, *other))
    labels = _labels(figures._scalars(mixed))
    assert "YAML default (H₂)" in labels
    assert "YAML default (H₂ = 1.1843)" not in labels
    assert "YAML  1.9" in labels


def test_estimated_runs() -> None:
    figure = figures._scale(data.load_comparison())
    labels = _labels(figure)
    assert "Dataset balance and archive size" in labels
    assert sum(text.endswith(" est.") for text in labels) == 4
    patches = figure.axes[0].patches
    assert sum(patch.get_hatch() == "////" for patch in patches) == 5


def test_confirmed_runs(
    tmp_path: pathlib.Path, manifest: dict[str, Any]
) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    figure = figures._scale(data.load_comparison(path))
    labels = _labels(figure)
    assert "v4 field rocks (confirmed)" in labels
    assert "9,979" in labels
    assert not any("est." in text for text in labels)
    assert not any(patch.get_hatch() for patch in figure.axes[0].patches)


def test_scale_without_mica() -> None:
    rows = tuple(
        dataclasses.replace(row, rock="Other")
        if row.rock == "Mica_schist"
        else row
        for row in data.load_comparison().rocks
    )
    labels = _labels(figures._scale(data.Comparison(rows)))
    assert "Each pair uses the same rock and the same scale." in labels


@pytest.mark.parametrize("name", _OUTPUTS)
def test_manifest_collision(
    tmp_path: pathlib.Path, manifest: dict[str, Any], name: str
) -> None:
    target = tmp_path / name
    original = json.dumps(manifest).encode()
    target.write_bytes(original)
    alias = tmp_path / "manifest.json"
    alias.symlink_to(target)
    with pytest.raises(ValueError):
        make_figures.make_all(tmp_path, alias)
    assert target.read_bytes() == original
    assert set(tmp_path.iterdir()) == {target, alias}


def test_manifest_hardlink_collision(
    tmp_path: pathlib.Path, manifest: dict[str, Any]
) -> None:
    target = tmp_path / "comparison_summary.json"
    original = json.dumps(manifest).encode()
    target.write_bytes(original)
    alias = tmp_path / "manifest.json"
    alias.hardlink_to(target)
    with pytest.raises(ValueError):
        make_figures.make_all(tmp_path, alias)
    assert target.read_bytes() == original
    assert set(tmp_path.iterdir()) == {target, alias}


def test_manifest_case_variant_collision(
    tmp_path: pathlib.Path, manifest: dict[str, Any]
) -> None:
    target = tmp_path / "Comparison_Summary.JSON"
    original = json.dumps(manifest).encode()
    target.write_bytes(original)
    lower = tmp_path / "comparison_summary.json"
    if not lower.exists() or not target.samefile(lower):
        pytest.skip("Case-sensitive file system")
    with pytest.raises(ValueError):
        make_figures.make_all(tmp_path, target)
    assert target.read_bytes() == original
    assert set(tmp_path.iterdir()) == {target}


@pytest.mark.parametrize("failure", ["csv", "readonly", "replace"])
def test_failed_report_keeps_previous_files(
    tmp_path: pathlib.Path, manifest: dict[str, Any], failure: str
) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    output = tmp_path / "report"
    make_figures.make_all(output)
    previous = {file.name: file.read_bytes() for file in output.iterdir()}
    replace = os.replace

    def fail_csv_replace(source: pathlib.Path, target: pathlib.Path) -> None:
        if target == output / "comparison_summary.csv":
            raise OSError("Cannot replace the CSV file.")
        replace(source, target)

    if failure == "csv":
        with (
            unittest.mock.patch.object(
                csv.DictWriter, "writerow", side_effect=OSError
            ),
            pytest.raises(OSError),
        ):
            make_figures.make_all(output, path)
    elif failure == "readonly":
        (output / "comparison_summary.csv").chmod(0o444)
        with pytest.raises(OSError):
            make_figures.make_all(output, path)
    else:
        with (
            unittest.mock.patch.object(os, "replace", fail_csv_replace),
            pytest.raises(OSError),
        ):
            make_figures.make_all(output, path)
    assert {
        file.name: file.read_bytes() for file in output.iterdir()
    } == previous
