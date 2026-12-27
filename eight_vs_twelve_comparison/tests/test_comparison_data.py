"""Check the source contracts and the archive count rules."""

import csv
import dataclasses
import json
import pathlib
from typing import Any

import pytest
import yaml

from eight_vs_twelve_comparison import comparison_data as data


@pytest.fixture
def rock() -> data.Rock:
    return data.Rock(
        rock="Example",
        group="shared_v2_v4",
        v2_matched_runs=1,
        v2_input_units="mg_L",
        v4_input_units="mol_kgw",
        v4_h2_default=1.1843,
        matched_runs=3,
        matched_runs_kind="confirmed",
        failed_runs=0,
        compressed_bytes=100,
        uncompressed_bytes=150,
        minerals=("HALITE",),
        file_scalars=(
            "TEMPERATURE",
            "GAS_VOLUME",
            "WATER_VOLUME",
            "CH4",
            "CO2",
            "N2",
            "H2S",
        ),
        h2_source="yaml_default_1.1843",
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"minerals": ("UNKNOWN",)},
        {"minerals": ("HALITE", "HALITE")},
        {"minerals": ()},
        {"file_scalars": ("S6",)},
        {"file_scalars": ("N2",)},
        {"matched_runs": -1},
        {"failed_runs": -1},
        {"v2_matched_runs": -1},
        {"compressed_bytes": -1},
        {"uncompressed_bytes": -1},
        {"matched_runs": 0},
        {"v2_matched_runs": 0},
        {"compressed_bytes": 0},
        {"uncompressed_bytes": 0},
        {"v4_h2_default": float("nan"), "h2_source": "yaml_default_nan"},
        {"v4_h2_default": float("inf"), "h2_source": "yaml_default_inf"},
        {"matched_runs_kind": "guess"},
        {"group": "new_v4_field"},
        {"v2_input_units": "ppm"},
        {"v4_input_units": "mg_L"},
        {"v4_h2_default": 2.0},
        {"h2_source": "input_file_2.0"},
    ],
)
def test_invalid_rock(rock: data.Rock, changes: dict[str, object]) -> None:
    fields = dataclasses.asdict(rock)
    fields.update(changes)
    with pytest.raises(ValueError):
        data.Rock(**fields)


def test_no_duplicate_rocks(rock: data.Rock) -> None:
    with pytest.raises(ValueError):
        data.Comparison((rock, rock))


def test_file_cannot_also_supply_default(rock: data.Rock) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(rock, file_scalars=(*rock.file_scalars, "H2"))


def test_yaml_settings_drive_comparison(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "v2.yaml"
    config = yaml.safe_load(data.V2_CONFIG.read_text())
    config["data"]["datasets"][0]["input_units"] = "mg_L"
    path.write_text(yaml.safe_dump(config))
    result = data.load_comparison(v2_config_path=path)
    assert result.rocks[0].v2_input_units == "mg_L"
    config = yaml.safe_load(data.V4_CONFIG.read_text())
    config["data"]["datasets"][0]["scalar_defaults"]["H2"] = 1.9
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="H2"):
        data.load_comparison(v4_config_path=path)


def test_duplicate_snapshot(tmp_path: pathlib.Path) -> None:
    snapshot = yaml.safe_load(data.SNAPSHOT.read_text())
    snapshot["rocks"].append(snapshot["rocks"][0].copy())
    path = tmp_path / "snapshot.yaml"
    path.write_text(yaml.safe_dump(snapshot))
    with pytest.raises(ValueError, match="Calcite"):
        data.load_comparison(snapshot_path=path)


def test_manifest_counts_by_name(
    tmp_path: pathlib.Path, manifest: dict[str, Any]
) -> None:
    path = tmp_path / "manifest.json"
    manifest["datasets"].reverse()
    path.write_text(json.dumps(manifest))
    result = data.load_comparison(v4_manifest_path=path)
    assert {row.matched_runs_kind for row in result.rocks} == {"confirmed"}
    assert result.rocks[:8] == data.load_comparison().rocks[:8]
    assert [row.matched_runs for row in result.rocks[8:]] == [
        9964,
        9803,
        9382,
        9979,
    ]
    assert [row.failed_runs for row in result.rocks[8:]] == [36, 197, 618, 21]
    assert result.totals["v4_confirmed"] == 85816
    assert result.rocks[-1].v2_matched_runs is None
    assert result.rocks[-1].compressed_bytes == 443059663


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 2),
        ("schema_version", 3.0),
        ("schema_profile", "v2"),
        ("condition_features", ["wrong"]),
        ("output_features", ["wrong"]),
        ("n_timesteps", 0),
        ("n_timesteps", True),
        ("n_runs", 1),
        ("n_runs", 85816.0),
        ("datasets", []),
    ],
)
def test_invalid_header(
    tmp_path: pathlib.Path,
    manifest: dict[str, Any],
    field: str,
    value: object,
) -> None:
    manifest[field] = value
    _reject_manifest(tmp_path, manifest)
    del manifest[field]
    _reject_manifest(tmp_path, manifest)


def _reject_manifest(tmp_path: pathlib.Path, manifest: dict[str, Any]) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        data.load_comparison(v4_manifest_path=path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", "other_archive"),
        ("max_runs", 2),
        ("input_units", "mg_L"),
        ("scalar_defaults", {"H2": 2.0}),
        ("rock", "Haymana"),
        ("rock", "Unknown"),
        ("counts", {"matched": 4972, "failed": 5028}),
    ],
)
def test_invalid_dataset(
    tmp_path: pathlib.Path,
    manifest: dict[str, Any],
    field: str,
    value: object,
) -> None:
    first = manifest["datasets"][0]
    first[field] = value
    _reject_manifest(tmp_path, manifest)
    del first[field]
    _reject_manifest(tmp_path, manifest)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("matched", 0),
        ("matched", True),
        ("failed", False),
        ("failed", -1),
        ("missing_input", -1),
        ("missing_output", True),
        ("missing_output", 1.0),
    ],
)
def test_invalid_field_counts(
    tmp_path: pathlib.Path,
    manifest: dict[str, Any],
    field: str,
    value: int | float,
) -> None:
    counts = manifest["datasets"][-1]["counts"]
    if field == "matched":
        manifest["n_runs"] += value - counts[field]
    counts[field] = value
    _reject_manifest(tmp_path, manifest)
    del counts[field]
    _reject_manifest(tmp_path, manifest)


@pytest.mark.parametrize("field", ["matched", "failed"])
def test_shared_counts_must_match_audit(
    tmp_path: pathlib.Path, manifest: dict[str, Any], field: str
) -> None:
    manifest["datasets"][0]["counts"][field] += 1
    if field == "matched":
        manifest["n_runs"] += 1
    _reject_manifest(tmp_path, manifest)


def test_incomplete_manifest(
    tmp_path: pathlib.Path, manifest: dict[str, Any]
) -> None:
    manifest["n_runs"] -= manifest["datasets"].pop()["counts"]["matched"]
    _reject_manifest(tmp_path, manifest)


def _sync_manifest_runs(manifest: dict[str, Any]) -> None:
    runs = sum(item["counts"]["matched"] for item in manifest["datasets"])
    manifest["n_runs"] = runs
    manifest["arrays"]["conditions"]["shape"][0] = runs
    manifest["arrays"]["trajectories"]["shape"][0] = runs


def test_field_manifest_allows_unpaired_within_attempts(
    tmp_path: pathlib.Path, manifest: dict[str, Any]
) -> None:
    counts = manifest["datasets"][-1]["counts"]
    counts.update(matched=9975, failed=20, missing_input=0, missing_output=5)
    _sync_manifest_runs(manifest)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    result = data.load_comparison(v4_manifest_path=path)
    assert result.rocks[-1].matched_runs == 9975
    assert result.rocks[-1].failed_runs == 20
    assert result.rocks[-1].matched_runs_kind == "confirmed"


@pytest.mark.parametrize(
    ("index", "updates"),
    [
        (-1, {"matched": 1, "failed": 0}),
        (-1, {"missing_output": 1}),
        (0, {"missing_input": 1}),
    ],
)
def test_manifest_rejects_attempt_total_mismatch(
    tmp_path: pathlib.Path,
    manifest: dict[str, Any],
    index: int,
    updates: dict[str, int],
) -> None:
    manifest["datasets"][index]["counts"].update(updates)
    _sync_manifest_runs(manifest)
    _reject_manifest(tmp_path, manifest)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "stale_runs",
        "wrong_conditions",
        "wrong_steps",
        "wrong_time_axis",
        "wrong_dtype",
        "float_shape",
        "missing_time_axis",
    ],
)
def test_invalid_manifest_arrays(
    tmp_path: pathlib.Path, manifest: dict[str, Any], case: str
) -> None:
    arrays = manifest["arrays"]
    if case == "missing":
        del manifest["arrays"]
    elif case == "stale_runs":
        counts = manifest["datasets"][-1]["counts"]
        counts["matched"] -= 1
        counts["failed"] += 1
        manifest["n_runs"] -= 1
    elif case == "wrong_conditions":
        arrays["conditions"]["shape"][1] = 57
    elif case == "wrong_steps":
        arrays["trajectories"]["shape"][1] = 4
    elif case == "wrong_time_axis":
        arrays["time_axis"]["shape"] = [4]
    elif case == "wrong_dtype":
        arrays["conditions"]["dtype"] = "float32"
    elif case == "float_shape":
        arrays["conditions"]["shape"][0] = float(manifest["n_runs"])
    else:
        del arrays["time_axis"]
    _reject_manifest(tmp_path, manifest)


def test_manifest_uses_selected_dataset_name(
    tmp_path: pathlib.Path, manifest: dict[str, Any]
) -> None:
    config = yaml.safe_load(data.V4_CONFIG.read_text())
    config["data"]["datasets"][0]["name"] = "another_calcite"
    settings = tmp_path / "v4.yaml"
    settings.write_text(yaml.safe_dump(config))
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        data.load_comparison(path, v4_config_path=settings)
    manifest["datasets"][0]["name"] = "another_calcite"
    path.write_text(json.dumps(manifest))
    assert not data.load_comparison(path, v4_config_path=settings).has_estimates


def test_manifest_requires_numeric_h2(
    tmp_path: pathlib.Path, manifest: dict[str, Any]
) -> None:
    settings = yaml.safe_load(data.V4_CONFIG.read_text())
    settings["data"]["datasets"][0]["scalar_defaults"]["H2"] = 1.0
    config = tmp_path / "settings.yaml"
    config.write_text(yaml.safe_dump(settings))
    snapshot = yaml.safe_load(data.SNAPSHOT.read_text())
    snapshot["rocks"][0]["h2_source"] = "yaml_default_1.0"
    audit = tmp_path / "audit.yaml"
    audit.write_text(yaml.safe_dump(snapshot))
    path = tmp_path / "manifest.json"
    defaults = manifest["datasets"][0]["scalar_defaults"]
    defaults["H2"] = 1.0
    path.write_text(json.dumps(manifest))
    data.load_comparison(path, v4_config_path=config, snapshot_path=audit)
    defaults["H2"] = True
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        data.load_comparison(path, v4_config_path=config, snapshot_path=audit)


def test_estimate_cannot_be_promoted_by_snapshot(
    tmp_path: pathlib.Path,
) -> None:
    snapshot = yaml.safe_load(data.SNAPSHOT.read_text())
    snapshot["rocks"][-1]["matched_runs_kind"] = "confirmed"
    path = tmp_path / "snapshot.yaml"
    path.write_text(yaml.safe_dump(snapshot))
    with pytest.raises(ValueError):
        data.load_comparison(snapshot_path=path)


@pytest.mark.parametrize("key", ["minerals", "file_scalars"])
def test_snapshot_requires_lists(tmp_path: pathlib.Path, key: str) -> None:
    snapshot = yaml.safe_load(data.SNAPSHOT.read_text())
    row = snapshot["rocks"][0]
    path = tmp_path / "snapshot.yaml"
    for invalid in (dict.fromkeys(row[key], False), row[key][0]):
        row[key] = invalid
        path.write_text(yaml.safe_dump(snapshot))
        with pytest.raises(ValueError):
            data.load_comparison(snapshot_path=path)


@pytest.mark.parametrize("section", [{}, {"datasets": [None]}])
def test_malformed_v2_settings(
    tmp_path: pathlib.Path, section: dict[str, object]
) -> None:
    settings = yaml.safe_load(data.V2_CONFIG.read_text())
    settings["data"] = section
    path = tmp_path / "v2.yaml"
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError):
        data.load_comparison(v2_config_path=path)


@pytest.mark.parametrize("case", ["schema", "limit", "missing-rock"])
def test_invalid_v4_settings(tmp_path: pathlib.Path, case: str) -> None:
    settings = yaml.safe_load(data.V4_CONFIG.read_text())
    snapshot = yaml.safe_load(data.SNAPSHOT.read_text())
    section = settings["data"]
    if case == "schema":
        section["schema_profile"] = "v2"
    elif case == "limit":
        section["datasets"][0]["max_runs"] = 5
    else:
        section["datasets"].pop()
        snapshot["rocks"].pop()
    path = tmp_path / "v4.yaml"
    path.write_text(yaml.safe_dump(settings))
    audit = tmp_path / "snapshot.yaml"
    audit.write_text(yaml.safe_dump(snapshot))
    with pytest.raises(ValueError):
        data.load_comparison(v4_config_path=path, snapshot_path=audit)


def test_comparison_requires_eight_shared_and_four_field_rocks() -> None:
    rows = data.load_comparison().rocks
    with pytest.raises(ValueError):
        data.Comparison(rows[:-1])
    with pytest.raises(ValueError):
        data.Comparison((*rows[1:], dataclasses.replace(rows[-1], rock="X")))


@pytest.mark.parametrize("name", ["rock", "n_runs", "n_valid"])
def test_duplicate_csv_columns(tmp_path: pathlib.Path, name: str) -> None:
    rows = list(csv.reader(data.V2_COUNTS.read_text().splitlines()))
    index = rows[0].index(name)
    path = tmp_path / "counts.csv"
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows([*row, row[index]] for row in rows)
    with pytest.raises(ValueError):
        data.load_comparison(v2_counts_path=path)


@pytest.mark.parametrize(
    ("runs", "valid"),
    [("1", "9828"), ("2", "-1"), ("0", "0"), ("1.5", "1"), ("2", "")],
)
def test_impossible_csv_counts(
    tmp_path: pathlib.Path, runs: str, valid: str
) -> None:
    rows = list(csv.reader(data.V2_COUNTS.read_text().splitlines()))
    rows[1][1:3] = [runs, valid]
    path = tmp_path / "counts.csv"
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    with pytest.raises(ValueError):
        data.load_comparison(v2_counts_path=path)


def test_csv_requires_only_rock_and_n_runs(tmp_path: pathlib.Path) -> None:
    rows = list(csv.reader(data.V2_COUNTS.read_text().splitlines()))
    path = tmp_path / "counts.csv"
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows(row[:2] for row in rows)
    assert (
        data.load_comparison(v2_counts_path=path).totals["v2_matched"] == 55122
    )
    for column in (0, 1):
        with path.open("w", newline="") as stream:
            csv.writer(stream).writerows([row[column]] for row in rows)
        with pytest.raises(ValueError):
            data.load_comparison(v2_counts_path=path)
