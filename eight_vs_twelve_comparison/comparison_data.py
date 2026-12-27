"""Read the two model contracts and the archive counts.

Use the training loaders for the dataset settings and the feature lists.
Use the v4 cache version to check standalone manifest files.
"""

import csv
import dataclasses
import json
import math
import pathlib
from typing import Any, Literal, TypeVar

import yaml

from conditional_model_v1 import config as v2_config
from conditional_model_v4_12_rocks import cache, contracts
from conditional_model_v4_12_rocks import config as v4_config

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent
V2_CONFIG = _ROOT / "configs/conditional_model_v1/full_colab_eight_rocks.yaml"
V4_CONFIG = (
    _ROOT / "conditional_model_v4_12_rocks/configs/full_colab_twelve_rocks.yaml"
)
V2_COUNTS = _ROOT / "h2_visualizations/figures/h2_loss_summary.csv"
SNAPSHOT = _HERE / "data/v4_preflight_summary.yaml"
V2 = contracts.v2_reference_contract()
V4 = contracts.v4_twelve_rock_contract()
_REQUIRED = set(V4.scalar_features) - V4.optional_scalars - {"H2"}
_ATTEMPTS = 10_000
_SHARED_ROCKS = 8
_TOTAL_ROCKS = 12
_Record = dict[str, Any]
_Dataset = TypeVar("_Dataset", bound=v2_config.DatasetConfig)


def _count(value: object, label: str, minimum: int = 0) -> int:
    """Reject Boolean values and counts below the minimum."""
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


@dataclasses.dataclass(frozen=True)
class Rock:
    """Keep one v4 archive and its v2 reference, if available.

    The file lists describe the v4 sample. Both byte counts refer to v4.
    A missing v2 reference has no count and no unit.
    """

    rock: str
    group: Literal["shared_v2_v4", "new_v4_field"]
    matched_runs: int
    matched_runs_kind: Literal["confirmed", "estimated_from_txt_count"]
    failed_runs: int
    compressed_bytes: int
    uncompressed_bytes: int
    minerals: tuple[str, ...]
    file_scalars: tuple[str, ...]
    h2_source: str
    v2_matched_runs: int | None
    v2_input_units: str | None
    v4_input_units: str
    v4_h2_default: float | None

    def __post_init__(self) -> None:
        """Check F features in O(F) time and space.

        Raises:
            ValueError: A count, unit, feature, or source is inconsistent.
        """
        if not self.rock.strip() or self.v4_input_units != "mol_kgw":
            raise ValueError(f"Invalid rock or v4 unit: {self.rock!r}")
        shared = self.v2_matched_runs is not None
        if self.group != ("shared_v2_v4" if shared else "new_v4_field"):
            raise ValueError(f"Invalid group for {self.rock}")
        if self.v2_matched_runs is not None:
            _count(self.v2_matched_runs, "v2 matched runs", minimum=1)
            if self.v2_input_units not in ("mol_kgw", "mg_L"):
                raise ValueError(f"Invalid v2 unit for {self.rock}")
        elif self.v2_input_units is not None:
            raise ValueError(f"Unexpected v2 unit for {self.rock}")
        _count(self.matched_runs, "matched runs", minimum=1)
        _count(self.failed_runs, "failed runs")
        _count(self.compressed_bytes, "compressed bytes", minimum=1)
        _count(self.uncompressed_bytes, "uncompressed bytes", minimum=1)
        if self.v4_h2_default is not None and not math.isfinite(
            self.v4_h2_default
        ):
            raise ValueError(f"Invalid H2 default for {self.rock}")
        if self.matched_runs_kind == "estimated_from_txt_count":
            if shared or self.matched_runs + self.failed_runs != _ATTEMPTS:
                raise ValueError(f"Invalid estimate for {self.rock}")
        elif self.matched_runs_kind != "confirmed":
            raise ValueError(f"Unknown count source for {self.rock}")
        self._check_features()

    def _check_features(self) -> None:
        """Check F names and the H2 source in O(F) time and space."""
        for names, allowed in (
            (self.minerals, V4.mineral_vocab),
            (self.file_scalars, V4.scalar_features),
        ):
            if (
                not isinstance(names, tuple)
                or not names
                or len(names) != len(set(names))
                or set(names).difference(allowed)
            ):
                raise ValueError(f"Invalid features for {self.rock}: {names}")
        if missing := _REQUIRED.difference(self.file_scalars):
            raise ValueError(f"Missing scalars for {self.rock}: {missing}")
        from_file = "H2" in self.file_scalars
        expected = (
            "input_file_2.0"
            if from_file
            else f"yaml_default_{self.v4_h2_default}"
        )
        if (
            from_file != (self.group == "new_v4_field")
            or from_file != (self.v4_h2_default is None)
            or self.h2_source != expected
        ):
            raise ValueError(f"Inconsistent H2 source for {self.rock}")


@dataclasses.dataclass(frozen=True)
class Comparison:
    """Keep the shared rocks first and the new field rocks last."""

    rocks: tuple[Rock, ...]

    def __post_init__(self) -> None:
        """Check R rock names and groups in O(R) time and space.

        Raises:
            ValueError: The rows conflict or the models differ in outputs.
        """
        if not self.rocks or not isinstance(self.rocks, tuple):
            raise ValueError("Supply a tuple of rocks.")
        if len({row.rock for row in self.rocks}) != len(self.rocks):
            raise ValueError("Duplicate rock in the comparison.")
        shared = self.shared_count
        if shared != _SHARED_ROCKS or len(self.rocks) != _TOTAL_ROCKS:
            raise ValueError("Supply eight shared rocks and four field rocks.")
        if any(r.group != "shared_v2_v4" for r in self.rocks[:shared]):
            raise ValueError("Put the shared rocks before the field rocks.")
        if (
            V2.output_features != V4.output_features
            or V2.log_output_features != V4.log_output_features
            or not set(V2.mineral_vocab).issubset(V4.mineral_vocab)
        ):
            raise ValueError("Check the common output and mineral contracts.")

    @property
    def shared_count(self) -> int:
        """Count the shared rocks in O(R) time and O(1) space."""
        return sum(row.group == "shared_v2_v4" for row in self.rocks)

    @property
    def has_estimates(self) -> bool:
        """Check R count sources in O(R) time and O(1) space."""
        return any(row.matched_runs_kind != "confirmed" for row in self.rocks)

    @property
    def totals(self) -> dict[str, int]:
        """Sum R rows in O(R) time and O(1) space.

        Returns:
            Run counts by source and archive sizes in bytes.
        """
        total = sum(row.matched_runs for row in self.rocks)
        confirmed = sum(
            row.matched_runs
            for row in self.rocks
            if row.matched_runs_kind == "confirmed"
        )
        return {
            "v2_matched": sum(r.v2_matched_runs or 0 for r in self.rocks),
            "v4_matched": total,
            "v4_confirmed": confirmed,
            "v4_estimated": total - confirmed,
            "v4_failed": sum(r.failed_runs for r in self.rocks),
            "compressed_bytes": sum(r.compressed_bytes for r in self.rocks),
            "uncompressed_bytes": sum(r.uncompressed_bytes for r in self.rocks),
        }


def _index(rows: object, source: pathlib.Path) -> dict[str, _Record]:
    """Index R records by unique rock name in O(R) time and space."""
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Missing rock list in {source}")
    result = {}
    for row in rows:
        rock = row.get("rock") if isinstance(row, dict) else None
        if not isinstance(rock, str) or not rock.strip() or rock in result:
            raise ValueError(f"Missing or duplicate rock {rock!r} in {source}")
        result[rock] = row
    return result


def _datasets(specs: tuple[_Dataset, ...]) -> dict[str, _Dataset]:
    """Index R full datasets in O(R) time and space.

    Args:
        specs: Training settings for one model.

    Returns:
        The settings for each rock.

    Raises:
        ValueError: A rock name is missing or repeated, or a run limit applies.
    """
    result = {}
    for spec in specs:
        rock = spec.rock
        if not isinstance(rock, str) or not rock.strip() or rock in result:
            raise ValueError(f"Missing or duplicate dataset rock: {rock!r}")
        if spec.max_runs is not None:
            raise ValueError(f"Use the complete dataset for {rock}.")
        result[rock] = spec
    return result


def _v2_counts(path: pathlib.Path) -> dict[str, int]:
    """Read B bytes of CSV data in O(B) time and O(B) space.

    Args:
        path: The H2 summary before the loss filter.

    Returns:
        The positive run count for each rock.

    Raises:
        ValueError: A column, rock name, or run count is invalid.
        OSError: The file is unavailable.
    """
    counts = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        columns = set(header)
        if len(columns) != len(header) or not {"rock", "n_runs"} <= columns:
            raise ValueError(f"Missing or duplicate CSV columns in {path}")
        for values in reader:
            row = dict(zip(header, values, strict=True))
            rock = row["rock"]
            if not rock.strip() or rock in counts:
                raise ValueError(
                    f"Missing or duplicate rock in {path}: {rock!r}"
                )
            runs = int(row["n_runs"])
            if runs < 1 or not 0 <= int(row.get("n_valid", "0")) <= runs:
                raise ValueError(f"Invalid v2 counts for {rock}")
            counts[rock] = runs
    return counts


def _check_arrays(
    arrays: object, runs: int, steps: int, path: pathlib.Path
) -> None:
    """Check the float64 array shapes in O(1) time and space."""
    expected = {
        "conditions": {
            "shape": [runs, len(contracts.condition_features(V4))],
            "dtype": "float64",
        },
        "trajectories": {
            "shape": [runs, steps, len(V4.output_features)],
            "dtype": "float64",
        },
        "time_axis": {"shape": [steps], "dtype": "float64"},
    }
    if json.dumps(arrays, sort_keys=True, allow_nan=False) != json.dumps(
        expected, sort_keys=True, allow_nan=False
    ):
        raise ValueError(f"Invalid manifest array shapes: {path}")


def _manifest_counts(
    dataset: _Record, spec: v4_config.V4DatasetConfig
) -> tuple[int, int, int]:
    """Check one dataset and F defaults in O(F) time and space.

    Args:
        dataset: The manifest entry for the selected rock.
        spec: The training settings for this rock.

    Returns:
        The matched count, the failed count, and the four-status total.

    Raises:
        ValueError: The settings differ or a count is invalid.
    """
    defaults = dataset.get("scalar_defaults")
    if (
        dataset.get("name") != spec.name
        or dataset.get("input_units") != spec.input_units
        or not isinstance(defaults, dict)
        or defaults != dict(spec.scalar_defaults)
        or any(type(value) is not float for value in defaults.values())
        or "max_runs" not in dataset
        or dataset["max_runs"] is not None
    ):
        raise ValueError(f"The manifest settings differ for {spec.rock}")
    counts = dataset.get("counts")
    if not isinstance(counts, dict):
        raise ValueError(f"Missing counts for {spec.rock}")
    missing_in = _count(counts.get("missing_input"), "missing_input")
    missing_out = _count(counts.get("missing_output"), "missing_output")
    matched = _count(counts.get("matched"), "matched", minimum=1)
    failed = _count(counts.get("failed"), "failed")
    return matched, failed, matched + failed + missing_in + missing_out


def _apply_manifest(
    path: pathlib.Path,
    rows: dict[str, Rock],
    specs: dict[str, v4_config.V4DatasetConfig],
) -> None:
    """Use the Adapter pattern to read a complete v4 cache inventory.

    Read B bytes in O(B) time and space. Only the run counts change.

    Args:
        path: The cache manifest.
        rows: Validated archive records by rock.
        specs: The v4 training settings by rock.

    Raises:
        ValueError: The inventory is incomplete or inconsistent.
    """
    report = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(report, dict)
        or _count(report.get("schema_version"), "schema_version")
        != cache.V4_CACHE_SCHEMA_VERSION
        or report.get("schema_profile") != V4.schema_version
        or report.get("condition_features")
        != list(contracts.condition_features(V4))
        or report.get("output_features") != list(V4.output_features)
    ):
        raise ValueError(f"Invalid v4 manifest: {path}")
    steps = _count(report.get("n_timesteps"), "n_timesteps", minimum=1)
    runs = _count(report.get("n_runs"), "n_runs", minimum=1)
    _check_arrays(report.get("arrays"), runs, steps, path)
    datasets = _index(report.get("datasets"), path)
    if datasets.keys() != rows.keys():
        raise ValueError("The manifest must cover all v4 rocks exactly once.")
    for name, dataset in datasets.items():
        row = rows[name]
        matched, failed, attempts = _manifest_counts(dataset, specs[name])
        if attempts != row.matched_runs + row.failed_runs:
            raise ValueError(
                f"The attempt total differs from the audit for {name}"
            )
        if row.group == "shared_v2_v4":
            if (matched, failed) != (row.matched_runs, row.failed_runs):
                raise ValueError(f"The counts differ from the audit for {name}")
            continue
        rows[name] = dataclasses.replace(
            row,
            matched_runs=matched,
            failed_runs=failed,
            matched_runs_kind="confirmed",
        )
    if runs != sum(row.matched_runs for row in rows.values()):
        raise ValueError("The manifest counts do not match n_runs.")


def _rock(
    record: _Record,
    v2: v2_config.DatasetConfig | None,
    v4: v4_config.V4DatasetConfig,
    runs: int | None,
) -> Rock:
    """Adapt one audit row and its YAML settings in O(F) time and space."""
    if (
        v2 is None
        and record.get("matched_runs_kind") != "estimated_from_txt_count"
    ):
        raise ValueError(f"Expected a field estimate for {record['rock']}")
    defaults = dict(v4.scalar_defaults)
    if set(defaults) - {"H2"}:
        raise ValueError(f"Unexpected scalar defaults for {record['rock']}")
    for key in ("minerals", "file_scalars"):
        if not isinstance(record.get(key), list):
            raise ValueError(f"Expected a list of {key} for {record['rock']}")
    try:
        return Rock(
            **{
                **record,
                "minerals": tuple(record["minerals"]),
                "file_scalars": tuple(record["file_scalars"]),
            },
            v2_matched_runs=runs,
            v2_input_units=v2.input_units if v2 else None,
            v4_input_units=v4.input_units,
            v4_h2_default=defaults.get("H2"),
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid record for {record['rock']}") from error


def load_comparison(
    v4_manifest_path: pathlib.Path | None = None,
    *,
    v2_config_path: pathlib.Path = V2_CONFIG,
    v4_config_path: pathlib.Path = V4_CONFIG,
    v2_counts_path: pathlib.Path = V2_COUNTS,
    snapshot_path: pathlib.Path = SNAPSHOT,
) -> Comparison:
    """Build the comparison with the Factory pattern.

    Read B bytes of metadata in O(B) time and space.

    Args:
        v4_manifest_path: Optional complete v4 cache inventory.
        v2_config_path: Eight-rock training settings.
        v4_config_path: Twelve-rock training settings.
        v2_counts_path: H2 summary with the n_runs column.
        snapshot_path: The versioned v4 archive audit.

    Returns:
        The archive rows in display order.

    Raises:
        ValueError: The metadata or the rock sets disagree.
        OSError: A source file is unavailable.
    """
    try:
        v2 = _datasets(v2_config.load_config(v2_config_path).data.datasets)
    except (KeyError, TypeError, AttributeError, yaml.YAMLError) as error:
        raise ValueError(f"Invalid v2 settings in {v2_config_path}") from error
    v4 = _datasets(v4_config.load_v4_config(v4_config_path).data.datasets)
    counts = _v2_counts(v2_counts_path)
    snapshot = yaml.safe_load(snapshot_path.read_text(encoding="utf-8"))
    if (
        not isinstance(snapshot, dict)
        or _count(snapshot.get("version"), "version") != 1
    ):
        raise ValueError("Unknown archive snapshot version.")
    records = _index(snapshot.get("rocks"), snapshot_path)
    if counts.keys() != v2.keys() or not v2.keys() < v4.keys():
        raise ValueError("Check the v2 rock names in the CSV and YAML files.")
    if v4.keys() != records.keys():
        raise ValueError("The v4 archive and YAML rock names differ.")
    rows = {
        name: _rock(record, v2.get(name), v4[name], counts.get(name))
        for name, record in records.items()
    }
    if v4_manifest_path is not None:
        _apply_manifest(v4_manifest_path, rows, v4)
    return Comparison(tuple(rows.values()))


def channel_budget(contract: contracts.DataContract) -> dict[str, int]:
    """Count the model channels in O(F) time and space for F features.

    Args:
        contract: The feature lists for one model.

    Returns:
        The channel counts per time step, with one time input.
    """
    conditions = len(contracts.condition_features(contract))
    outputs = len(contract.output_features)
    logs = len(contract.log_output_features)
    return {
        "scalars": len(contract.scalar_features),
        "minerals": len(contract.mineral_vocab),
        "conditions": conditions,
        "inputs": conditions + 1,
        "outputs": outputs,
        "linear": outputs - logs,
        "log1p": logs,
    }


def scalar_diff() -> dict[str, list[str]]:
    """Compare S scalar keys in O(S) time and space.

    Returns:
        The shared, removed, and added names in model order.
    """
    old, new = set(V2.scalar_features), set(V4.scalar_features)
    return {
        "kept": [name for name in V2.scalar_features if name in new],
        "removed": [name for name in V2.scalar_features if name not in new],
        "added": [name for name in V4.scalar_features if name not in old],
    }
