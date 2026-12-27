"""Prepare a pickle-free v4 cache and map its arrays for training.

Use the v1 trajectory bundle and buffer sizes for the shared trainer.
"""

import contextlib
import csv
import dataclasses
import gzip
import hashlib
import io
import json
import math
import mmap
import os
import pathlib
import re
import shutil
import tempfile
import zipfile
from collections.abc import Iterator
from typing import NamedTuple, TextIO

import numpy as np
import numpy.typing as npt

from conditional_model_v1 import data, runtime_data
from conditional_model_v4_12_rocks import artifacts, contracts
from conditional_model_v4_12_rocks import config as settings

V4_CACHE_SCHEMA_VERSION = 3
V4_SCHEMA_PROFILE = settings.V4_SCHEMA_PROFILE
_Paths = dict[str, pathlib.Path]
_SCHEMA = contracts.v4_twelve_rock_contract()
_CONDITIONS = contracts.condition_features(_SCHEMA)
_OUTPUTS = _SCHEMA.output_features
_LOG_INDICES = tuple(_OUTPUTS.index(k) for k in _SCHEMA.log_output_features)
_INPUT_LINE = re.compile(r"^\s*\{([^}]+)\}\s*(.*)$")
_STATUSES = ("matched", "failed", "missing_input", "missing_output")
_Floats = npt.NDArray[np.float64]
_TIME_TOLERANCE_DAYS = 1e-12
_ARRAY_MEMBERS = (
    "conditions.npy",
    "trajectories.npy",
    "time_axis.npy",
    "run_ids.npy",
    "rocks.npy",
    "condition_features.npy",
    "output_features.npy",
)


def run_id_from_path(path: pathlib.Path) -> str:
    """Remove the role suffix in O(L) time and space for L characters.

    Args:
        path: An input or output text file.

    Returns:
        The original run ID with all leading zeros.

    Raises:
        ValueError: The file name has no run ID or role.
    """
    match = re.fullmatch(
        r"(.+)_(?:input|output)\.txt", path.name, re.IGNORECASE
    )
    if not match:
        raise ValueError(f"Invalid run path: {path}")
    return match[1]


def _run_path_map(directory: pathlib.Path, suffix: str) -> _Paths:
    """Index N files in O(N) time and space."""
    result: _Paths = {}
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Invalid dataset directory: {directory}")
    for path in directory.iterdir():
        if not path.name.lower().endswith(suffix):
            continue
        run = run_id_from_path(path)
        if run in result or path.is_symlink() or not path.is_file():
            raise ValueError(f"Duplicate or invalid run {run}: {path}")
        result[run] = path
    return result


def discover_run_paths(root: pathlib.Path) -> tuple[_Paths, _Paths, _Paths]:
    """Check N files in O(N) time and space before extraction or training.

    Args:
        root: A single raw dataset directory.

    Returns:
        Input, output, and failed input paths by run ID.

    Raises:
        ValueError: The inventory is incomplete or ambiguous.
    """
    inputs = _run_path_map(root / "input", "_input.txt")
    outputs = _run_path_map(root / "output", "_output.txt")
    folder = root / "failed"
    failed = _run_path_map(folder, "_input.txt") if folder.exists() else {}
    if overlap := failed.keys() & (inputs.keys() | outputs.keys()):
        raise ValueError(f"Runs also in failed/ at {root}: {sorted(overlap)}")
    if inputs.keys().isdisjoint(outputs):
        raise ValueError(f"No matched runs at {root}.")
    return inputs, outputs, failed


def _input_values(
    path: pathlib.Path, contract: contracts.DataContract
) -> dict[str, float]:
    """Read F fields in O(F) time and space."""
    values: dict[str, float] = {}
    seen: set[str] = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            match = _INPUT_LINE.match(line)
            if not match:
                continue
            key, value = match.groups()
            if key in seen:
                raise ValueError(f"{path}: Duplicate input key {key}.")
            seen.add(key)
            if key == "DATABASE":
                continue
            if (
                key.endswith(("_MOLES", "_AREA"))
                and key.rsplit("_", 1)[0] not in contract.mineral_vocab
            ):
                raise ValueError(f"{path}: Unknown mineral key {key}.")
            try:
                values[key] = float(value)
            except ValueError as exc:
                raise ValueError(f"{path}: Invalid value for {key}.") from exc
    return values


def load_v4_input_parameters(
    path: pathlib.Path,
    dataset: settings.V4DatasetConfig,
    contract: contracts.DataContract,
) -> dict[str, float]:
    """Adapt a PHREEQC input to the model with the Adapter pattern.

    Time and space are O(F) for F fields and a fixed mineral vocabulary.

    Args:
        path: The input file for one run.
        dataset: The solution units and scalar defaults in model units.
        contract: The ordered condition names.

    Returns:
        Numeric conditions with solution concentrations in mol/kgw.

    Raises:
        ValueError: A field conflicts with a default or fails validation.
        OSError: The file cannot be read.
    """
    if dataset.input_units != "mol_kgw":
        raise ValueError("Use input_units=mol_kgw for v4.")
    row = _input_values(path, contract)
    for key, value in dataset.scalar_defaults:
        if key in row:
            raise ValueError(f"{path}: Scalar default conflicts with {key}.")
        row[key] = value
    for key in contract.optional_scalars:
        row.setdefault(key, 0.0)
    for key in contracts.mineral_condition_features(contract):
        row.setdefault(key, 0.0)
    if missing := set(contract.scalar_features) - row.keys():
        raise ValueError(f"{path}: Missing required scalars {sorted(missing)}.")
    if not all(map(math.isfinite, row.values())):
        raise ValueError(f"{path}: Non-finite input.")
    if not any(row[f"{name}_MOLES"] > 0 for name in contract.mineral_vocab):
        raise ValueError(f"{path}: No mineral has positive moles.")
    return {name: row[name] for name in contracts.condition_features(contract)}


def _trajectory(path: pathlib.Path) -> tuple[_Floats, _Floats]:
    """Read T days and F columns in O(T*F) time and space."""
    with path.open(encoding="utf-8-sig") as stream:
        names = next((line.split() for line in stream if line.strip()), [])
        columns = {name: i for i, name in enumerate(names)}
        selected = ("time_d", *_OUTPUTS)
        if len(columns) != len(names) or set(selected) - columns.keys():
            raise ValueError(f"{path}: Missing or duplicate output columns.")
        indices = [columns[name] for name in selected]
        rows = []
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if len(fields) != len(names):
                raise ValueError(f"{path}: Invalid output row width.")
            rows.append([fields[i] for i in indices])
        try:
            table = np.asarray(rows, dtype=np.float64)
        except ValueError as error:
            raise ValueError(f"{path}: Invalid output table.") from error
    if not len(table) or not np.isfinite(table).all():
        raise ValueError(f"{path}: Empty or non-finite output.")
    days, trajectory = table[:, 0], table[:, 1:]
    if not np.all(np.diff(days) > 0):
        raise ValueError(f"{path}: time_d must increase strictly.")
    if (trajectory[:, _LOG_INDICES] < 0).any():
        raise ValueError(f"{path}: Negative log output.")
    return days, trajectory


class _Run(NamedTuple):
    dataset: settings.V4DatasetConfig
    run_id: str
    source: pathlib.Path
    output: pathlib.Path

    @property
    def labels(self) -> tuple[str, str, str]:
        return self.dataset.name, self.dataset.rock, self.run_id


def _sort_key(run: str) -> tuple[int, int, str]:
    return (
        (0, int(run), run) if run.isascii() and run.isdigit() else (1, 0, run)
    )


def _status(source: pathlib.Path | None, output: pathlib.Path | None) -> str:
    if source is None:
        return "missing_input"
    if source.parent.name == "failed":
        return "failed"
    return "matched" if output is not None else "missing_output"


def _dataset_fields(dataset: settings.V4DatasetConfig) -> dict[str, object]:
    """Keep model settings independent of the local dataset path."""
    return {
        "name": dataset.name,
        "rock": dataset.rock,
        "input_units": dataset.input_units,
        "max_runs": dataset.max_runs,
        "scalar_defaults": dict(dataset.scalar_defaults),
    }


def _inventory(
    root: pathlib.Path, datasets: tuple[settings.V4DatasetConfig, ...]
) -> tuple[list[_Run], list[dict[str, object]], str]:
    """Index N paths in O(N log N) time and O(N) space."""
    runs: list[_Run] = []
    details: list[dict[str, object]] = []
    digest = hashlib.sha256()
    with (root / "run_inventory.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("dataset", "rock", "run_id", "status", "input_path", "output_path")
        )
        for dataset in datasets:
            raw = pathlib.Path(dataset.path).expanduser()
            inputs, outputs, failed = discover_run_paths(raw)
            inputs.update(failed)
            ids = sorted(inputs.keys() | outputs.keys(), key=_sort_key)
            counts = dict.fromkeys(_STATUSES, 0)
            digest.update(
                json.dumps(_dataset_fields(dataset), sort_keys=True).encode()
            )
            for run in ids[: dataset.max_runs]:
                source, output = inputs.get(run), outputs.get(run)
                status = _status(source, output)
                counts[status] += 1
                paths = (source, output)
                names = [str(p.relative_to(raw)) if p else "" for p in paths]
                sizes = [p.stat().st_size if p else 0 for p in paths]
                digest.update(json.dumps([*names, *sizes]).encode())
                writer.writerow(
                    (dataset.name, dataset.rock, run, status, *names)
                )
                if source and output:
                    runs.append(_Run(dataset, run, source, output))
            if not counts["matched"]:
                raise ValueError(f"No matched runs within the limit: {raw}")
            details.append({**_dataset_fields(dataset), "counts": counts})
    return runs, details, digest.hexdigest()


def close_mapping(array: npt.NDArray[np.generic]) -> None:
    """Release one owned memory map when its array has no active readers.

    Args:
        array: The root array returned by NumPy.
    """
    if isinstance(array.base, mmap.mmap):
        array.base.close()


def _stage_array(
    stack: contextlib.ExitStack, path: pathlib.Path, shape: tuple[int, ...]
) -> _Floats:
    """Allocate O(N) disk bytes and O(1) RAM for N float64 values."""
    array = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float64, shape=shape
    )
    stack.callback(path.unlink)
    stack.callback(close_mapping, array)
    return array


@contextlib.contextmanager
def _output_stream(root: pathlib.Path, name: str) -> Iterator[TextIO]:
    with gzip.open(
        root / "outputs" / f"{name}.csv.gz", "wt", encoding="utf-8", newline=""
    ) as stream:
        csv.writer(stream).writerow(
            ("dataset", "rock", "run_id", "timestep_index", "time_d", *_OUTPUTS)
        )
        yield stream


def _save_arrays(
    root: pathlib.Path,
    runs: list[_Run],
    conditions: _Floats,
    targets: _Floats,
    axis: _Floats,
) -> None:
    """Compress B bytes in O(B) time with O(N) labels for N runs."""
    np.savez_compressed(
        root / "bundle.npz",
        conditions=conditions,
        trajectories=targets,
        time_axis=axis,
        run_ids=np.asarray([f"{r.dataset.name}:{r.run_id}" for r in runs]),
        rocks=np.asarray([r.dataset.rock for r in runs]),
        condition_features=np.asarray(_CONDITIONS),
        output_features=np.asarray(_OUTPUTS),
    )


def _write_bundle(
    root: pathlib.Path, runs: list[_Run], progress_every: int
) -> int:
    """Store N runs of T days in O(N*T) time and O(N+T) RAM."""
    (root / "outputs").mkdir()
    axis, first = _trajectory(runs[0].output)
    total = len(runs)
    with (
        contextlib.ExitStack() as stack,
        (root / "inputs.csv").open("w", newline="", encoding="utf-8") as stream,
    ):
        conditions = _stage_array(
            stack, root / ".conditions.npy", (total, len(_CONDITIONS))
        )
        targets = _stage_array(
            stack, root / ".trajectories.npy", (total, len(axis), len(_OUTPUTS))
        )
        inputs = csv.writer(stream)
        inputs.writerow(("dataset", "rock", "run_id", *_CONDITIONS))
        shards = {
            name: csv.writer(stack.enter_context(_output_stream(root, name)))
            for name in {r.dataset.name for r in runs}
        }
        for index, run in enumerate(runs):
            row = load_v4_input_parameters(run.source, run.dataset, _SCHEMA)
            days, trajectory = (
                _trajectory(run.output) if index else (axis, first)
            )
            if days.shape != axis.shape or not np.allclose(
                axis, days, rtol=0, atol=_TIME_TOLERANCE_DAYS
            ):
                raise ValueError(f"{run.output}: Inconsistent time_d.")
            conditions[index] = tuple(row.values())
            targets[index] = trajectory
            inputs.writerow((*run.labels, *row.values()))
            shards[run.dataset.name].writerows(
                (*run.labels, i, day, *values)
                for i, (day, values) in enumerate(
                    zip(days, trajectory, strict=True)
                )
            )
            if progress_every > 0 and (index + 1) % progress_every == 0:
                print(f"prepared_runs={index + 1}/{total}", flush=True)
        _save_arrays(root, runs, conditions, targets, axis)
    return len(axis)


def _count(value: object) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("Use a positive integer for a cache dimension.")
    return value


@dataclasses.dataclass(frozen=True)
class CacheManifestSummary:
    """Describe the validated cache dimensions and array order."""

    schema_version: int
    schema_profile: str
    n_runs: int
    n_timesteps: int
    bundle_sha256: str
    condition_features: tuple[str, ...]
    output_features: tuple[str, ...]

    def __post_init__(self) -> None:
        """Check the cache schema in O(F) time and O(1) space."""
        _count(self.n_runs)
        _count(self.n_timesteps)
        artifacts.digest(self.bundle_sha256)
        if (
            _count(self.schema_version) != V4_CACHE_SCHEMA_VERSION
            or self.schema_profile != V4_SCHEMA_PROFILE
            or self.condition_features != _CONDITIONS
            or self.output_features != _OUTPUTS
        ):
            raise ValueError("Invalid v4 cache schema or feature order.")


def _shapes(runs: int, steps: int) -> dict[str, tuple[int, ...]]:
    return {
        "conditions": (runs, len(_CONDITIONS)),
        "trajectories": (runs, steps, len(_OUTPUTS)),
        "time_axis": (steps,),
    }


def _header(runs: int, steps: int) -> dict[str, object]:
    """Describe F ordered features in O(F) time and space."""
    return {
        "schema_version": V4_CACHE_SCHEMA_VERSION,
        "schema_profile": V4_SCHEMA_PROFILE,
        "n_runs": runs,
        "n_timesteps": steps,
        "condition_features": list(_CONDITIONS),
        "output_features": list(_OUTPUTS),
        "arrays": {
            name: {"shape": list(shape), "dtype": "float64"}
            for name, shape in _shapes(runs, steps).items()
        },
    }


def _artifacts(config: settings.V4ExperimentConfig) -> list[str]:
    return [
        "bundle.npz",
        "inputs.csv",
        "run_inventory.csv",
        *(f"outputs/{d.name}.csv.gz" for d in config.data.datasets),
    ]


def prepare_v4_cache(
    config: settings.V4ExperimentConfig, *, progress_every: int = 250
) -> pathlib.Path:
    """Build a complete cache or reuse an existing version.

    For R runs and T time steps, time is O(R log R + R*T).
    RAM is O(R + T). The arrays use O(R*T) disk space.

    Args:
        config: The dataset settings and destination.
        progress_every: The number of runs between messages. Zero is silent.

    Returns:
        The path to the compressed bundle.

    Raises:
        ValueError: The data or an existing cache fails validation.
        OSError: The input or output files are unavailable.
    """
    root = config.cache_dir
    if root.exists():
        validate_v4_cache_manifest(root, config)
        return root / "bundle.npz"
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temporary:
        staging = pathlib.Path(temporary)
        runs, details, signature = _inventory(staging, config.data.datasets)
        steps = _write_bundle(staging, runs, progress_every)
        manifest = {
            **_header(len(runs), steps),
            "datasets": details,
            "source_inventory_signature": signature,
            "source_inventory_signature_kind": (
                "SHA-256 of dataset settings, relative paths, and byte counts"
            ),
            "artifacts": {
                name: artifacts.file_info(staging / name)
                for name in _artifacts(config)
            },
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (staging / "_SUCCESS").write_text("complete\n", encoding="utf-8")
        if root.exists():
            raise FileExistsError(root)
        staging.rename(root)
    return root / "bundle.npz"


def _match(actual: object, expected: dict[str, object]) -> None:
    """Compare JSON types and values in O(F log F) time and O(F) space."""
    if not isinstance(actual, dict):
        raise ValueError("Expected a JSON object in the cache manifest.")
    for name, value in expected.items():
        if name not in actual or json.dumps(
            actual[name], sort_keys=True
        ) != json.dumps(value, sort_keys=True):
            raise ValueError(f"Cache manifest mismatch: {name}")


def _check_datasets(
    raw: object, config: settings.V4ExperimentConfig, runs: int
) -> None:
    """Check D datasets in O(D) time and O(1) extra space."""
    specs = config.data.datasets
    if not isinstance(raw, list) or len(raw) != len(specs):
        raise ValueError("Invalid dataset inventory.")
    matched = 0
    for record, spec in zip(raw, specs, strict=True):
        _match(record, _dataset_fields(spec))
        counts = record.get("counts")
        if not isinstance(counts, dict) or any(
            type(counts.get(k)) is not int or counts[k] < 0 for k in _STATUSES
        ):
            raise ValueError("Invalid dataset counts.")
        matched += _count(counts["matched"])
    if matched != runs:
        raise ValueError("Dataset counts do not match n_runs.")


def validate_v4_cache_manifest(
    cache_dir: pathlib.Path,
    config: settings.V4ExperimentConfig,
    *,
    verify_artifact_hashes: bool = False,
) -> CacheManifestSummary:
    """Check a cache without access to the raw files.

    Time is O(F + B) for F fields and B hashed bytes. Space is O(F).

    Args:
        cache_dir: The cache directory.
        config: The expected experiment settings.
        verify_artifact_hashes: Read and hash each artifact.

    Returns:
        The immutable description for memory mapping.

    Raises:
        ValueError: The cache is incomplete or incompatible.
    """
    if not (cache_dir / "_SUCCESS").is_file():
        raise ValueError(f"Missing cache _SUCCESS: {cache_dir}")
    try:
        raw = json.loads(
            (cache_dir / "manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read cache manifest: {cache_dir}") from error
    if not isinstance(raw, dict):
        raise ValueError("Expected a JSON object in manifest.json.")
    runs, steps = _count(raw.get("n_runs")), _count(raw.get("n_timesteps"))
    _match(raw, _header(runs, steps))
    artifacts.digest(raw.get("source_inventory_signature"))
    _check_datasets(raw.get("datasets"), config, runs)
    hashes = artifacts.verify_files(
        cache_dir,
        raw.get("artifacts"),
        _artifacts(config),
        deep=verify_artifact_hashes,
    )
    return CacheManifestSummary(
        V4_CACHE_SCHEMA_VERSION,
        V4_SCHEMA_PROFILE,
        runs,
        steps,
        hashes["bundle.npz"],
        _CONDITIONS,
        _OUTPUTS,
    )


def _metadata(
    root: pathlib.Path, name: str, length: int
) -> npt.NDArray[np.str_]:
    """Load N Unicode values in O(N) time and space."""
    array = np.load(root / f"{name}.npy", allow_pickle=False)
    if (
        not isinstance(array, np.ndarray)
        or array.dtype.kind != "U"
        or array.shape != (length,)
    ):
        raise ValueError(f"Invalid runtime metadata: {name}")
    return array


def _open_arrays(
    root: pathlib.Path, manifest: CacheManifestSummary
) -> data.TrajectoryBundle:
    """Check R run labels and T days in O(R + T) time and space."""
    runs = manifest.n_runs
    shapes = _shapes(runs, manifest.n_timesteps)
    ids: list[str] = _metadata(root, "run_ids", runs).tolist()
    rocks = _metadata(root, "rocks", runs)
    conditions = _metadata(root, "condition_features", len(_CONDITIONS))
    outputs = _metadata(root, "output_features", len(_OUTPUTS))
    if (
        len(set(ids)) != runs
        or tuple(conditions) != _CONDITIONS
        or tuple(outputs) != _OUTPUTS
    ):
        raise ValueError("Invalid run IDs or feature order in bundle.npz.")
    with contextlib.ExitStack() as cleanup:
        arrays: dict[str, _Floats] = {}
        for name, shape in shapes.items():
            array = np.load(
                root / f"{name}.npy", mmap_mode="r", allow_pickle=False
            )
            if not isinstance(array, np.memmap):
                raise ValueError(f"Expected a memory map for {name}.")
            cleanup.callback(close_mapping, array)
            if array.shape != shape or array.dtype != np.float64:
                raise ValueError(f"Invalid shape or dtype for {name}.")
            arrays[name] = array
        axis = arrays["time_axis"]
        if not np.isfinite(axis).all() or not np.all(np.diff(axis) > 0):
            raise ValueError("Invalid runtime time axis.")
        if not np.isfinite(arrays["conditions"]).all():
            raise ValueError("Invalid runtime conditions.")
        bundle = data.TrajectoryBundle(
            arrays["conditions"],
            arrays["trajectories"],
            axis,
            ids,
            rocks,
            _CONDITIONS,
            _OUTPUTS,
        )
        cleanup.pop_all()
    return bundle


def close_bundle(bundle: data.TrajectoryBundle) -> None:
    """Release the three owned numeric memory maps.

    Args:
        bundle: The bundle after all of its readers finish.
    """
    for array in (bundle.conditions, bundle.trajectories, bundle.time_axis):
        close_mapping(array)


def _identity(info: os.stat_result) -> tuple[int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _verify_source(
    path: pathlib.Path,
    source: io.BufferedReader,
    identity: tuple[int, int, int, int],
    expected: str,
) -> None:
    """Check the open file and its path in O(B) time and O(1) space."""
    source.seek(0)
    if (
        hashlib.file_digest(source, "sha256").hexdigest() != expected
        or _identity(os.fstat(source.fileno())) != identity
        or _identity(path.lstat()) != identity
    ):
        raise ValueError("Identity or SHA-256 mismatch for bundle.npz.")
    source.seek(0)


def _extract_members(
    archive: zipfile.ZipFile, staging: pathlib.Path
) -> dict[str, dict[str, object]]:
    """Copy B bytes in O(B) time with a fixed buffer for seven arrays."""
    entries = archive.infolist()
    names = [info.filename for info in entries]
    if len(names) != len(_ARRAY_MEMBERS) or set(names) != set(_ARRAY_MEMBERS):
        raise ValueError("Invalid array members in bundle.npz.")
    required = math.ceil(
        sum(info.file_size for info in entries)
        * runtime_data.RUNTIME_DISK_HEADROOM
    )
    available = shutil.disk_usage(staging).free
    if available < required:
        raise OSError(
            f"Insufficient disk space: {available} < {required} bytes."
        )
    members: dict[str, dict[str, object]] = {}
    for entry in entries:
        target = staging / entry.filename
        digest = hashlib.sha256()
        with archive.open(entry) as src, target.open("xb") as dst:
            while block := src.read(runtime_data.ZIP_COPY_BUFFER_BYTES):
                digest.update(block)
                dst.write(block)
            members[entry.filename] = {
                "size_bytes": dst.tell(),
                "sha256": digest.hexdigest(),
            }
    return members


def _check_values(root: pathlib.Path, manifest: CacheManifestSummary) -> None:
    """Check R runs of T days in O(R*T) time and O(R + T) space."""
    bundle = _open_arrays(root, manifest)
    try:
        chunk_size = runtime_data.FINITE_CHECK_RUN_CHUNK
        for start in range(0, manifest.n_runs, chunk_size):
            chunk: _Floats = bundle.trajectories[start : start + chunk_size]
            if (
                not np.isfinite(chunk).all()
                or (chunk[:, :, _LOG_INDICES] < 0).any()
            ):
                raise ValueError("Invalid trajectory values in bundle.npz.")
    finally:
        close_bundle(bundle)


def _extract_bundle(
    path: pathlib.Path,
    source: io.BufferedReader,
    identity: tuple[int, int, int, int],
    directory: pathlib.Path,
    manifest: CacheManifestSummary,
) -> None:
    """Publish B bytes in O(B) time with O(R + T) validation space."""
    with tempfile.TemporaryDirectory(dir=directory.parent) as temporary:
        staging = pathlib.Path(temporary)
        with zipfile.ZipFile(source) as archive:
            members = _extract_members(archive, staging)
        _check_values(staging, manifest)
        _verify_source(path, source, identity, manifest.bundle_sha256)
        record = {
            "schema_version": 1,
            "bundle_sha256": manifest.bundle_sha256,
            "members": members,
        }
        (staging / "runtime_manifest.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        (staging / "_SUCCESS").write_text(
            manifest.bundle_sha256, encoding="utf-8"
        )
        staging.rename(directory)


def _verify_runtime(directory: pathlib.Path, digest: str) -> None:
    """Verify B bytes of local arrays in O(B) time and O(1) space."""
    marker = directory / "_SUCCESS"
    if (
        marker.is_symlink()
        or not marker.is_file()
        or marker.read_text(encoding="utf-8") != digest
    ):
        raise ValueError(f"Incomplete runtime directory: {directory}")
    raw = artifacts.read_json(directory / "runtime_manifest.json")
    _match(raw, {"schema_version": 1, "bundle_sha256": digest})
    artifacts.verify_files(directory, raw.get("members"), _ARRAY_MEMBERS)


def materialize_v4_mmap_bundle(
    cache_dir: pathlib.Path,
    manifest: CacheManifestSummary,
    runtime_root: pathlib.Path,
) -> tuple[data.TrajectoryBundle, pathlib.Path]:
    """Verify the source and open local arrays for the v1 trainer.

    Time is O(B) for B bytes. RAM is O(R + T) for R runs and T days.
    Disk space includes 10 percent headroom for the raw arrays.

    Args:
        cache_dir: The location of the compressed bundle.
        manifest: The verified dimensions and digest.
        runtime_root: The local root for read-only memory maps.

    Returns:
        The bundle and its local directory. Shapes are (R, 68), (R, T, 26),
        and (T,) for the conditions, outputs, and time in days.

    Raises:
        ValueError: The digest, dimensions, or metadata do not match.
        OSError: The files are unavailable or disk space is insufficient.
    """
    path = cache_dir / "bundle.npz"
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular bundle: {path}")
    runtime_root.mkdir(parents=True, exist_ok=True)
    directory = runtime_root / f"{cache_dir.name}-{manifest.bundle_sha256[:16]}"
    if directory.is_symlink():
        raise ValueError(f"Invalid runtime directory: {directory}")
    identity = _identity(path.lstat())
    with path.open("rb") as source:
        _verify_source(path, source, identity, manifest.bundle_sha256)
        if directory.exists():
            _verify_runtime(directory, manifest.bundle_sha256)
        else:
            _extract_bundle(path, source, identity, directory, manifest)
    return _open_arrays(directory, manifest), directory
