"""Check raw data, cache integrity, and read-only array access."""

import dataclasses
import gzip
import hashlib
import json
import mmap
import pathlib
import shutil
import zipfile

import numpy as np
import pytest

from conditional_model_v4_12_rocks import cache, config, contracts
from conditional_model_v4_12_rocks.tests import synthetic


@pytest.fixture
def experiment(tmp_path: pathlib.Path) -> config.V4ExperimentConfig:
    return config.load_v4_config(synthetic.write_experiment(tmp_path))


def test_cache_round_trip(
    experiment: config.V4ExperimentConfig, tmp_path: pathlib.Path
) -> None:
    root = experiment.cache_dir
    path = cache.prepare_v4_cache(experiment)
    assert path == root / "bundle.npz"
    assert cache.prepare_v4_cache(experiment) == path
    assert not list(root.glob(".*.npy"))
    summary = cache.validate_v4_cache_manifest(
        root, experiment, verify_artifact_hashes=True
    )
    assert (
        summary.schema_version == 3 and summary.schema_profile == "v4_12_rocks"
    )
    assert summary.n_runs == 8 and summary.n_timesteps == 3
    with gzip.open(root / "outputs/calcite.csv.gz", "rt") as stream:
        assert len(stream.readlines()) == 13
    for _ in range(2):
        bundle, directory = cache.materialize_v4_mmap_bundle(
            root, summary, tmp_path
        )
        assert directory.name == f"tiny-{summary.bundle_sha256[:16]}"
        assert bundle.conditions.shape == (8, 68)
        assert bundle.trajectories.shape == (8, 3, 26)
        assert bundle.run_ids[:4] == [
            "calcite:00001",
            "calcite:1",
            "calcite:2",
            "calcite:10",
        ]
        assert bundle.conditions[0, 10] == 1.1843
        assert bundle.conditions[4, 10] == 2.0
        assert bundle.conditions[0, 3] == 0.0
        assert bundle.trajectories[3, 0, 5] == 10
        for array in (bundle.conditions, bundle.trajectories, bundle.time_axis):
            assert isinstance(array, np.memmap) and not array.flags.writeable
            assert array.dtype == np.float64
        cache.close_bundle(bundle)
        assert isinstance(bundle.trajectories.base, mmap.mmap)
        assert bundle.trajectories.base.closed
    assert cache.run_id_from_path(pathlib.Path("00001_output.txt")) == "00001"


@pytest.mark.parametrize(
    "replacement",
    [
        synthetic.INPUT + "{ANHYDRITE_MOLES} 1",
        synthetic.INPUT + "{H2} 2",
        synthetic.INPUT + "{CA} 2\n{CA} 3",
        synthetic.INPUT + "{OTHER_AREA} 2",
        synthetic.INPUT + "{NA} inf",
        synthetic.INPUT.replace("MOLES} 3", "MOLES} 0"),
        synthetic.INPUT.replace("{CH4} 1", ""),
    ],
)
def test_invalid_input(
    experiment: config.V4ExperimentConfig, replacement: str
) -> None:
    dataset = experiment.data.datasets[0]
    path = pathlib.Path(dataset.path) / "input/1_Input.txt"
    path.write_text(replacement)
    with pytest.raises(ValueError):
        cache.load_v4_input_parameters(
            path, dataset, contracts.v4_twelve_rock_contract()
        )


@pytest.mark.parametrize(
    "table",
    [
        synthetic.table().replace("\n", " label\n", 1),
        synthetic.table() + " 1",
        synthetic.table("-0.001"),
        synthetic.table("nan"),
        synthetic.table(days=(0, 2, 1)),
        synthetic.table(days=(0, 1, 3)),
        synthetic.table().replace("pH ", "extra "),
    ],
)
def test_bad_trajectory_never_publishes(
    experiment: config.V4ExperimentConfig, tmp_path: pathlib.Path, table: str
) -> None:
    (tmp_path / "Calcite/output/2_output.txt").write_text(table)
    with pytest.raises(ValueError):
        cache.prepare_v4_cache(experiment)
    assert not experiment.cache_dir.exists()


def test_failed_overlap(
    experiment: config.V4ExperimentConfig, tmp_path: pathlib.Path
) -> None:
    failed = tmp_path / "Calcite/failed"
    failed.mkdir()
    (failed / "1_input.txt").touch()
    with pytest.raises(ValueError):
        cache.prepare_v4_cache(experiment)


def test_manifest_drift(experiment: config.V4ExperimentConfig) -> None:
    root = experiment.cache_dir
    path = cache.prepare_v4_cache(experiment)
    manifest = root / "manifest.json"
    original = manifest.read_text()
    for field in (
        "schema_version",
        "schema_profile",
        "condition_features",
        "arrays",
        "artifacts",
        "n_timesteps",
        "source_inventory_signature",
    ):
        payload = json.loads(original)
        payload[field] = False
        manifest.write_text(json.dumps(payload))
        with pytest.raises(ValueError):
            cache.validate_v4_cache_manifest(root, experiment)
    manifest.write_text(original)
    a, b = experiment.data.datasets
    altered = dataclasses.replace(a, scalar_defaults=(("H2", 3.0),))
    data = dataclasses.replace(experiment.data, datasets=(altered, b))
    with pytest.raises(ValueError):
        cache.prepare_v4_cache(dataclasses.replace(experiment, data=data))
    summary = cache.validate_v4_cache_manifest(root, experiment)
    path.write_bytes(b"bad" + path.read_bytes()[3:])
    with pytest.raises(ValueError):
        cache.validate_v4_cache_manifest(
            root, experiment, verify_artifact_hashes=True
        )
    with pytest.raises(ValueError):
        cache.materialize_v4_mmap_bundle(root, summary, root.parent)


def test_runtime_shape_and_disk_check(
    tmp_path: pathlib.Path,
    experiment: config.V4ExperimentConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = experiment.cache_dir
    cache.prepare_v4_cache(experiment)
    summary = cache.validate_v4_cache_manifest(root, experiment)
    wrong = dataclasses.replace(summary, n_runs=7)
    runtime = tmp_path / "runtime"
    with pytest.raises(ValueError):
        cache.materialize_v4_mmap_bundle(root, wrong, runtime)
    assert not list(runtime.iterdir())
    usage = shutil.disk_usage(runtime)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage._replace(free=0))
    with pytest.raises(OSError):
        cache.materialize_v4_mmap_bundle(root, summary, runtime)
    assert not list(runtime.iterdir())


def test_solution_units(experiment: config.V4ExperimentConfig) -> None:

    dataset = experiment.data.datasets[0]
    raw = dataclasses.asdict(dataset)
    raw["input_units"] = "mg_L"
    with pytest.raises(ValueError, match="mol_kgw"):
        config.V4DatasetConfig(**raw)
    object.__setattr__(dataset, "input_units", "mg_L")
    path = pathlib.Path(dataset.path) / "input/1_Input.txt"
    with pytest.raises(ValueError, match="mol_kgw"):
        cache.load_v4_input_parameters(
            path, dataset, contracts.v4_twelve_rock_contract()
        )


@pytest.mark.parametrize(
    "name",
    [
        "trajectories.npy",
        "rocks.npy",
        "runtime_manifest.json",
        "_SUCCESS",
        "bundle.npz",
        "directory",
    ],
)
def test_reject_runtime_drift(
    experiment: config.V4ExperimentConfig, tmp_path: pathlib.Path, name: str
) -> None:
    root = experiment.cache_dir
    source = cache.prepare_v4_cache(experiment)
    summary = cache.validate_v4_cache_manifest(root, experiment)
    bundle, folder = cache.materialize_v4_mmap_bundle(root, summary, tmp_path)
    cache.close_bundle(bundle)
    path = folder / name
    if name == "trajectories.npy":
        values = np.load(path, mmap_mode="r+")
        values[0, 0, 5] = -1.0
        values.flush()
        cache.close_mapping(values)
    elif name == "runtime_manifest.json":
        path.write_text("{}")
    else:
        if name == "bundle.npz":
            path = source
        if name == "directory":
            path = folder
        path.symlink_to(path.rename(tmp_path / "moved"))
    with pytest.raises(ValueError):
        cache.materialize_v4_mmap_bundle(root, summary, tmp_path)


def test_runtime_member_digests(
    experiment: config.V4ExperimentConfig, tmp_path: pathlib.Path
) -> None:
    root = experiment.cache_dir
    cache.prepare_v4_cache(experiment)
    summary = cache.validate_v4_cache_manifest(root, experiment)
    bundle, folder = cache.materialize_v4_mmap_bundle(root, summary, tmp_path)
    cache.close_bundle(bundle)
    record = json.loads((folder / "runtime_manifest.json").read_text())
    assert record["schema_version"] == 1
    assert record["bundle_sha256"] == summary.bundle_sha256
    assert len(record["members"]) == 7
    for path in folder.glob("*.npy"):
        assert record["members"][path.name] == {
            "size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }


def test_changed_bundle_during_extraction(
    experiment: config.V4ExperimentConfig,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = experiment.cache_dir
    source = cache.prepare_v4_cache(experiment)
    summary = cache.validate_v4_cache_manifest(root, experiment)
    runtime = tmp_path / "runtime"
    usage = shutil.disk_usage(tmp_path)
    replacement = tmp_path / "new.npz"
    shutil.copyfile(source, replacement)
    with zipfile.ZipFile(replacement, "a") as archive:
        archive.writestr("unexpected", "extra")

    def swap_bundle(path: pathlib.Path) -> object:
        replacement.replace(source)
        return usage

    monkeypatch.setattr(shutil, "disk_usage", swap_bundle)
    with pytest.raises(ValueError):
        cache.materialize_v4_mmap_bundle(root, summary, runtime)
    assert not list(runtime.iterdir())
    changed = dataclasses.replace(
        summary, bundle_sha256=hashlib.sha256(source.read_bytes()).hexdigest()
    )
    with pytest.raises(ValueError):
        cache.materialize_v4_mmap_bundle(root, changed, runtime)
