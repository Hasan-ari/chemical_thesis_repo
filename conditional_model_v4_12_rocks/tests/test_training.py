"""Use the v1 scaler and trainer to check the v4 training boundary."""

import csv
import dataclasses
import hashlib
import json
import os
import pathlib
import shutil
import signal
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from conditional_model_v1 import plotting, preprocessing, training
from conditional_model_v4_12_rocks import cache, config, contracts, loro, train
from conditional_model_v4_12_rocks.tests import synthetic


def test_reference_training(tmp_path: pathlib.Path) -> None:
    path = synthetic.write_experiment(tmp_path)
    experiment = config.load_v4_config(path)
    cache.prepare_v4_cache(experiment)
    run = train.run_v4_training(config=experiment, config_path=path)
    assert not list(tmp_path.rglob("targets_norm.npy"))
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["x_shape"] == [8, 3, 69]
    assert metrics["y_shape"] == [8, 3, 26]
    assert metrics["n_train_runs"] == 4
    assert metrics["schema_profile"] == "v4_12_rocks"
    assert metrics["test_unseen"] is None
    digest = cache.validate_v4_cache_manifest(
        experiment.cache_dir, experiment
    ).bundle_sha256
    assert metrics["bundle_sha256"] == digest
    receipt = json.loads((run / "run_complete.json").read_text())
    assert receipt["schema_version"] == 1
    assert receipt["schema_profile"] == "v4_12_rocks"
    assert receipt["split_strategy"] == "rock_aware_run_level"
    assert receipt["held_out_rock"] is None
    assert receipt["bundle_sha256"] == digest
    for name, info in receipt["artifacts"].items():
        assert info == _stamp(run / name)
    assert len(list((run / "plots/rock_overviews").glob("*.png"))) == 6
    assert set(metrics["per_rock"]) == {"Calcite", "Haymana"}
    assert (run / "checkpoints/best.pt").is_file()
    assert (run / "feature_metrics.csv").is_file()
    with np.load(run / "eval_predictions.npz", allow_pickle=False) as result:
        assert result["y_pred"].shape == (2, 3, 26)
        assert result["eval_split"].tolist() == ["test"]


def test_interrupted_training(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = synthetic.write_experiment(tmp_path)
    experiment = config.load_v4_config(path)
    cache.prepare_v4_cache(experiment)

    before = signal.getsignal(signal.SIGTERM)
    runtime = experiment.cache_dir.parent / ".runtime/training"
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    assert dead.wait() == 0
    for pid in (dead.pid, os.getpid()):
        folder = runtime / str(pid)
        folder.mkdir(parents=True)
        (folder / "pid").write_text(str(pid))
    orphan = runtime / str(dead.pid) / "targets_norm.npy"
    orphan.touch()

    def interrupt(**kwargs: object) -> None:
        assert not orphan.exists()
        assert (runtime / str(os.getpid())).exists()
        (target,) = tmp_path.rglob("targets_norm.npy")
        assert int((target.parent / "pid").read_text()) == os.getpid()
        assert signal.getsignal(signal.SIGTERM) != before
        raise RuntimeError("stop")

    monkeypatch.setattr(training, "train_model", interrupt)
    with pytest.raises(RuntimeError, match="stop"):
        train.run_v4_training(config=experiment, config_path=path)
    assert not list(tmp_path.rglob("targets_norm.npy"))
    assert not list(tmp_path.rglob("run_complete.json"))
    assert signal.getsignal(signal.SIGTERM) == before


def _discover(
    exp: config.V4ExperimentConfig,
    rocks: tuple[contracts.RockName, ...] | list[contracts.RockName],
    roots: list[pathlib.Path],
) -> dict[contracts.RockName, pathlib.Path]:
    digest = cache.validate_v4_cache_manifest(exp.cache_dir, exp).bundle_sha256
    return loro.discover_completed_folds(
        exp, rocks, roots, bundle_sha256=digest
    )


def test_resume_and_merge(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = synthetic.write_experiment(tmp_path, loro=True)
    exp = config.load_v4_config(path)
    cache.prepare_v4_cache(exp)
    rocks = tuple(item.rock for item in exp.data.datasets)
    first = rocks[0]
    one = loro.run_v4_loro(
        config=exp, config_path=path, held_out_rocks=(first,)
    )
    old = _discover(exp, rocks, [one.parent])
    assert list(old) == [first]
    prep = preprocessing.PreprocessorBundle.load(
        old[first] / "preprocessors.pkl"
    )
    assert prep.condition_scaler.scaler.mean_[10] == 2.0
    assert not list(tmp_path.rglob("targets_norm.npy"))
    capsys.readouterr()
    resumed = dataclasses.replace(
        exp,
        run_root=str(tmp_path / "new"),
        training=dataclasses.replace(exp.training, preprocessing_chunk_runs=1),
    )
    two = loro.run_v4_loro(
        config=resumed,
        config_path=path,
        held_out_rocks=rocks[::-1],
        existing_folds_dirs=(tmp_path / "missing", one.parent),
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == f"loro_dir={two}"
    assert sum(line.startswith("run_dir=") for line in lines) == 1
    assert f"loro_fold_reused=Calcite run_dir={old[first]}" in lines
    with (two / "loro_summary.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert [r["held_out_rock"] for r in rows] == list(rocks)
    assert rows[0]["run_dir"] == str(old[first])
    assert len((two / "loro_run_rmse.csv").read_text().splitlines()) == 9
    assert len(list((two / "plots").glob("*.png"))) == 4
    assert len(list((two / "plots/rock_overviews").glob("*.png"))) == 6
    with sqlite3.connect(two.parent / "registry.sqlite") as db:
        assert db.execute("SELECT count(*) FROM loro_folds").fetchone() == (2,)
        _check_mirror(db, old[first])
    _check_resume_contract(exp, old[first], first)


def _check_mirror(db: sqlite3.Connection, run: pathlib.Path) -> None:
    assert db.execute(
        "SELECT COUNT(*) FROM loro_folds LEFT JOIN runs USING (run_name) "
        "WHERE runs.run_name IS NULL"
    ).fetchone() == (0,)
    for table, source in (
        ("rock_feature_metrics", "rock_feature_metrics.csv"),
        ("epoch_history", "history.csv"),
        ("run_rmse", "run_rmse.csv"),
    ):
        count = len((run / source).read_text().splitlines()) - 1
        assert db.execute(
            f"SELECT COUNT(*) FROM {table} WHERE run_name = ?", (run.name,)
        ).fetchone() == (count,)


def _stamp(path: pathlib.Path) -> dict[str, object]:
    return {
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _restamp(path: pathlib.Path) -> None:
    receipt = path.parent / "run_complete.json"
    record = json.loads(receipt.read_text())
    record["artifacts"][path.name] = _stamp(path)
    receipt.write_text(json.dumps(record))


def _check_resume_contract(
    exp: config.V4ExperimentConfig, run: pathlib.Path, rock: contracts.RockName
) -> None:
    newer = run.parent / "29990101_000000_newer"
    shutil.copytree(run, newer)
    settings = newer / "resolved_config.json"
    payload = json.loads(settings.read_text())
    payload["data"]["datasets"][0]["path"] = "/other"
    payload["training"]["num_workers"] = 9
    settings.write_text(json.dumps(payload))
    _restamp(settings)
    assert _discover(exp, [rock], [run.parent])[rock] == newer
    altered = dataclasses.replace(
        exp, training=dataclasses.replace(exp.training, weight_decay=0.0001)
    )
    assert not _discover(altered, [rock], [run.parent])
    payload["data"]["datasets"][0]["scalar_defaults"] = []
    settings.write_text(json.dumps(payload))
    _restamp(settings)
    assert _discover(exp, [rock], [run.parent])[rock] == run
    shutil.copy2(run / "resolved_config.json", settings)
    _restamp(settings)
    metrics = newer / "metrics.json"
    values = json.loads(metrics.read_text())
    values["best_val_loss"] = float("nan")
    metrics.write_text(json.dumps(values))
    _restamp(metrics)
    assert _discover(exp, [rock], [run.parent])[rock] == run
    settings.write_text("{")
    (run / "checkpoints/best.pt").unlink()
    assert not _discover(exp, [rock], [run.parent])


@pytest.fixture(scope="module")
def fold(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    root = tmp_path_factory.mktemp("fold")
    path = synthetic.write_experiment(root, loro=True)
    experiment = config.load_v4_config(path)
    cache.prepare_v4_cache(experiment)
    rock = experiment.data.datasets[0].rock
    loro.run_v4_loro(
        config=experiment, config_path=path, held_out_rocks=(rock,)
    )
    return next((root / "runs").glob("*_Calcite"))


def _selected(run: pathlib.Path, exp: config.V4ExperimentConfig) -> bool:
    rock = exp.data.datasets[0].rock
    return bool(_discover(exp, [rock], [run.parent]))


@pytest.mark.parametrize(
    "name",
    [
        "run_complete.json",
        "preprocessors.pkl",
        "eval_predictions.npz",
        "checkpoints/best.pt",
        "resolved_config.json",
        "metrics.json",
        "history.csv",
        "rock_feature_metrics.csv",
        "run_rmse.csv",
        "plots/rock_overviews/Calcite_mean_overview.png",
    ],
)
def test_reject_damaged_fold(
    fold: pathlib.Path, tmp_path: pathlib.Path, name: str
) -> None:
    exp = config.load_v4_config(fold / "config.yaml")
    run = shutil.copytree(fold, tmp_path / fold.name)
    assert _selected(run, exp)
    path = run / name
    original = path.rename(tmp_path / "old")
    path.symlink_to(original)
    assert not _selected(run, exp)
    path.unlink()
    assert not _selected(run, exp)
    path.write_bytes(b"x")
    assert not _selected(run, exp)
    path.write_bytes(b"x" * original.stat().st_size)
    assert not _selected(run, exp)


@pytest.mark.parametrize(
    ("name", "key", "value"),
    [
        ("run_rmse.csv", "run_id", "duplicate"),
        ("run_rmse.csv", "rmse_original", "inf"),
        ("run_rmse.csv", "rmse_normalized", "-1"),
        ("rock_feature_metrics.csv", "rmse_original", "-1"),
        ("rock_feature_metrics.csv", "rmse_normalized", "-1"),
    ],
)
def test_reject_invalid_errors_with_valid_hash(
    fold: pathlib.Path,
    tmp_path: pathlib.Path,
    name: str,
    key: str,
    value: str,
) -> None:
    run = shutil.copytree(fold, tmp_path / fold.name)
    path = run / name
    with path.open() as source:
        rows = list(csv.DictReader(source))
    held = [row for row in rows if row["rock"] == "Calcite"]
    held[-1][key] = held[0][key] if key == "run_id" else value
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _restamp(path)
    assert not _selected(run, config.load_v4_config(run / "config.yaml"))


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("test_unseen", "rmse_mean_original"),
        ("test_unseen", "rmse_mean_normalized"),
        ("test_unseen", "mae_mean_original"),
        ("test_seen", "rmse_mean_original"),
        ("test_seen", "rmse_mean_normalized"),
        ("", "best_val_loss"),
    ],
)
def test_reject_negative_metrics(
    fold: pathlib.Path, tmp_path: pathlib.Path, section: str, key: str
) -> None:
    run = shutil.copytree(fold, tmp_path / fold.name)
    path = run / "metrics.json"
    values = json.loads(path.read_text())
    block = values[section] if section else values
    block[key] = -1
    path.write_text(json.dumps(values))
    _restamp(path)
    assert not _selected(run, config.load_v4_config(run / "config.yaml"))


def test_new_bundle_under_same_name(
    fold: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    path = synthetic.write_experiment(tmp_path, loro=True)
    exp = config.load_v4_config(path)
    (tmp_path / "Calcite/output/1_output.txt").write_text(synthetic.table("9"))
    cache.prepare_v4_cache(exp)
    assert not _selected(fold, exp)


def test_mismatched_reference(
    fold: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    path = synthetic.write_experiment(tmp_path)
    ref = config.load_v4_config(path)
    cache.prepare_v4_cache(ref)
    ref = dataclasses.replace(
        ref, training=dataclasses.replace(ref.training, weight_decay=0.0001)
    )
    run = train.run_v4_training(config=ref, config_path=path)
    path = synthetic.write_experiment(tmp_path, loro=True)
    exp = config.load_v4_config(path)
    with pytest.raises(ValueError):
        loro.run_v4_loro(
            config=exp,
            config_path=path,
            reference_run_dir=run,
            held_out_rocks=(exp.data.datasets[0].rock,),
            existing_folds_dirs=(fold.parent,),
        )
    assert not list(run.parent.glob("*_loro"))


@pytest.mark.parametrize(
    "field", ["schema_version", "schema_profile", "bundle_sha256", "artifacts"]
)
def test_verify_receipt(
    fold: pathlib.Path, tmp_path: pathlib.Path, field: str
) -> None:
    run = shutil.copytree(fold, tmp_path / fold.name)
    exp = config.load_v4_config(run / "config.yaml")
    digest = cache.validate_v4_cache_manifest(exp.cache_dir, exp).bundle_sha256
    train.verify_completed_run(run, expected_bundle_sha256=digest)
    path = run / "run_complete.json"
    record = json.loads(path.read_text())
    if field == "artifacts":
        del record[field]["history.csv"]
    else:
        record[field] = True
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        train.verify_completed_run(run, expected_bundle_sha256=digest)


def test_plot_failure_does_not_publish_fold(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = synthetic.write_experiment(tmp_path, loro=True)
    exp = config.load_v4_config(path)
    cache.prepare_v4_cache(exp)

    def fail(**kwargs: object) -> None:
        raise OSError("plot failure")

    monkeypatch.setattr(plotting, "plot_rmse_boxplots", fail)
    with pytest.raises(OSError, match="plot failure"):
        loro.run_v4_loro(config=exp, config_path=path)
    run = next((tmp_path / "runs").glob("*_Calcite"))
    assert (run / "metrics.json").exists()
    assert not (run / "run_complete.json").exists()
    assert not _selected(run, exp)


def test_reused_loro_verifies_bundle_sha256(
    fold: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    path = synthetic.write_experiment(tmp_path, loro=True)
    exp = config.load_v4_config(path)
    cache.prepare_v4_cache(exp)
    bundle = exp.cache_dir / "bundle.npz"
    raw = bytearray(bundle.read_bytes())
    raw[-1] ^= 0xFF
    bundle.write_bytes(raw)
    with pytest.raises(ValueError, match="SHA-256"):
        loro.run_v4_loro(
            config=exp,
            config_path=path,
            held_out_rocks=(exp.data.datasets[0].rock,),
            existing_folds_dirs=(fold.parent,),
        )


def test_loro_records_bundle_sha256_and_rejects_negative_reference(
    fold: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    ref_path = synthetic.write_experiment(tmp_path)
    ref_cfg = config.load_v4_config(ref_path)
    cache.prepare_v4_cache(ref_cfg)
    digest = cache.validate_v4_cache_manifest(
        ref_cfg.cache_dir, ref_cfg
    ).bundle_sha256
    ref = train.run_v4_training(config=ref_cfg, config_path=ref_path)
    loro_path = synthetic.write_experiment(tmp_path, loro=True)
    loro_cfg = config.load_v4_config(loro_path)
    agg = loro.run_v4_loro(
        config=loro_cfg,
        config_path=loro_path,
        held_out_rocks=(loro_cfg.data.datasets[0].rock,),
        reference_run_dir=ref,
        existing_folds_dirs=(fold.parent,),
    )
    for name in ("loro_config.json", "loro_metrics.json"):
        assert json.loads((agg / name).read_text())["bundle_sha256"] == digest
    metrics_path = ref / "metrics.json"
    values = json.loads(metrics_path.read_text())
    values["per_rock"]["Calcite"]["rmse_mean_normalized"] = -5.0
    metrics_path.write_text(json.dumps(values))
    _restamp(metrics_path)
    with pytest.raises(ValueError, match="Invalid error metric"):
        loro.run_v4_loro(
            config=loro_cfg,
            config_path=loro_path,
            held_out_rocks=(loro_cfg.data.datasets[0].rock,),
            reference_run_dir=ref,
            existing_folds_dirs=(fold.parent,),
        )
