"""Exercise local CLI sessions with a persistent run store."""

import csv
import json
import pathlib
import shutil
import sqlite3
import subprocess
import sys
from unittest import mock

import pytest

from conditional_model_v4_12_rocks import cache, colab_sync, config, train
from conditional_model_v4_12_rocks.tests import synthetic


def _session(
    local: pathlib.Path, store: pathlib.Path, reference: pathlib.Path
) -> pathlib.Path:
    path = synthetic.write_experiment(local, loro=True)
    exp = config.load_v4_config(path)
    saved_cache = store.parent / "saved_cache"
    if saved_cache.exists():
        exp.cache_dir.parent.mkdir(parents=True)
        colab_sync.copy_cache(saved_cache, exp.cache_dir)
    else:
        colab_sync.copy_cache(exp.cache_dir, saved_cache)
    runs = pathlib.Path(exp.run_root)
    runs.mkdir(exist_ok=True)
    command = [
        sys.executable,
        "-u",
        "-m",
        "conditional_model_v4_12_rocks.cli.loro",
        "--config",
        str(path),
        "--existing-folds-dir",
        str(store),
        "--reference-run-dir",
        str(reference),
    ]
    if reference.parent == runs:
        command.extend(["--held-out-rocks", "Calcite"])
    else:
        colab_sync.restore_registries(runs, store)
    result = colab_sync.run_cli_and_publish(
        command, marker="loro_dir", local_run_root=runs, persistent_root=store
    )
    assert result.parent == store
    shutil.rmtree(local)
    return result


def test_two_sessions(tmp_path: pathlib.Path) -> None:
    local, store = tmp_path / "first", tmp_path / "saved"
    path = synthetic.write_experiment(local)
    exp = config.load_v4_config(path)
    cache.prepare_v4_cache(exp)
    run = train.run_v4_training(config=exp, config_path=path)
    saved = colab_sync.publish_run_to_store(run, run.parent, store)
    with pytest.raises(FileExistsError):
        colab_sync.publish_run_to_store(run, run.parent, store)
    first = _session(local, store, run)
    second = _session(tmp_path / "second", store, saved)
    for folder in (first, second):
        for file in ("loro_config.json", "loro_metrics.json"):
            data = json.loads((folder / file).read_text())
            assert data["reference_run_dir"] == str(saved)
            for row in data.get("folds", []):
                assert row["run_dir"] == str(store / row["run_name"])
        _check_paths(folder / "loro_summary.csv", store)
    _check_paths(store / "summary.csv", store)
    with sqlite3.connect(store / "registry.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM runs").fetchone() == (3,)
        rows = db.execute(
            "SELECT f.run_dir, r.run_dir, f.loro_dir FROM loro_folds f "
            "LEFT JOIN runs r USING (run_name)"
        ).fetchall()
        assert len(rows) == 3
        for fold, path, aggregate in rows:
            assert fold == path and pathlib.Path(path).is_dir()
            assert aggregate in (str(first), str(second))
    assert not list(tmp_path.rglob("targets_norm.npy"))


def _check_paths(path: pathlib.Path, store: pathlib.Path) -> None:
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    for row in rows:
        run = store / row["run_name"]
        assert row["run_dir"] == str(run) and run.is_dir()


def test_copy_failure_stops_training(tmp_path: pathlib.Path) -> None:
    path = synthetic.write_experiment(tmp_path)
    exp = config.load_v4_config(path)
    cache.prepare_v4_cache(exp)
    runs = pathlib.Path(exp.run_root)
    store = tmp_path / "saved"
    (runs / "previous").mkdir(parents=True)
    (store / "previous").mkdir(parents=True)
    script = """
import pathlib
import sys
import time
from conditional_model_v1 import training
from conditional_model_v4_12_rocks import config, train

path = pathlib.Path(sys.argv[1])
def wait_for_copy(**kwargs: object) -> None:
    assert len(list(path.parent.rglob("targets_norm.npy"))) == 1
    print("run_dir=" + str(path.parent / "runs/previous"), flush=True)
    time.sleep(60)

training.train_model = wait_for_copy
train.run_v4_training(config=config.load_v4_config(path), config_path=path)
"""
    with pytest.raises(FileExistsError):
        colab_sync.run_cli_and_publish(
            [sys.executable, "-c", script, str(path)],
            marker="run_dir",
            local_run_root=runs,
            persistent_root=store,
        )
    assert not list(tmp_path.rglob("targets_norm.npy"))


def test_timeout_kills_child(tmp_path: pathlib.Path) -> None:
    with mock.patch.object(subprocess, "Popen") as popen:
        child = popen.return_value.__enter__.return_value
        child.stdout = iter(["run_dir=duplicate"])
        child.wait.side_effect = [subprocess.TimeoutExpired("train", 30), -9]
        with (
            mock.patch.object(
                colab_sync, "publish_run_to_store", side_effect=FileExistsError
            ),
            pytest.raises(FileExistsError),
        ):
            colab_sync.run_cli_and_publish(
                ["train"],
                marker="run_dir",
                local_run_root=tmp_path,
                persistent_root=tmp_path,
            )
        child.terminate.assert_called_once()
        child.kill.assert_called_once()
        assert child.wait.call_args_list == [mock.call(timeout=30), mock.call()]


def test_preserve_external_runs(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "local"
    run = root / "aggregate"
    run.mkdir(parents=True)
    store = tmp_path / "saved"
    row = {"run_name": "external", "run_dir": "/elsewhere/external"}
    data = {"folds": [row], "reference_run_dir": "/elsewhere/reference"}
    (run / "loro_metrics.json").write_text(json.dumps(data))
    summary = root / "summary.csv"
    with summary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    with sqlite3.connect(root / "registry.sqlite") as db:
        db.execute("CREATE TABLE runs (run_name TEXT, run_dir TEXT)")
        db.execute("INSERT INTO runs VALUES (:run_name, :run_dir)", row)
    saved = colab_sync.publish_run_to_store(run, root, store)
    assert json.loads((saved / "loro_metrics.json").read_text()) == data
    assert (store / "summary.csv").read_text() == summary.read_text()
    with sqlite3.connect(store / "registry.sqlite") as db:
        assert db.execute("SELECT * FROM runs").fetchone() == tuple(
            row.values()
        )


def test_failed_snapshot_never_publishes(tmp_path: pathlib.Path) -> None:
    root, store = tmp_path / "local", tmp_path / "saved"
    run = root / "completed"
    run.mkdir(parents=True)
    store.mkdir()
    old = store / "registry.sqlite"
    old.write_bytes(b"previous")
    (root / "registry.sqlite").write_bytes(b"broken")
    with pytest.raises(sqlite3.DatabaseError):
        colab_sync.publish_run_to_store(run, root, store)
    assert list(store.iterdir()) == [old]
    assert old.read_bytes() == b"previous"


def test_publish_drops_unpublished_local_rows(tmp_path: pathlib.Path) -> None:
    root, store = tmp_path / "local", tmp_path / "saved"
    fold = root / "fold_1"
    agg = root / "agg_loro"
    fold.mkdir(parents=True)
    agg.mkdir(parents=True)
    (root / "fold_2").mkdir()
    summary = root / "summary.csv"
    rows = [
        {"run_name": "fold_1", "run_dir": str(fold)},
        {"run_name": "fold_2", "run_dir": str(root / "fold_2")},
        {"run_name": "external", "run_dir": "/elsewhere/external"},
    ]
    with summary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["run_name", "run_dir"])
        writer.writeheader()
        writer.writerows(rows)
    with sqlite3.connect(root / "registry.sqlite") as db:
        db.execute("CREATE TABLE runs (run_name TEXT, run_dir TEXT)")
        db.executemany(
            "INSERT INTO runs VALUES (:run_name, :run_dir)",
            rows,
        )
        db.execute("CREATE TABLE epoch_history (run_name TEXT, epoch INTEGER)")
        db.executemany(
            "INSERT INTO epoch_history VALUES (?, ?)",
            [("fold_1", 1), ("fold_2", 1), ("external", 1)],
        )
        db.execute(
            "CREATE TABLE loro_folds ("
            "loro_name TEXT, run_name TEXT, run_dir TEXT, loro_dir TEXT)"
        )
        db.executemany(
            "INSERT INTO loro_folds VALUES (?, ?, ?, ?)",
            [
                ("agg_loro", "fold_1", str(fold), str(agg)),
                (
                    "ext_loro",
                    "external",
                    "/elsewhere/external",
                    "/elsewhere/ext_loro",
                ),
            ],
        )
    colab_sync.publish_run_to_store(fold, root, store)
    with (store / "summary.csv").open() as stream:
        saved_csv = list(csv.DictReader(stream))
    assert saved_csv == [
        {"run_name": "fold_1", "run_dir": str(store / "fold_1")},
        {"run_name": "external", "run_dir": "/elsewhere/external"},
    ]
    with sqlite3.connect(store / "registry.sqlite") as db:
        assert db.execute(
            "SELECT run_name, run_dir FROM runs ORDER BY run_name"
        ).fetchall() == [
            ("external", "/elsewhere/external"),
            ("fold_1", str(store / "fold_1")),
        ]
        assert db.execute(
            "SELECT run_name FROM epoch_history ORDER BY run_name"
        ).fetchall() == [("external",), ("fold_1",)]
        assert db.execute(
            "SELECT loro_name, run_dir, loro_dir FROM loro_folds"
        ).fetchall() == [
            ("ext_loro", "/elsewhere/external", "/elsewhere/ext_loro")
        ]
    colab_sync.publish_run_to_store(agg, root, store)
    with sqlite3.connect(store / "registry.sqlite") as db:
        assert db.execute(
            "SELECT loro_name, run_dir, loro_dir FROM loro_folds "
            "ORDER BY loro_name"
        ).fetchall() == [
            ("agg_loro", str(store / "fold_1"), str(store / "agg_loro")),
            ("ext_loro", "/elsewhere/external", "/elsewhere/ext_loro"),
        ]


def _write_stage_aggregate(
    store: pathlib.Path,
    name: str,
    digest: str,
    values: dict[str, float],
) -> None:
    folder = store / name
    folder.mkdir(parents=True)
    (folder / "loro_metrics.json").write_text(
        json.dumps({"bundle_sha256": digest})
    )
    with (folder / "loro_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["held_out_rock", "unseen_rmse_mean_normalized"],
        )
        writer.writeheader()
        for rock, value in values.items():
            writer.writerow(
                {
                    "held_out_rock": rock,
                    "unseen_rmse_mean_normalized": value,
                }
            )


def test_stage_comparisons_filter_by_bundle_sha256(
    tmp_path: pathlib.Path,
) -> None:
    digest_a = "a" * 64
    digest_b = "b" * 64
    _write_stage_aggregate(
        tmp_path,
        "20260101_000001_twelve_rocks_loro_v4_loro",
        digest_a,
        {"Calcite": 0.4, "Haymana": 0.5},
    )
    _write_stage_aggregate(
        tmp_path,
        "20260101_000002_twelve_rocks_loro_v4_wd_1e-4_loro",
        digest_b,
        {"Calcite": 9.9, "Haymana": 9.9},
    )
    only_a = colab_sync.load_stage_comparisons(
        tmp_path, bundle_sha256=digest_a, rock_count=2
    )
    assert only_a == {"wd_0": {"Calcite": 0.4, "Haymana": 0.5}}
    _write_stage_aggregate(
        tmp_path,
        "20260101_000001_twelve_rocks_loro_v4_wd_1e-4_loro",
        digest_a,
        {"Calcite": 0.3, "Haymana": 0.45},
    )
    both = colab_sync.load_stage_comparisons(
        tmp_path, bundle_sha256=digest_a, rock_count=2
    )
    assert both == {
        "wd_0": {"Calcite": 0.4, "Haymana": 0.5},
        "wd_1e-4": {"Calcite": 0.3, "Haymana": 0.45},
    }
