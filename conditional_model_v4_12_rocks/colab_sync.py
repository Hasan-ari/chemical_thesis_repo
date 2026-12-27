"""Publish local training results and their registry paths to one store."""

import contextlib
import csv
import json
import math
import pathlib
import shutil
import sqlite3
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from typing import Literal

from conditional_model_v4_12_rocks import artifacts


def restore_registries(
    local_run_root: pathlib.Path, persistent_root: pathlib.Path
) -> None:
    """Restore missing local registries in O(B) time with a fixed buffer.

    Args:
        local_run_root: The existing local run directory.
        persistent_root: The store with B registry bytes.

    Raises:
        OSError: A copy fails.
    """
    for name in _REGISTRIES:
        source = persistent_root / name
        target = local_run_root / name
        if source.is_file() and not target.exists():
            with tempfile.TemporaryDirectory(dir=local_run_root) as temporary:
                staged = pathlib.Path(temporary) / name
                shutil.copy2(source, staged)
                staged.replace(target)


@contextlib.contextmanager
def _stage(
    source: pathlib.Path, target: pathlib.Path
) -> Iterator[pathlib.Path]:
    """Publish B bytes in O(B) time and O(B) temporary disk space."""
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(
        dir=target.parent, prefix=".copy-"
    ) as folder:
        staging = pathlib.Path(folder) / "payload"
        shutil.copytree(source, staging)
        yield staging
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        staging.rename(target)


def copy_cache(source: pathlib.Path, target: pathlib.Path) -> None:
    """Copy B cache bytes in O(B) time and O(B) disk space.

    Args:
        source: The verified cache directory.
        target: The new directory on the destination file system.

    Raises:
        FileExistsError: The target already exists.
        OSError: The copy fails.
    """
    with _stage(source, target):
        pass


def _paths(root: pathlib.Path, target: pathlib.Path) -> dict[str, str]:
    """Index N published folders and the staged run in O(N) time and space."""
    paths = {
        folder.name: str(folder)
        for folder in root.iterdir()
        if not folder.name.startswith(".") and folder.is_dir()
    }
    paths[target.name] = str(target)
    return paths


def _rewrite_json(path: pathlib.Path, paths: dict[str, str]) -> None:
    """Relocate N fold and reference paths in O(N) time and space."""
    data = artifacts.read_json(path)
    folds = data.get("folds", [])
    if not isinstance(folds, list):
        raise ValueError(f"Invalid fold list: {path}")
    for row in [data, *folds]:
        if not isinstance(row, dict):
            raise ValueError(f"Invalid fold record: {path}")
        for key in ("run_dir", "reference_run_dir"):
            value = row.get(key)
            if isinstance(value, str) and value:
                row[key] = paths.get(pathlib.Path(value).name, value)
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _unpublished_local(
    raw_path: object,
    name: object,
    local_root: pathlib.Path,
    paths: dict[str, str],
) -> bool:
    """Identify one local run folder not yet in the persistent store."""
    if not isinstance(raw_path, str) or not raw_path:
        return False
    if isinstance(name, str) and name in paths:
        return False
    resolved = pathlib.Path(raw_path).resolve()
    return resolved != local_root and resolved.is_relative_to(local_root)


def _rewrite_csv(
    source: pathlib.Path,
    target: pathlib.Path,
    paths: dict[str, str],
    local_root: pathlib.Path | None = None,
) -> None:
    """Relocate N summary rows in O(N) time and O(1) extra memory."""
    with (
        source.open(encoding="utf-8", newline="") as stream,
        target.open("w", encoding="utf-8", newline="") as output,
    ):
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {source}")
        writer = csv.DictWriter(output, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            name = row.get("run_name") or pathlib.Path(row["run_dir"]).name
            if local_root is not None and _unpublished_local(
                row["run_dir"], name, local_root, paths
            ):
                continue
            row["run_dir"] = paths.get(name, row["run_dir"])
            writer.writerow(row)


def _prune_unpublished_runs(db: sqlite3.Connection, tables: set[str]) -> None:
    """Remove unpublished local runs from N SQLite rows in O(N) time."""
    dropped = [
        row[0]
        for row in db.execute(
            "SELECT run_name FROM runs "
            "WHERE unpublished_local(run_name, run_dir) = 1"
        ).fetchall()
    ]
    if not dropped:
        return
    marks = ", ".join("?" for _ in dropped)
    for table in (
        "runs",
        "epoch_history",
        "rock_feature_metrics",
        "run_rmse",
    ):
        if table in tables:
            db.execute(
                f"DELETE FROM {table} WHERE run_name IN ({marks})",
                dropped,
            )


def _snapshot(
    source: pathlib.Path,
    target: pathlib.Path,
    paths: dict[str, str],
    local_root: pathlib.Path,
) -> None:
    """Copy B database bytes and update N rows in O(B + N) time.

    Use O(B) local disk space. Keep SQLite locks off the persistent store.
    """
    with tempfile.TemporaryDirectory() as temporary:
        local = pathlib.Path(temporary) / target.name
        with (
            contextlib.closing(sqlite3.connect(source)) as original,
            contextlib.closing(sqlite3.connect(local)) as db,
            db,
        ):
            original.backup(db)
            tables = {
                r[0] for r in db.execute("SELECT name FROM sqlite_master")
            }
            db.create_function("stored_path", 2, paths.get)
            db.create_function(
                "unpublished_local",
                2,
                lambda name, path: int(
                    _unpublished_local(path, name, local_root, paths)
                ),
            )
            if "loro_folds" in tables:
                db.execute(
                    "DELETE FROM loro_folds WHERE "
                    "unpublished_local(loro_name, loro_dir) = 1 "
                    "OR unpublished_local(run_name, run_dir) = 1"
                )
                db.execute(
                    "UPDATE loro_folds SET "
                    "run_dir = stored_path(run_name, run_dir), "
                    "loro_dir = stored_path(loro_name, loro_dir)"
                )
            if "runs" in tables:
                _prune_unpublished_runs(db, tables)
                db.execute(
                    "UPDATE runs SET run_dir = stored_path(run_name, run_dir)"
                )
        shutil.copy2(local, target)


_REGISTRIES = {"summary.csv": _rewrite_csv, "registry.sqlite": _snapshot}


def publish_run_to_store(
    local_run_dir: pathlib.Path,
    local_run_root: pathlib.Path,
    persistent_root: pathlib.Path,
) -> pathlib.Path:
    """Publish a run and replace each registry after all copies succeed.

    For B bytes and N folders, time is O(B + N). Disk space is O(B).
    RAM is O(N) plus the size of the aggregate JSON.
    The run directory appears first.

    Args:
        local_run_dir: The completed run or aggregate.
        local_run_root: The directory with the local registries.
        persistent_root: The destination shared across sessions.

    Returns:
        The new persistent run directory.

    Raises:
        FileExistsError: The run already exists.
        ValueError: A summary has an invalid format.
        OSError: A copy fails.
        sqlite3.Error: The registry backup fails.
    """
    persistent_root.mkdir(parents=True, exist_ok=True)
    target = persistent_root / local_run_dir.name
    paths = _paths(persistent_root, target)
    local_root = local_run_root.resolve()
    with tempfile.TemporaryDirectory(
        dir=persistent_root, prefix=".sync-"
    ) as tmp:
        stage = pathlib.Path(tmp)
        with _stage(local_run_dir, target) as run:
            for name in ("loro_config.json", "loro_metrics.json"):
                if (run / name).is_file():
                    _rewrite_json(run / name, paths)
            summary = "loro_summary.csv"
            if (run / summary).is_file():
                _rewrite_csv(local_run_dir / summary, run / summary, paths)
            for name, publish in _REGISTRIES.items():
                source = local_run_root / name
                if source.is_file():
                    publish(source, stage / name, paths, local_root)
        for file in stage.iterdir():
            file.replace(persistent_root / file.name)
    print("Copied", target, flush=True)
    return target


def _read_stage_summary(
    summary: pathlib.Path, *, bundle_sha256: str, rock_count: int
) -> dict[str, float] | None:
    """Read one stage summary matching the bundle digest in O(K) time."""
    try:
        meta = artifacts.read_json(summary.parent / "loro_metrics.json")
    except (OSError, ValueError):
        return None
    if meta.get("bundle_sha256") != bundle_sha256:
        return None
    try:
        with summary.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        values: dict[str, float] = {}
        for row in rows:
            rock = row["held_out_rock"]
            error = float(row["unseen_rmse_mean_normalized"])
            if not rock or not math.isfinite(error) or error < 0:
                return None
            values[rock] = error
    except (OSError, KeyError, TypeError, ValueError, csv.Error):
        return None
    if len(rows) != rock_count or len(values) != rock_count:
        return None
    return values


def load_stage_comparisons(
    persistent_root: pathlib.Path,
    *,
    bundle_sha256: str,
    rock_count: int,
) -> dict[str, dict[str, float]]:
    """Find the newest complete stage summaries for one bundle digest.

    For A archives and K rocks, time is O(A log A + A*K). Space is O(A + K).

    Args:
        persistent_root: The shared run directory.
        bundle_sha256: The validated cache digest to match.
        rock_count: The required number of unique held-out rocks.

    Returns:
        Mean normalized unseen RMSE per rock keyed by stage label.

    Raises:
        ValueError: The digest or rock count is invalid.
    """
    digest = artifacts.digest(bundle_sha256)
    if rock_count < 1:
        raise ValueError("Specify a positive rock_count.")
    comparisons: dict[str, dict[str, float]] = {}
    for label, ending in (("wd_0", ""), ("wd_1e-4", "_wd_1e-4")):
        pattern = f"*_twelve_rocks_loro_v4{ending}_loro/loro_summary.csv"
        for summary in sorted(persistent_root.glob(pattern), reverse=True):
            values = _read_stage_summary(
                summary, bundle_sha256=digest, rock_count=rock_count
            )
            if values is not None:
                comparisons[label] = values
                break
    return comparisons


def run_cli_and_publish(
    command: Sequence[str],
    *,
    marker: Literal["run_dir", "loro_dir"],
    local_run_root: pathlib.Path,
    persistent_root: pathlib.Path,
) -> pathlib.Path:
    """Stream L output lines in O(L) time plus the cost of each publication.

    Keep one line and one result path in memory between publications.

    Args:
        command: The training CLI and its arguments.
        marker: The requested result type.
        local_run_root: The directory with the local registries.
        persistent_root: The destination shared across sessions.

    Returns:
        The last published path for the requested marker.

    Raises:
        RuntimeError: The CLI fails or omits the requested marker.
        OSError: The process or a copy fails.
        ValueError: A result file is invalid.
        sqlite3.Error: The registry backup fails.
    """
    result = None
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as process:
        try:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                key, separator, value = line.strip().partition("=")
                if separator and key in ("run_dir", "loro_dir"):
                    saved = publish_run_to_store(
                        pathlib.Path(value), local_run_root, persistent_root
                    )
                    if key == marker:
                        result = saved
            if process.wait():
                raise RuntimeError("The training command failed.")
            if result is None:
                raise RuntimeError(f"Missing completion message for {marker}.")
            return result
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
