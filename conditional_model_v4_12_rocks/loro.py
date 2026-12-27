"""Resume twelve-rock LORO training and combine complete folds.

Reuse v1 fold names, readers, plots, and SQLite tables so the aggregate
has the same meaning as previous experiments.
"""

import csv
import dataclasses
import datetime
import gc
import json
import math
import pathlib
import shutil
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import torch

from conditional_model_v1 import data, plotting, tracking
from conditional_model_v1 import loro as v1
from conditional_model_v4_12_rocks import artifacts, cache, contracts, train
from conditional_model_v4_12_rocks import config as settings

_Reference = dict[str, dict[str, float]]
_Row = dict[str, object]
_Unseen = dict[str, npt.NDArray[np.float64]]
_SPLIT = "leave_one_rock_out"


@dataclasses.dataclass(frozen=True)
class ReusedFold:
    """Identify one compatible run in a previous session."""

    held_out_rock: contracts.RockName
    run_dir: pathlib.Path

    def __post_init__(self) -> None:
        """Reject empty labels or a missing run directory."""
        if not self.held_out_rock.strip() or not self.run_dir.is_dir():
            raise ValueError("A reused fold needs a rock and a run directory.")


def _fold_config(
    config: settings.V4ExperimentConfig, rock: contracts.RockName
) -> settings.V4ExperimentConfig:
    fold = v1.fold_config(config, rock)
    assert isinstance(fold, settings.V4ExperimentConfig)
    return fold


def _fields(value: object, *keys: str) -> _Row:
    """Select K required fields in O(K) time and space."""
    if not isinstance(value, Mapping):
        raise ValueError("Expected a configuration object.")
    return {key: value[key] for key in keys}


def _signature(raw: Mapping[str, object]) -> str:
    """Compare F experiment fields in O(F log F) time and O(F) space."""
    dataset = _fields(
        raw["data"], "schema_profile", "cache_name", "datasets", "split"
    )
    datasets = dataset["datasets"]
    if not isinstance(datasets, (list, tuple)):
        raise ValueError("Expected a dataset sequence.")
    dataset["datasets"] = [
        _fields(d, "name", "rock", "max_runs", "input_units", "scalar_defaults")
        for d in datasets
    ]
    dataset["split"] = _fields(
        dataset["split"], "strategy", "train", "val", "test", "seed"
    )
    signature = {
        "name": raw["name"],
        "data": dataset,
        "model": _fields(raw["model"], "hidden_size", "num_layers", "dropout"),
        "training": _fields(
            raw["training"],
            "epochs",
            "batch_size",
            "learning_rate",
            "weight_decay",
            "grad_clip",
            "seed",
            "scheduler",
        ),
    }
    return json.dumps(signature, sort_keys=True, allow_nan=False)


def _check_error(value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid error metric: {value}")


def _error_rows(path: pathlib.Path) -> list[dict[str, str]]:
    """Read N error rows in O(N) time and space."""
    with path.open(newline="", encoding="utf-8") as source:
        rows: list[dict[str, str]] = list(csv.DictReader(source))
    for row in rows:
        _check_error(float(row["rmse_original"]))
        _check_error(float(row["rmse_normalized"]))
    return rows


def _check_fold(run: pathlib.Path, rock: contracts.RockName) -> None:
    """Check T run errors and F features in O(T + F) time and space."""
    overview = run / "plots" / "rock_overviews"
    for kind in v1.HELD_OUT_OVERVIEW_KINDS:
        name = f"{v1.safe_rock_name(rock)}_{kind}_overview.png"
        if not (overview / name).is_file():
            raise ValueError(f"Missing fold overview: {name}")
    result = v1.read_fold_result(run, rock)
    for value in (
        result.unseen_rmse_mean_original,
        result.unseen_rmse_mean_normalized,
        result.unseen_mae_mean_original,
        result.seen_rmse_mean_original,
        result.seen_rmse_mean_normalized,
        result.best_val_loss,
    ):
        if value is not None:
            _check_error(value)
    features = _error_rows(run / "rock_feature_metrics.csv")
    rows = [row for row in features if row["rock"] == rock]
    errors = _error_rows(run / "run_rmse.csv")
    ids = [row["run_id"] for row in errors if row["rock"] == rock]
    if (
        {row["feature"] for row in rows} != set(data.OUTPUT_FEATURES)
        or len(rows) != len(data.OUTPUT_FEATURES)
        or not ids
        or not all(ids)
        or len(set(ids)) != result.n_test_unseen
        or len(ids) != result.n_test_unseen
        or any(int(row["n_runs"]) != result.n_test_unseen for row in rows)
    ):
        raise ValueError(f"Incomplete fold metrics: {run}")


def _reference(
    path: pathlib.Path | None,
    config: settings.V4ExperimentConfig,
    digest: str,
) -> _Reference:
    """Validate B bytes of results in O(B) time and O(B) worst-case space."""
    if path is None:
        return {}
    report = train.verify_completed_run(path, expected_bundle_sha256=digest)
    if (
        report["held_out_rock"] is not None
        or report["split_strategy"] != "rock_aware_run_level"
    ):
        raise ValueError("Use an all-rock v4 reference run.")
    resolved = artifacts.read_json(path / "resolved_config.json")
    try:
        expected = dataclasses.asdict(config)
        expected["name"] = resolved["name"]
        expected["data"]["split"]["strategy"] = "rock_aware_run_level"
        if _signature(resolved) != _signature(expected):
            raise ValueError("Incompatible v4 reference configuration.")
        reference = v1.load_reference_per_rock(path)
        for rock_metrics in reference.values():
            for value in rock_metrics.values():
                _check_error(value)
        return reference
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError(f"Invalid v4 reference: {path}") from error


def _candidate(
    path: pathlib.Path, expected: dict[contracts.RockName, str], digest: str
) -> ReusedFold | None:
    """Check one candidate without loading its checkpoint into the model."""
    metrics = artifacts.read_json(path / "metrics.json")
    name = metrics.get("held_out_rock")
    if (
        not isinstance(name, str)
        or metrics.get("split_strategy") != _SPLIT
        or metrics.get("schema_profile") != settings.V4_SCHEMA_PROFILE
        or not isinstance(metrics.get("test_unseen"), dict)
        or not metrics["test_unseen"]
    ):
        return None
    rock = contracts.RockName(name)
    if rock not in expected:
        return None
    resolved = artifacts.read_json(path / "resolved_config.json")
    if _signature(resolved) != expected[rock]:
        return None
    train.verify_completed_run(path, expected_bundle_sha256=digest)
    _check_fold(path, rock)
    return ReusedFold(rock, path)


def discover_completed_folds(
    config: settings.V4ExperimentConfig,
    rocks: Sequence[contracts.RockName],
    search_dirs: Sequence[pathlib.Path],
    *,
    bundle_sha256: str,
) -> dict[contracts.RockName, pathlib.Path]:
    """Select the newest complete fold per rock across local and Drive runs.

    For N folders and B bytes of results, time is O(N log N + B).
    Space is O(N + B) in the worst case.

    Args:
        config: The requested model, split, data, and training settings.
        rocks: The rocks to include in this aggregate.
        search_dirs: The roots that contain previous run directories.
        bundle_sha256: The validated cache digest for this session.

    Returns:
        The selected run paths keyed by held-out rock.
    """
    expected = {
        rock: _signature(dataclasses.asdict(_fold_config(config, rock)))
        for rock in rocks
    }
    paths = (
        child
        for root in search_dirs
        if root.is_dir()
        for child in root.iterdir()
        if not child.name.endswith("_loro")
        and not child.name.startswith(".")
        and child.is_dir()
    )
    selected: dict[contracts.RockName, pathlib.Path] = {}
    for path in sorted(paths, key=lambda p: (p.name, str(p)), reverse=True):
        try:
            fold = _candidate(path, expected, bundle_sha256)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
            csv.Error,
        ):
            continue
        if fold is not None:
            selected[fold.held_out_rock] = fold.run_dir
            del expected[fold.held_out_rock]
            if not expected:
                break
    return selected


def _write_json(path: pathlib.Path, values: _Row) -> None:
    path.write_text(
        json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _plots(
    directory: pathlib.Path,
    rows: list[_Row],
    features: list[_Row],
    unseen: _Unseen,
    reference: pathlib.Path | None,
) -> None:
    """Plot K folds and N errors in O(K + N log N) time and O(K + N) space."""
    rocks = tuple(unseen)
    plotting.plot_loro_rock_bars(
        rows=rows,
        path_normalized=directory / "loro_rmse_normalized_by_rock.png",
        path_original=directory / "loro_rmse_original_by_rock.png",
    )
    plotting.plot_loro_feature_heatmap(
        feature_rows=features,
        rocks=rocks,
        output_features=data.OUTPUT_FEATURES,
        path=directory / "loro_unseen_rmse_normalized_heatmap.png",
    )
    plotting.plot_loro_unseen_boxplot(
        unseen=unseen,
        reference=v1.load_reference_run_rmse(reference) or None,
        rocks=rocks,
        path=directory / "loro_unseen_rmse_boxplot.png",
    )


class _Session(NamedTuple):
    root: pathlib.Path
    config: settings.V4ExperimentConfig
    config_path: pathlib.Path
    reference: _Reference
    reference_run_dir: pathlib.Path | None


class _RegistryMirror(tracking.ExperimentTracker):
    """Adapt the v1 registry writer to a read-only run with the Adapter pattern.

    The v1 constructor creates a new run and writes its configuration.
    Bind only the destinations of record_registry for a completed run.
    """

    def __init__(self, run: pathlib.Path, root: pathlib.Path) -> None:
        self.run_dir = run
        self.registry_path = root / "registry.sqlite"
        self.summary_csv_path = root / "summary.csv"

    def _record_summary_csv(self, row: _Row) -> None:
        """Keep one summary per run in O(N) time and O(1) space."""
        if self.summary_csv_path.is_file():
            with self.summary_csv_path.open(
                newline="", encoding="utf-8"
            ) as file:
                if any(
                    r["run_name"] == self.run_dir.name
                    for r in csv.DictReader(file)
                ):
                    return
        super()._record_summary_csv(row)


def _mirror_run(run: pathlib.Path, session: _Session) -> None:
    """Mirror N result rows from the saved run in O(N) time and space."""
    resolved = artifacts.read_json(run / "resolved_config.json")
    name = resolved["name"]
    if not isinstance(name, str):
        raise ValueError(f"Invalid experiment name: {run}")
    with (run / "history.csv").open(newline="", encoding="utf-8") as file:
        history: list[dict[str, float | int]] = [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(file)
        ]
    _RegistryMirror(run, session.root.parent).record_registry(
        dataclasses.replace(session.config, name=name),
        artifacts.read_json(run / "metrics.json"),
        [dict(row) for row in _error_rows(run / "rock_feature_metrics.csv")],
        history,
        [dict(row) for row in _error_rows(run / "run_rmse.csv")],
    )


def _aggregate(
    session: _Session,
    folds: list[v1.LoroFoldResult],
    features: list[_Row],
    unseen: _Unseen,
    details: _Row,
) -> None:
    """Write N per-run errors and K folds in O(N + K) time and space."""
    root = session.root
    v1.write_loro_rock_feature_metrics(
        root / "loro_rock_feature_metrics.csv", features
    )
    v1.write_loro_rock_feature_metrics(
        root / "loro_run_rmse.csv",
        [
            {"held_out_rock": rock, "rmse_normalized": float(error)}
            for rock, errors in unseen.items()
            for error in errors
        ],
    )
    rows: list[_Row] = v1.summary_rows(folds, session.reference)
    _write_json(
        root / "loro_metrics.json",
        {
            **details,
            "loro_name": root.name,
            "folds": rows,
            "reference_per_rock": session.reference,
        },
    )
    tracking.record_loro_folds(
        root.parent / "registry.sqlite",
        loro_name=root.name,
        loro_dir=root,
        folds=[fold.as_row() for fold in folds],
    )
    _plots(root / "plots", rows, features, unseen, session.reference_run_dir)


def _run_folds(
    session: _Session,
    rocks: tuple[contracts.RockName, ...],
    existing: dict[contracts.RockName, pathlib.Path],
) -> tuple[list[v1.LoroFoldResult], list[_Row], _Unseen]:
    """Merge K folds and N errors in O(K² + N) time and O(K + N) space.

    Each missing fold also needs one training run.
    """
    root = session.root
    folds: list[v1.LoroFoldResult] = []
    features: list[_Row] = []
    unseen: _Unseen = {}
    for rock in rocks:
        if rock in existing:
            run = existing[rock]
            _mirror_run(run, session)
            print(f"loro_fold_reused={rock} run_dir={run}", flush=True)
        else:
            print(f"loro_fold_start={rock}", flush=True)
            run = train.run_v4_training(
                config=_fold_config(session.config, rock),
                config_path=session.config_path,
                held_out_rock=rock,
            )
        folds.append(v1.read_fold_result(run, rock))
        features.extend(v1.read_fold_rock_feature_rows(run, rock))
        unseen[rock] = v1.unseen_run_rmse(run, rock)
        v1.copy_held_out_overviews(run, rock, root / "plots" / "rock_overviews")
        v1.write_loro_summary(
            root / "loro_summary.csv", folds, session.reference
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"loro_fold_done={rock}", flush=True)
    return folds, features, unseen


def run_v4_loro(
    *,
    config: settings.V4ExperimentConfig,
    config_path: pathlib.Path,
    held_out_rocks: tuple[contracts.RockName, ...] | None = None,
    reference_run_dir: pathlib.Path | None = None,
    existing_folds_dirs: tuple[pathlib.Path, ...] = (),
) -> pathlib.Path:
    """Run or reuse folds in dataset order with the Facade pattern.

    For K rocks, training takes at most K sequential model fits. Summary
    updates take O(K²) time. Per-run metrics need O(N) space for N runs.

    Args:
        config: The LORO experiment settings.
        config_path: The source YAML file.
        held_out_rocks: Optional subset of configured rocks.
        reference_run_dir: The all-rocks model for comparison.
        existing_folds_dirs: Previous session roots to search.

    Returns:
        The directory with the combined metrics and plots.

    Raises:
        ValueError: The split, rock names, or reference data are invalid.
        OSError: A required file is unavailable.
    """
    if config.data.split.strategy != _SPLIT:
        raise ValueError("Use split.strategy=leave_one_rock_out.")
    rocks = tuple(
        map(
            contracts.RockName,
            v1.resolve_held_out_rocks(config, held_out_rocks),
        )
    )
    manifest = cache.validate_v4_cache_manifest(
        config.cache_dir, config, verify_artifact_hashes=True
    )
    digest = manifest.bundle_sha256
    reference = _reference(reference_run_dir, config, digest)
    existing = discover_completed_folds(
        config, rocks, existing_folds_dirs, bundle_sha256=digest
    )
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root = pathlib.Path(config.run_root) / f"{timestamp}_{config.name}_loro"
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, root / "config.yaml")
    details: _Row = {
        "experiment": config.name,
        "schema_profile": config.data.schema_profile,
        "bundle_sha256": digest,
        "held_out_rocks": rocks,
        "reference_run_dir": str(reference_run_dir)
        if reference_run_dir
        else None,
        "split": dataclasses.asdict(config.data.split),
        "epochs": config.training.epochs,
        "weight_decay": config.training.weight_decay,
    }
    _write_json(root / "loro_config.json", details)
    session = _Session(root, config, config_path, reference, reference_run_dir)
    folds, features, unseen = _run_folds(session, rocks, existing)
    _aggregate(session, folds, features, unseen, details)
    print(f"loro_dir={root}", flush=True)
    return root
