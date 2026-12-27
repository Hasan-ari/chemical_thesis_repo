"""Train one reference model or one held-out fold.

Reuse the v1 split, scalers, LSTM, trainer, metrics, plots, and tracker.
This keeps their definitions identical across the two feature contracts.
"""

import contextlib
import json
import os
import pathlib
import shutil
import signal
import tempfile
import threading
import types
from collections.abc import Iterator
from typing import Literal, NamedTuple, TypedDict

import numpy as np
import numpy.typing as npt
import torch
import torch.utils.data

from conditional_model_v1 import (
    data,
    metrics,
    models,
    plotting,
    preprocessing,
    splitting,
    tracking,
    training,
)
from conditional_model_v4_12_rocks import artifacts, cache, contracts
from conditional_model_v4_12_rocks import config as settings

_Array = npt.NDArray[np.float32]
_Indices = npt.NDArray[np.int64]
_Loader = torch.utils.data.DataLoader[tuple[torch.Tensor, torch.Tensor]]
_History = list[dict[str, float | int]]


class _Run(NamedTuple):
    config: settings.V4ExperimentConfig
    tracker: tracking.ExperimentTracker
    bundle: data.TrajectoryBundle
    split: splitting.RunSplit
    held_out: contracts.RockName | None
    device: torch.device
    bundle_sha256: str


class _Inputs(NamedTuple):
    conditions: _Array
    days: _Array
    targets: pathlib.Path


class _Predictions(TypedDict):
    y_true: _Array
    y_pred: _Array
    y_true_norm: _Array
    y_pred_norm: _Array


def _fit_scalers(run: _Run) -> preprocessing.PreprocessorBundle:
    """Fit only training runs in O(R*T) time and O(chunk_runs*T) space."""
    bundle = run.bundle
    chunk = run.config.training.preprocessing_chunk_runs
    logs = tuple(
        i
        for i, name in enumerate(bundle.output_features)
        if name in data.LOG_OUTPUT_FEATURES
    )
    conditions = preprocessing.ConditionScaler().fit_indexed(
        bundle.conditions, run.split.train, chunk_runs=chunk
    )
    outputs = preprocessing.OutputScaler(log_feature_indices=logs).fit_indexed(
        bundle.trajectories, run.split.train, chunk_runs=chunk
    )
    scalers = preprocessing.PreprocessorBundle(
        conditions,
        outputs,
        float(bundle.time_axis.mean()),
        float(bundle.time_axis.std()),
    )
    scalers.save(run.tracker.run_dir / "preprocessors.pkl")
    return scalers


@contextlib.contextmanager
def _loader(
    run: _Run,
    inputs: _Inputs,
    indices: _Indices,
    *,
    stage: Literal["train", "val", "eval"],
) -> Iterator[_Loader]:
    """Build batches of (B, T, 69) inputs and (B, T, 26) outputs.

    Each pass takes O(R*T) time and O(R + B*T) space per worker.
    """
    params = run.config.training
    dataset = data.IndexedTrajectoryDataset(
        conditions_norm=inputs.conditions,
        time_norm=inputs.days,
        targets_path=inputs.targets,
        indices=indices,
    )
    offset = {"train": 0, "val": 1, "eval": 2}[stage]
    try:
        loader: _Loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=params.batch_size,
            shuffle=stage == "train",
            num_workers=params.num_workers,
            pin_memory=run.device.type == "cuda",
            generator=torch.Generator().manual_seed(params.seed + offset),
            persistent_workers=bool(params.num_workers and stage != "eval"),
            prefetch_factor=1 if params.num_workers else None,
        )
        yield loader
    finally:
        dataset.close()


def _fit_model(
    run: _Run, inputs: _Inputs, model: models.ConditionTimeLSTM
) -> _History:
    """Train E epochs in O(E*R*T) time for a fixed model and batch size.

    Loaders use O(R + T) space for R runs with T days.
    """
    with contextlib.ExitStack() as stack:
        train_loader = stack.enter_context(
            _loader(run, inputs, run.split.train, stage="train")
        )
        val_loader = None
        if len(run.split.val):
            val_loader = stack.enter_context(
                _loader(run, inputs, run.split.val, stage="val")
            )
        history = training.train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=run.config.training,
            checkpoint_dir=run.tracker.checkpoint_dir,
            device=run.device,
        )
    del train_loader, val_loader
    run.tracker.write_history(history)
    plotting.plot_loss_curve(history, run.tracker.plot_dir / "loss_curve.png")
    return history


def _eval_split(split: splitting.RunSplit) -> tuple[str, _Indices]:
    if len(split.test):
        return "test", split.test
    if len(split.val):
        return "val", split.val
    return "train", split.train


def _predict(
    run: _Run,
    inputs: _Inputs,
    model: models.ConditionTimeLSTM,
    scaler: preprocessing.OutputScaler,
) -> _Predictions:
    """Predict R runs of T days in O(R*T) time and space."""
    model.load_state_dict(
        torch.load(
            run.tracker.checkpoint_dir / "best.pt",
            map_location=run.device,
            weights_only=True,
        )
    )
    _, indices = _eval_split(run.split)
    predicted: _Array
    actual: _Array
    with _loader(run, inputs, indices, stage="eval") as loader:
        predicted, actual = training.predict_with_targets(
            model, loader, run.device
        )
    del loader
    return _Predictions(
        y_true=scaler.inverse_transform(actual).astype(np.float32, copy=False),
        y_pred=scaler.inverse_transform(predicted).astype(
            np.float32, copy=False
        ),
        y_true_norm=actual,
        y_pred_norm=predicted,
    )


def _model_metrics(run: _Run, history: _History) -> dict[str, object]:
    """Summarize E epochs in O(E) time and O(1) space."""
    runs, steps, outputs = run.bundle.trajectories.shape
    return {
        "schema_profile": run.config.data.schema_profile,
        "bundle_sha256": run.bundle_sha256,
        "split_strategy": run.config.data.split.strategy,
        "held_out_rock": run.held_out,
        "n_runs_total": runs,
        "n_train_runs": len(run.split.train),
        "n_val_runs": len(run.split.val),
        "n_test_runs": len(run.split.test),
        "x_shape": [runs, steps, len(run.bundle.condition_features) + 1],
        "y_shape": [runs, steps, outputs],
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "best_val_loss": min(row["val_loss"] for row in history),
        "device": str(run.device),
    }


def _report(
    run: _Run,
    history: _History,
    values: _Predictions,
    rocks: npt.NDArray[np.str_],
) -> dict[str, object]:
    """Compute evaluation errors in O(R*T) time and space for R runs."""
    features = run.bundle.output_features
    report: dict[str, object] = metrics.regression_metrics_original_scale(
        y_true=values["y_true"],
        y_pred=values["y_pred"],
        output_features=features,
    )
    report.update(_model_metrics(run, history))
    report.update(
        eval_split=_eval_split(run.split)[0], test_unseen=None, test_seen=None
    )
    if run.held_out is not None:
        unseen = rocks == run.held_out
        for key, mask in (("test_unseen", unseen), ("test_seen", ~unseen)):
            report[key] = metrics.evaluate_subset(
                **values, mask=mask, output_features=features
            )
    return report


def _write_metrics(
    run: _Run,
    history: _History,
    values: _Predictions,
    rocks: npt.NDArray[np.str_],
    run_ids: list[str],
) -> None:
    """Report per-rock and per-run errors in O(R*T) time and space."""
    features = run.bundle.output_features
    report = _report(run, history, values, rocks)
    order = tuple(dict.fromkeys(d.rock for d in run.config.data.datasets))
    per_rock: dict[str, object]
    rows: list[dict[str, object]]
    per_rock, rows, overviews = metrics.evaluate_by_rock(
        **values,
        rocks=rocks,
        run_ids=run_ids,
        output_features=features,
        rock_order=order,
        strict=run.held_out is None,
    )
    report["per_rock"] = per_rock
    tracker = run.tracker
    tracker.write_metrics(report)
    tracker.write_feature_metrics(report)
    tracker.write_rock_feature_metrics(rows)
    run_rows: list[dict[str, object]]
    errors: npt.NDArray[np.float64]
    run_rows, errors = metrics.per_run_rmse(
        **values, rocks=rocks, run_ids=run_ids
    )
    tracker.write_run_rmse(run_rows)
    plotting.plot_rock_overviews(
        time_axis=run.bundle.time_axis,
        output_features=features,
        overviews=overviews,
        output_dir=tracker.plot_dir / "rock_overviews",
    )
    plotting.plot_rmse_boxplots(
        run_rows=run_rows,
        feature_rmse_normalized=errors,
        output_features=features,
        rock_order=order,
        output_dir=tracker.plot_dir / "boxplots",
    )
    tracker.record_registry(run.config, report, rows, history, run_rows)


def _evaluate(run: _Run, history: _History, values: _Predictions) -> None:
    """Save R predictions of T days in O(R*T) time and O(R) extra space."""
    split_name, indices = _eval_split(run.split)
    ids = [run.bundle.run_ids[i] for i in indices]
    rocks = np.asarray(run.bundle.rocks[indices], dtype=np.str_)
    np.savez_compressed(
        run.tracker.run_dir / "eval_predictions.npz",
        **values,
        time_axis=run.bundle.time_axis,
        run_ids=np.asarray(ids),
        rocks=rocks,
        output_features=np.asarray(run.bundle.output_features),
        eval_split=np.asarray([split_name]),
    )
    _write_metrics(run, history, values, rocks, ids)


def _train(run: _Run, path: pathlib.Path) -> None:
    """Use O(R*T) disk space and O(E*R*T) time for E epochs at fixed width."""
    bundle = run.bundle
    scalers = _fit_scalers(run)
    targets = preprocessing.materialize_normalized_targets(
        trajectories=bundle.trajectories,
        scaler=scalers.output_scaler,
        output_path=path,
        chunk_runs=run.config.training.preprocessing_chunk_runs,
    )
    cache.close_mapping(targets)
    inputs = _Inputs(
        scalers.condition_scaler.transform(bundle.conditions),
        (
            (bundle.time_axis - scalers.time_mean) / (scalers.time_std or 1.0)
        ).astype(np.float32),
        path,
    )
    model = models.ConditionTimeLSTM(
        input_size=len(bundle.condition_features) + 1,
        output_size=len(bundle.output_features),
        hidden_size=run.config.model.hidden_size,
        num_layers=run.config.model.num_layers,
        dropout=run.config.model.dropout,
    )
    print(
        f"device={run.device} y_shape={bundle.trajectories.shape}", flush=True
    )
    history = _fit_model(run, inputs, model)
    predictions = _predict(run, inputs, model, scalers.output_scaler)
    _evaluate(run, history, predictions)


def _run_files(root: pathlib.Path) -> list[str]:
    """List N required files in O(N) time and space."""
    overviews = [
        path.relative_to(root).as_posix()
        for path in (root / "plots/rock_overviews").glob("*.png")
    ]
    if not overviews:
        raise ValueError(f"Missing rock overviews: {root}")
    return [
        "checkpoints/best.pt",
        "preprocessors.pkl",
        "eval_predictions.npz",
        "resolved_config.json",
        "metrics.json",
        "history.csv",
        "rock_feature_metrics.csv",
        "run_rmse.csv",
        *overviews,
    ]


def _complete_run(run: _Run) -> None:
    """Record B bytes across N files in O(B) time and O(N) space."""
    root = run.tracker.run_dir
    record = {
        "schema_version": 1,
        "schema_profile": run.config.data.schema_profile,
        "bundle_sha256": run.bundle_sha256,
        "held_out_rock": run.held_out,
        "split_strategy": run.config.data.split.strategy,
        "artifacts": {
            name: artifacts.file_info(root / name) for name in _run_files(root)
        },
    }
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        path = pathlib.Path(temporary) / "run_complete.json"
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        path.replace(root / path.name)


def verify_completed_run(
    run_dir: pathlib.Path, *, expected_bundle_sha256: str
) -> dict[str, object]:
    """Check the run receipt without loading the model or pickle files.

    Time is O(B) for B file bytes. Space is O(M) for M JSON bytes.

    Args:
        run_dir: The directory of a reference run or a fold.
        expected_bundle_sha256: The current cache digest.

    Returns:
        The verified metrics.

    Raises:
        ValueError: The receipt, bundle, or run files fail verification.
        OSError: The files are unreadable.
    """
    if run_dir.is_symlink():
        raise ValueError(f"Linked run directory: {run_dir}")
    record = artifacts.read_json(run_dir / "run_complete.json")
    version = record.get("schema_version")
    if (
        type(version) is not int
        or version != 1
        or record.get("schema_profile") != settings.V4_SCHEMA_PROFILE
        or record.get("bundle_sha256")
        != artifacts.digest(expected_bundle_sha256)
    ):
        raise ValueError(f"Invalid run receipt: {run_dir}")
    artifacts.verify_files(
        run_dir, record.get("artifacts"), _run_files(run_dir)
    )
    report = artifacts.read_json(run_dir / "metrics.json")
    for key in (
        "schema_profile",
        "bundle_sha256",
        "held_out_rock",
        "split_strategy",
    ):
        if key not in report or key not in record or report[key] != record[key]:
            raise ValueError(f"Run receipt mismatch for {key}: {run_dir}")
    return report


def _terminate(number: int, frame: types.FrameType | None) -> None:
    raise SystemExit(143)


@contextlib.contextmanager
def _handle_termination() -> Iterator[None]:
    """Let Python close maps and remove temporary targets on SIGTERM."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _sweep_targets(parent: pathlib.Path) -> None:
    """Remove directories of dead workers in O(N) time and O(1) space."""
    for folder in parent.iterdir():
        marker = folder / "pid"
        if folder.is_symlink() or marker.is_symlink() or not marker.is_file():
            continue
        try:
            pid = int(marker.read_text(encoding="ascii"))
            if pid > 0:
                os.kill(pid, 0)
        except ProcessLookupError:
            shutil.rmtree(folder, ignore_errors=True)
        except (ValueError, OverflowError, PermissionError, FileNotFoundError):
            continue


def _train_with_targets(run: _Run, parent: pathlib.Path) -> None:
    """Use one local target file of shape (R, T, 26) for the training run."""
    parent.mkdir(parents=True, exist_ok=True)
    _sweep_targets(parent)
    prefix = run.tracker.run_dir.name + "-"
    with tempfile.TemporaryDirectory(dir=parent, prefix=prefix) as temporary:
        folder = pathlib.Path(temporary)
        (folder / "pid").write_text(str(os.getpid()), encoding="ascii")
        _train(run, folder / "targets_norm.npy")


def run_v4_training(
    *,
    config: settings.V4ExperimentConfig,
    config_path: pathlib.Path,
    held_out_rock: contracts.RockName | None = None,
) -> pathlib.Path:
    """Train a reference model or a single LORO fold with the Facade pattern.

    Each sample has T rows of 69 inputs and 26 targets. For R runs, E epochs,
    and fixed model width, time is O(E*R*T). Evaluation uses O(R*T) RAM.

    Args:
        config: The resolved experiment settings.
        config_path: The YAML file to copy into the run directory.
        held_out_rock: The rock excluded from training and validation.

    Returns:
        The completed run directory.

    Raises:
        ValueError: The cache or split settings are invalid.
        OSError: The files are unavailable or local disk space is insufficient.
    """
    if not config.data.require_cache:
        raise ValueError("Training requires data.require_cache=true.")
    loro = config.data.split.strategy == "leave_one_rock_out"
    if loro != (held_out_rock is not None):
        raise ValueError("Specify held_out_rock only for a LORO fold.")
    with _handle_termination(), contextlib.ExitStack() as cleanup:
        training.set_seed(config.training.seed)
        manifest = cache.validate_v4_cache_manifest(config.cache_dir, config)
        runtime = config.cache_dir.parent / ".runtime"
        bundle, _ = cache.materialize_v4_mmap_bundle(
            config.cache_dir, manifest, runtime
        )
        cleanup.callback(cache.close_bundle, bundle)
        split = splitting.build_split(
            config.data.split, bundle.rocks, held_out_rock=held_out_rock
        )
        tracker = tracking.ExperimentTracker(config)
        tracker.copy_config(config_path)
        run = _Run(
            config,
            tracker,
            bundle,
            split,
            held_out_rock,
            training.get_device(),
            manifest.bundle_sha256,
        )
        _train_with_targets(run, runtime / "training")
    _complete_run(run)
    print(f"run_dir={tracker.run_dir}", flush=True)
    return tracker.run_dir
