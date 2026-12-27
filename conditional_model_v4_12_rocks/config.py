"""Read the v4 experiment settings.

Reuse v1 value objects for its split, trainer, plots, and experiment tracker.
The frozen subclasses preserve the v4 fields in the v1 tracker output.
"""

import dataclasses
import math
import os
import pathlib
import re
from collections.abc import Hashable, Mapping
from typing import Literal, cast

import yaml

from conditional_model_v1 import config as v1
from conditional_model_v4_12_rocks import contracts

_Strategy = Literal["rock_aware_run_level", "leave_one_rock_out"]
_Fields = Mapping[str, object]
V4_SCHEMA_PROFILE = "v4_12_rocks"


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"Specify a nonempty string for {field}.")
    return value


def _name(value: str) -> None:
    if not re.fullmatch(r"[\w.-]+", _text(value, "name")) or value in {
        ".",
        "..",
    }:
        raise ValueError(f"Use a safe directory name: {value!r}")


def _integer(value: object, field: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"Use an integer of at least {minimum} for {field}.")
    return value


def _number(value: object, field: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"Use a finite number for {field}.")
    return float(value)


def _flag(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Use true or false for {field}.")
    return value


def _limit(value: object, minimum: int) -> int | None:
    return None if value is None else _integer(value, "max_runs", minimum)


@dataclasses.dataclass(frozen=True)
class V4DatasetConfig(v1.DatasetConfig):
    """Set the raw data path and the scalar defaults in model units."""

    rock: contracts.RockName
    input_units: Literal["mol_kgw"] = "mol_kgw"
    scalar_defaults: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        """Check the source and F defaults in O(F) time and space."""
        super().__post_init__()
        if self.input_units != "mol_kgw":
            raise ValueError("Use input_units=mol_kgw for v4.")
        _name(self.name)
        _text(self.rock, "rock")
        _text(self.path, "path")
        _limit(self.max_runs, 1)
        keys: set[str] = set()
        for key, value in self.scalar_defaults:
            if _text(key, "scalar") in keys:
                raise ValueError(f"Duplicate scalar default: {key}")
            keys.add(key)
            _number(value, key)


@dataclasses.dataclass(frozen=True)
class V4DataConfig(v1.DataConfig):
    """Specify the cache and the raw datasets in model order."""

    datasets: tuple[V4DatasetConfig, ...]
    cache_name: str = dataclasses.field()
    require_cache: bool = True
    schema_profile: Literal["v4_12_rocks"] = "v4_12_rocks"

    def __post_init__(self) -> None:
        """Check D datasets and F defaults in O(D + F) time and space."""
        super().__post_init__()
        _name(self.cache_name)
        _text(self.processed_root, "processed_root")
        if self.schema_profile != V4_SCHEMA_PROFILE:
            raise ValueError("Use schema_profile v4_12_rocks.")
        for key in (
            "require_cache",
            "use_cache",
            "rebuild_cache",
            "write_outputs_csv",
        ):
            _flag(getattr(self, key), key)
        if self.rebuild_cache:
            raise ValueError(
                "v4 caches are immutable; choose a new cache_name "
                "instead of rebuild_cache=true."
            )
        if self.require_cache and not self.use_cache:
            raise ValueError("Enable use_cache when require_cache is true.")
        paths = {
            pathlib.Path(d.path).expanduser().resolve() for d in self.datasets
        }
        names = {d.name for d in self.datasets}
        if (
            not names
            or len(names) != len(self.datasets)
            or len(paths) != len(names)
        ):
            raise ValueError("Specify datasets with unique names and paths.")
        allowed = contracts.v4_twelve_rock_contract().scalar_features
        for dataset in self.datasets:
            if unknown := dict(dataset.scalar_defaults).keys() - set(allowed):
                raise ValueError(f"Unknown scalar defaults: {sorted(unknown)}")
        if min(self.split.val, self.split.test) < 0:
            raise ValueError("Use nonnegative split fractions.")


@dataclasses.dataclass(frozen=True)
class V4ExperimentConfig(v1.ExperimentConfig):
    """Keep the v1 cache path and the typed v4 data settings."""

    data: V4DataConfig

    def __post_init__(self) -> None:
        """Check the experiment name, paths, and parameter ranges."""
        _name(self.name)
        _text(self.run_root, "run_root")
        _integer(self.model.hidden_size, "hidden_size")
        _integer(self.model.num_layers, "num_layers")
        _limit(self.plots.max_runs, 0)
        if not 0 <= _number(self.model.dropout, "dropout") < 1:
            raise ValueError("Use dropout in [0, 1).")
        train = self.training
        _integer(train.epochs, "epochs")
        _integer(train.batch_size, "batch_size")
        _integer(train.num_workers, "num_workers", 0)
        _integer(train.preprocessing_chunk_runs, "preprocessing_chunk_runs")
        _integer(train.seed, "seed", 0)
        if (
            _number(train.learning_rate, "learning_rate") <= 0
            or _number(train.weight_decay, "weight_decay") < 0
        ):
            raise ValueError("Invalid learning rate or weight decay.")
        if (
            train.grad_clip is not None
            and _number(train.grad_clip, "grad_clip") <= 0
        ):
            raise ValueError("Use a positive grad_clip or null.")
        schedule = train.scheduler
        _integer(schedule.patience, "patience", 0)
        _integer(schedule.step_size, "step_size")
        if (
            not 0 < _number(schedule.factor, "factor") < 1
            or _number(schedule.min_lr, "min_lr") < 0
            or _number(schedule.gamma, "gamma") <= 0
        ):
            raise ValueError("Invalid scheduler parameters.")


def _mapping(value: object, field: str) -> _Fields:
    if not isinstance(value, Mapping) or not all(
        isinstance(k, str) for k in value
    ):
        raise ValueError(f"Use a mapping with string keys for {field}.")
    return value


def _section(value: object, cls: type[object]) -> _Fields:
    assert dataclasses.is_dataclass(cls)
    fields = _mapping(value, cls.__name__)
    if unknown := fields.keys() - {f.name for f in dataclasses.fields(cls)}:
        raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
    return fields


def _names(value: object, field: str) -> tuple[str, ...] | Literal["all"]:
    if value == "all":
        return "all"
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"Use all or a nonempty list for {field}.")
    return tuple(_text(name, field) for name in value)


def _dataset(value: object) -> V4DatasetConfig:
    fields = _section(value, V4DatasetConfig)
    defaults = _mapping(fields.get("scalar_defaults", {}), "scalar_defaults")
    if fields.get("input_units", "mol_kgw") != "mol_kgw":
        raise ValueError("Use input_units=mol_kgw for v4.")
    return V4DatasetConfig(
        name=_text(fields.get("name"), "dataset.name"),
        rock=contracts.RockName(_text(fields.get("rock"), "rock")),
        path=_text(fields.get("path"), "path"),
        max_runs=_limit(fields.get("max_runs"), 1),
        scalar_defaults=tuple(
            (key, _number(defaults[key], key)) for key in sorted(defaults)
        ),
    )


def _split(value: object) -> v1.SplitConfig:
    fields = _section(value, v1.SplitConfig)
    strategy = fields.get("strategy", "rock_aware_run_level")
    if strategy not in v1.SPLIT_STRATEGIES:
        raise ValueError("Unknown split strategy.")
    return v1.SplitConfig(
        strategy=cast(_Strategy, strategy),
        train=_number(fields.get("train", 0.8), "train"),
        val=_number(fields.get("val", 0.1), "val"),
        test=_number(fields.get("test", 0.1), "test"),
        seed=_integer(fields.get("seed", 42), "seed", 0),
        held_out_rocks=_names(
            fields.get("held_out_rocks", "all"), "held_out_rocks"
        ),
    )


def _data(value: object) -> V4DataConfig:
    fields = _section(value, V4DataConfig)
    datasets = fields.get("datasets")
    if not isinstance(datasets, (list, tuple)):
        raise ValueError("Specify a list of datasets.")
    if fields.get("schema_profile", V4_SCHEMA_PROFILE) != V4_SCHEMA_PROFILE:
        raise ValueError("Use schema_profile v4_12_rocks.")
    return V4DataConfig(
        datasets=tuple(_dataset(dataset) for dataset in datasets),
        processed_root=_text(fields.get("processed_root"), "processed_root"),
        cache_name=_text(fields.get("cache_name"), "cache_name"),
        require_cache=_flag(fields.get("require_cache", True), "require_cache"),
        use_cache=_flag(fields.get("use_cache", True), "use_cache"),
        rebuild_cache=_flag(
            fields.get("rebuild_cache", False), "rebuild_cache"
        ),
        write_outputs_csv=_flag(
            fields.get("write_outputs_csv", False), "write_outputs_csv"
        ),
        split=_split(fields.get("split", {})),
    )


def _scheduler(value: object) -> v1.SchedulerConfig:
    fields = _section(value, v1.SchedulerConfig)
    kind = fields.get("type", "none")
    if kind not in ("none", "reduce_on_plateau", "cosine", "step"):
        raise ValueError("Unknown scheduler type.")
    return v1.SchedulerConfig(
        type=kind,
        factor=_number(fields.get("factor", 0.5), "factor"),
        patience=_integer(fields.get("patience", 10), "patience", 0),
        min_lr=_number(fields.get("min_lr", 1e-6), "min_lr"),
        step_size=_integer(fields.get("step_size", 50), "step_size"),
        gamma=_number(fields.get("gamma", 0.5), "gamma"),
    )


def _training(value: object) -> v1.TrainingConfig:
    fields = _section(value, v1.TrainingConfig)
    clip = fields.get("grad_clip", 1.0)
    return v1.TrainingConfig(
        epochs=_integer(fields.get("epochs", 100), "epochs"),
        batch_size=_integer(fields.get("batch_size", 64), "batch_size"),
        learning_rate=_number(
            fields.get("learning_rate", 0.001), "learning_rate"
        ),
        weight_decay=_number(fields.get("weight_decay", 0.0), "weight_decay"),
        grad_clip=None if clip is None else _number(clip, "grad_clip"),
        num_workers=_integer(fields.get("num_workers", 0), "num_workers", 0),
        preprocessing_chunk_runs=_integer(
            fields.get("preprocessing_chunk_runs", 256),
            "preprocessing_chunk_runs",
        ),
        seed=_integer(fields.get("seed", 42), "seed", 0),
        scheduler=_scheduler(fields.get("scheduler", {})),
    )


def parse_v4_config(payload: Mapping[str, object]) -> V4ExperimentConfig:
    """Build a typed experiment with the Factory pattern.

    Time is O(F log F) for F fields because defaults use sorted keys.
    Space is O(F).

    Args:
        payload: The experiment, data, model, training, and plot settings.

    Returns:
        The immutable experiment settings.

    Raises:
        ValueError: A field is missing, unknown, or invalid.
    """
    if payload.keys() - {"experiment", "data", "model", "training", "plots"}:
        raise ValueError("Unknown experiment section.")
    experiment = _mapping(payload.get("experiment"), "experiment")
    if experiment.keys() - {"name", "run_root"}:
        raise ValueError("Unknown experiment field.")
    model = _section(payload.get("model", {}), v1.ModelConfig)
    plots = _section(payload.get("plots", {}), v1.PlotConfig)
    return V4ExperimentConfig(
        name=_text(experiment.get("name"), "experiment.name"),
        run_root=_text(experiment.get("run_root"), "run_root"),
        data=_data(payload.get("data")),
        model=v1.ModelConfig(
            hidden_size=_integer(model.get("hidden_size", 128), "hidden_size"),
            num_layers=_integer(model.get("num_layers", 2), "num_layers"),
            dropout=_number(model.get("dropout", 0.0), "dropout"),
        ),
        training=_training(payload.get("training", {})),
        plots=v1.PlotConfig(
            max_runs=_limit(plots.get("max_runs", 3), 0),
            features=_names(plots.get("features", "all"), "features"),
        ),
    )


class _ConfigLoader(yaml.SafeLoader):
    """Keep duplicate values from replacing earlier configuration fields."""

    def construct_mapping(
        self, node: yaml.nodes.MappingNode, deep: bool = False
    ) -> dict[Hashable, object]:
        """Check that the mapping retains all keys in O(F) time and space.

        Args:
            node: The original YAML mapping with F fields.
            deep: Construct child nodes before the parent.

        Returns:
            The fields with unique keys.

        Raises:
            ValueError: A YAML mapping contains duplicate keys.
        """
        fields = super().construct_mapping(node, deep=deep)
        if len(fields) != len(node.value):
            raise ValueError(f"Duplicate YAML key at {node.start_mark}.")
        return fields


def load_v4_config(path: pathlib.Path | str) -> V4ExperimentConfig:
    """Expand environment variables and parse B YAML bytes in O(B) space.

    Args:
        path: The path to the experiment YAML file.

    Returns:
        The validated settings. Parsing takes O(B log B) time.

    Raises:
        ValueError: The YAML does not define a valid experiment.
        OSError: The file is not readable.
    """
    text = pathlib.Path(path).read_text(encoding="utf-8")
    try:
        payload = yaml.load(os.path.expandvars(text), Loader=_ConfigLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML: {path}") from error
    return parse_v4_config(_mapping(payload, "config"))
