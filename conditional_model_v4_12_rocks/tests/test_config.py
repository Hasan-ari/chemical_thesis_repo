"""Check the model contract and all four Colab configurations."""

import ast
import dataclasses
import json
import pathlib

import pytest
import yaml

from conditional_model_v4_12_rocks import archive_extract, config, contracts
from conditional_model_v4_12_rocks.tests import synthetic

_ROOT = pathlib.Path(__file__).parents[1]
_ROCKS = [
    "Calcite",
    "Dolomite",
    "Halite",
    "Trona",
    "Sandstone",
    "Quartzite_schist",
    "Mica_schist",
    "Mica_carbonate_schist",
    "Beypazari",
    "Haymana",
    "Midyat",
    "Tuz_golu",
]


def test_v4_contract() -> None:
    schema = contracts.v4_twelve_rock_contract()
    features = contracts.condition_features(schema)
    assert len(features) == 68
    assert len(schema.optional_scalars) == 12
    assert features[:20] == (
        "TEMPERATURE",
        "WATER_VOLUME",
        "GAS_VOLUME",
        "HCO3",
        "SO4",
        "S(6)",
        "NA",
        "MG",
        "CL",
        "CA",
        "H2",
        "CH4",
        "CO2",
        "N2",
        "H2S",
        "K",
        "MN",
        "FE(2)",
        "SI",
        "AL",
    )
    assert features[20:] == contracts.mineral_condition_features(schema)
    assert features[20] == "ALBITE_MOLES"
    assert features[43:45] == ("TRONA_MOLES", "ALBITE_AREA")
    assert features[-1] == "TRONA_AREA"
    assert len(schema.output_features) == 26
    assert len(schema.log_output_features) == 19


@pytest.mark.parametrize("mode", ["full", "loro"])
@pytest.mark.parametrize("suffix", ["", "_wd_1e-4"])
def test_colab_config(
    mode: str, suffix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", "/data")
    name = f"{mode}_colab_twelve_rocks{suffix}.yaml"
    experiment = config.load_v4_config(_ROOT / "configs" / name)
    data = experiment.data
    specs = archive_extract.TWELVE_ROCK_ARCHIVE_SPECS
    assert [s.rock for s in specs] == _ROCKS
    assert [d.rock for d in data.datasets] == _ROCKS
    assert data.cache_name == "twelve_rocks_v1"
    assert data.schema_profile == "v4_12_rocks"
    assert data.use_cache and data.require_cache and not data.rebuild_cache
    for index, (dataset, spec) in enumerate(
        zip(data.datasets, specs, strict=True)
    ):
        assert dataset.path == "/data/" + spec.target_dirname
        assert dataset.input_units == "mol_kgw"
        expected = (("H2", 1.1843),) if index < 8 else ()
        assert dataset.scalar_defaults == expected
    kind = "loro" if mode == "loro" else "condition_lstm"
    assert experiment.name == f"twelve_rocks_{kind}_v4{suffix}"
    assert experiment.training.weight_decay == (0.0001 if suffix else 0.0)
    assert experiment.training.num_workers == 2
    assert experiment.training.epochs == 100
    assert experiment.model.hidden_size == 128
    assert (data.split.strategy == "leave_one_rock_out") == (mode == "loro")
    assert data.split.held_out_rocks == "all"
    json.dumps(dataclasses.asdict(experiment))


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("experiment", "name", ".."),
        ("data", "cache_name", "a/b"),
        ("data", "schema_profile", "v2"),
        ("data", "require_cache", "false"),
        ("data", "use_cache", False),
        ("data", "rebuild_cache", True),
        ("data", "write_outputs_csv", 0),
        ("data", "split", {"train": True}),
        ("data", "split", {"held_out_rocks": "Calcite"}),
        ("data", "split", {"val": -0.1, "test": 0.3}),
        ("training", "scheduler", {"factor": True}),
        ("training", "epochs", True),
        ("training", "grad_clip", False),
        ("training", "learning_rate", "1e-4"),
        ("training", "weight_decay", float("nan")),
        ("training", "seed", 2.5),
        ("model", "hidden_size", False),
        ("plots", "features", "pH"),
        ("plots", "max_runs", False),
    ],
)
def test_invalid_field(
    tmp_path: pathlib.Path, section: str, key: str, value: object
) -> None:
    payload = yaml.safe_load(synthetic.write_experiment(tmp_path).read_text())
    payload.setdefault(section, {})[key] = value
    with pytest.raises(ValueError):
        config.parse_v4_config(payload)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_runs", True),
        ("max_runs", 0),
        ("rock", " "),
        ("path", ""),
        ("name", "../x"),
        ("name", "haymana"),
        ("input_units", "kg"),
        ("input_units", "mg_L"),
        ("scalar_defaults", {"H2": False}),
        ("scalar_defaults", {"H2": float("inf")}),
        ("scalar_defaults", {"extra": 1}),
        ("scalar_defaults", [["H2", 1]]),
    ],
)
def test_invalid_dataset(
    tmp_path: pathlib.Path, key: str, value: object
) -> None:
    payload = yaml.safe_load(synthetic.write_experiment(tmp_path).read_text())
    payload["data"]["datasets"][0][key] = value
    with pytest.raises(ValueError):
        config.parse_v4_config(payload)


def test_duplicate_path_or_scalar(tmp_path: pathlib.Path) -> None:
    path = synthetic.write_experiment(tmp_path, loro=True)
    data = config.load_v4_config(path).data
    a, b = data.datasets
    with pytest.raises(ValueError):
        dataclasses.replace(
            data, datasets=(a, dataclasses.replace(b, path=a.path))
        )
    with pytest.raises(ValueError):
        dataclasses.replace(a, scalar_defaults=(("H2", 1.0), ("H2", 2.0)))
    with pytest.raises(ValueError):
        dataclasses.replace(data, datasets=(a,))
    with pytest.raises(ValueError):
        dataclasses.replace(
            data, split=dataclasses.replace(data.split, held_out_rocks=("X",))
        )
    path.write_text("[]")
    with pytest.raises(ValueError):
        config.load_v4_config(path)


def test_training_notebook() -> None:
    notebook = _ROOT / "colab_twelve_rocks_train_loro.ipynb"
    cells = json.loads(notebook.read_text())["cells"]
    assert len(cells) == 8
    for cell in cells:
        assert not cell["outputs"] and cell["execution_count"] is None
        ast.parse("".join(cell["source"]))
    assert "--deep" in "".join(cells[4]["source"])
    assert "/runs/v4_12_rocks" in "".join(cells[1]["source"])
    assert "--existing-folds-dir" in "".join(cells[6]["source"])
    assert "load_stage_comparisons" in "".join(cells[7]["source"])
    assert "bundle_sha256" in "".join(cells[7]["source"])


def test_reject_duplicate_yaml_defaults(tmp_path: pathlib.Path) -> None:
    path = synthetic.write_experiment(tmp_path)
    value = path.read_text()
    path.write_text(value.replace("H2: 1.1843", "H2: 1.1843\n      H2: 2.0"))
    with pytest.raises(ValueError, match="Duplicate"):
        config.load_v4_config(path)


def test_immutable_cache(tmp_path: pathlib.Path) -> None:
    path = synthetic.write_experiment(tmp_path)
    data = config.load_v4_config(path).data
    with pytest.raises(ValueError, match="immutable"):
        dataclasses.replace(data, require_cache=False, rebuild_cache=True)
    payload = yaml.safe_load(path.read_text())
    payload["data"].update(require_cache=False, rebuild_cache=True)
    with pytest.raises(ValueError, match="immutable"):
        config.parse_v4_config(payload)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("model", "hidden_size", 0),
        ("model", "num_layers", 0),
        ("model", "dropout", float("nan")),
        ("model", "dropout", 1),
        ("training", "epochs", 0),
        ("training", "batch_size", 0),
        ("training", "learning_rate", float("inf")),
        ("training", "weight_decay", float("nan")),
        ("training", "grad_clip", float("nan")),
        ("training", "num_workers", -1),
        ("training", "preprocessing_chunk_runs", 0),
        ("training", "seed", -1),
        ("scheduler", "factor", 1),
        ("scheduler", "patience", -1),
        ("scheduler", "min_lr", float("nan")),
        ("scheduler", "step_size", 0),
        ("scheduler", "gamma", float("inf")),
        ("plots", "max_runs", -1),
    ],
)
def test_invalid_replacement(
    tmp_path: pathlib.Path, section: str, key: str, value: float
) -> None:
    exp = config.load_v4_config(synthetic.write_experiment(tmp_path))
    parent = exp.training if section == "scheduler" else exp
    altered = dataclasses.replace(getattr(parent, section), **{key: value})
    with pytest.raises(ValueError):
        if section == "scheduler":
            altered = dataclasses.replace(exp.training, scheduler=altered)
            section = "training"
        dataclasses.replace(exp, **{section: altered})
