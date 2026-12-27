"""Create two small datasets with the shared v2 output order."""

import pathlib

import yaml

from conditional_model_v4_12_rocks import contracts

INPUT = (
    "{DATABASE} db.dat\n{TEMPERATURE} 25\n{WATER_VOLUME} 1\n"
    "{GAS_VOLUME} 1\n{CH4} 1\n{CO2} 1\n{N2} 1\n{H2S} 1\n"
    "{ANHYDRITE_MOLES} 3\n{ANHYDRITE_AREA} 4\n"
)


def table(value: str = "1", days: tuple[int, ...] = (0, 1, 2)) -> str:
    """Return T rows of 26 outputs in O(T) time and space.

    Args:
        value: The gas value in moles, or an invalid test string.
        days: The time axis in days.

    Returns:
        The output table with its header.
    """
    features = contracts.v2_reference_contract().output_features
    lines = ["time_d " + " ".join(features)]
    for day in days:
        row = [value if f == "H2_g_mol" else str(day + 1) for f in features]
        lines.append(f"{day} " + " ".join(row))
    return "\n".join(lines)


def write_experiment(root: pathlib.Path, *, loro: bool = False) -> pathlib.Path:
    """Write eight synthetic runs in constant time and space.

    Args:
        root: A temporary directory for one test.
        loro: Select the leave-one-rock-out split.

    Returns:
        The path to the YAML file.
    """
    datasets: list[dict[str, object]] = []
    for rock in ("Calcite", "Haymana"):
        source = root / rock
        for role in ("input", "output"):
            (source / role).mkdir(parents=True, exist_ok=True)
        first = rock == "Calcite"
        for run in ("10", "2", "1", "00001"):
            suffix = "Input" if first else "input"
            path = source / "input" / f"{run}_{suffix}.txt"
            path.write_text(INPUT if first else INPUT + "{H2} 2.0\n")
            (source / "output" / f"{run}_output.txt").write_text(table(run))
        datasets.append(
            {
                "name": rock.lower(),
                "rock": rock,
                "path": str(source),
                "scalar_defaults": {"H2": 1.1843} if first else {},
            }
        )
    payload = {
        "experiment": {"name": "test", "run_root": str(root / "runs")},
        "data": {
            "datasets": datasets,
            "processed_root": str(root / "processed"),
            "cache_name": "tiny",
            "split": {"strategy": "leave_one_rock_out"} if loro else {},
        },
        "model": {"hidden_size": 4, "num_layers": 1},
        "training": {"epochs": 1, "batch_size": 2},
    }
    path = root / ("loro.yaml" if loro else "reference.yaml")
    path.write_text(yaml.safe_dump(payload))
    return path
