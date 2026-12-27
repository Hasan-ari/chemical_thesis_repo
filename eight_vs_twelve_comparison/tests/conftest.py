"""Provide a complete inventory for the same twelve archives."""

from typing import Any

import pytest
import yaml

from conditional_model_v4_12_rocks import cache, config, contracts
from eight_vs_twelve_comparison import comparison_data as data


@pytest.fixture
def manifest() -> dict[str, Any]:
    """Keep the audit counts and revise each field estimate by one run."""
    settings = config.load_v4_config(data.V4_CONFIG)
    rocks = yaml.safe_load(data.SNAPSHOT.read_text())["rocks"]
    datasets = []
    for spec, row in zip(settings.data.datasets, rocks, strict=True):
        assert spec.rock == row["rock"]
        change = int(row["group"] == "new_v4_field")
        datasets.append(
            {
                "name": spec.name,
                "rock": spec.rock,
                "input_units": spec.input_units,
                "scalar_defaults": dict(spec.scalar_defaults),
                "max_runs": None,
                "counts": {
                    "matched": row["matched_runs"] - change,
                    "failed": row["failed_runs"] + change,
                    "missing_input": 0,
                    "missing_output": 0,
                },
            }
        )
    conditions = list(contracts.condition_features(data.V4))
    outputs = list(data.V4.output_features)
    runs = 85_816
    steps = 3
    return {
        "schema_version": cache.V4_CACHE_SCHEMA_VERSION,
        "schema_profile": data.V4.schema_version,
        "condition_features": conditions,
        "output_features": outputs,
        "n_timesteps": steps,
        "n_runs": runs,
        "arrays": {
            "conditions": {
                "shape": [runs, len(conditions)],
                "dtype": "float64",
            },
            "trajectories": {
                "shape": [runs, steps, len(outputs)],
                "dtype": "float64",
            },
            "time_axis": {"shape": [steps], "dtype": "float64"},
        },
        "datasets": datasets,
    }
