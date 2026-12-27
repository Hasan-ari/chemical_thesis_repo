"""Train the all-rocks reference model from a v4 cache."""

import argparse
import pathlib

from conditional_model_v4_12_rocks import config, train


def main() -> None:
    """Train one reference experiment.

    Raises:
        SystemExit: The selected configuration requires the LORO driver.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=pathlib.Path, required=True)
    args = parser.parse_args()
    experiment = config.load_v4_config(args.config)
    if experiment.data.split.strategy == "leave_one_rock_out":
        parser.error(
            "Use conditional_model_v4_12_rocks.cli.loro for this split."
        )
    train.run_v4_training(config=experiment, config_path=args.config)


if __name__ == "__main__":
    main()
