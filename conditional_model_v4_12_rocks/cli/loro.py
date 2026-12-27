"""Train missing LORO folds and combine the results."""

import argparse
import pathlib

from conditional_model_v4_12_rocks import config, contracts, loro


def main() -> None:
    """Read a LORO configuration and the optional session paths.

    Raises:
        SystemExit: A command argument is invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--held-out-rocks", nargs="+", type=contracts.RockName)
    parser.add_argument("--reference-run-dir", type=pathlib.Path)
    parser.add_argument(
        "--existing-folds-dir", type=pathlib.Path, action="append", default=[]
    )
    args = parser.parse_args()
    loro.run_v4_loro(
        config=config.load_v4_config(args.config),
        config_path=args.config,
        held_out_rocks=tuple(args.held_out_rocks)
        if args.held_out_rocks
        else None,
        reference_run_dir=args.reference_run_dir,
        existing_folds_dirs=tuple(args.existing_folds_dir),
    )


if __name__ == "__main__":
    main()
