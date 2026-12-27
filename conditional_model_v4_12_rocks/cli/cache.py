"""Prepare or validate the twelve-rock cache."""

import argparse
import pathlib

from conditional_model_v4_12_rocks import cache, config


def main() -> None:
    """Run the requested cache operation.

    Raises:
        SystemExit: The command or the cache is invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("prepare")
    validate = actions.add_parser("validate")
    for action in (prepare, validate):
        action.add_argument("--config", type=pathlib.Path, required=True)
    validate.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    try:
        experiment = config.load_v4_config(args.config)
        if args.action == "prepare":
            print(f"bundle={cache.prepare_v4_cache(experiment)}")
        else:
            summary = cache.validate_v4_cache_manifest(
                experiment.cache_dir,
                experiment,
                verify_artifact_hashes=args.deep,
            )
            print(f"runs={summary.n_runs} timesteps={summary.n_timesteps}")
            print(f"bundle_sha256={summary.bundle_sha256}")
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
