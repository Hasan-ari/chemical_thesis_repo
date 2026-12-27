"""Print the archive audit and save its JSON report."""

import argparse
import pathlib
import zipfile

from conditional_model_v4_12_rocks import contracts, preflight


def _limit(value: str) -> int | None:
    return None if value == "all" else int(value)


def main() -> None:
    """Parse the command line and run the audit.

    Raises:
        SystemExit: A command argument or archive is invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=pathlib.Path, required=True)
    parser.add_argument("--output-json", type=pathlib.Path, required=True)
    parser.add_argument(
        "--sample-runs", type=_limit, default=25, metavar="N|all"
    )
    parser.add_argument("--expected-count", type=int, default=12)
    parser.add_argument("--schema", choices=("v2", "v4"), default="v2")
    args = parser.parse_args()
    try:
        request = contracts.PreflightRequest(
            archive_dir=args.archive_dir,
            reference_contract=(
                contracts.v4_twelve_rock_contract()
                if args.schema == "v4"
                else contracts.v2_reference_contract()
            ),
            expected_archive_count=args.expected_count,
            sample_runs_per_archive=args.sample_runs,
        )
        report = preflight.run_preflight(request)
        preflight.write_report(report, args.output_json)
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    print(preflight.format_summary(report))


if __name__ == "__main__":
    main()
