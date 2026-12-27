"""Write the four comparison figures and the data that support them."""

import argparse
import contextlib
import csv
import dataclasses
import json
import os
import pathlib
import shutil
import tempfile

from eight_vs_twelve_comparison import comparison_data as data
from eight_vs_twelve_comparison import figures

_OUTPUT = pathlib.Path(__file__).resolve().parent / "figures"
_JSON = "comparison_summary.json"
_CSV = "comparison_summary.csv"
_FILES = (*figures.FIGURE_NAMES, _JSON, _CSV)


def _write_summary(
    report: data.Comparison, output_dir: pathlib.Path, source: str
) -> None:
    """Write B bytes of summary data in O(B) time and space."""
    rows = [dataclasses.asdict(row) for row in report.rocks]
    summary = {
        "v2": data.channel_budget(data.V2),
        "v4": data.channel_budget(data.V4),
        "scalar_diff": data.scalar_diff(),
        "v4_count_source": source,
        "v4_total_kind": "estimated" if report.has_estimates else "confirmed",
        "totals": report.totals,
        "rocks": rows,
    }
    path = output_dir / _JSON
    path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    path = output_dir / _CSV
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            for field in ("minerals", "file_scalars"):
                row[field] = "|".join(row[field])
            writer.writerow(row)


def _publish(stage: pathlib.Path, output_dir: pathlib.Path) -> None:
    """Replace each file atomically and restore earlier files on failure.

    For B output bytes, time and temporary disk space are O(B).

    Args:
        stage: The temporary directory with all six report files.
        output_dir: The destination on the same file system.

    Raises:
        OSError: A file is missing or the replacement fails.
    """
    backups = {}
    for name in _FILES:
        target = output_dir / name
        if not (stage / name).is_file():
            raise FileNotFoundError(stage / name)
        if target.exists() or target.is_symlink():
            if not os.access(target, os.W_OK):
                raise PermissionError(target)
            backups[name] = stage / f"{name}.old"
            shutil.copy2(target, backups[name], follow_symlinks=False)
    with contextlib.ExitStack() as rollback:
        for name in _FILES:
            target = output_dir / name
            (stage / name).replace(target)
            if name in backups:
                rollback.callback(backups[name].replace, target)
            else:
                rollback.callback(target.unlink)
        rollback.pop_all()


def _same_file(first: pathlib.Path, second: pathlib.Path) -> bool:
    """Return whether two paths refer to the same file."""
    if first == second.resolve():
        return True
    try:
        return first.samefile(second)
    except OSError:
        return False


def make_all(
    output_dir: pathlib.Path = _OUTPUT,
    v4_manifest_path: pathlib.Path | None = None,
) -> None:
    """Use the Facade pattern to build one report from one data snapshot.

    B is the metadata size in bytes. R counts rocks. F counts features.
    Time and space are O(B + R*F) at fixed image dimensions.

    Args:
        output_dir: The destination for the PNG, CSV, and JSON files.
        v4_manifest_path: Optional path to a complete v4 cache manifest.

    Raises:
        ValueError: The input records disagree or the manifest is an output.
        OSError: A file is unavailable.
    """
    if v4_manifest_path is not None:
        manifest = v4_manifest_path.resolve()
        output_dir = output_dir.resolve()
        if any(_same_file(manifest, output_dir / name) for name in _FILES):
            raise ValueError("Keep the manifest separate from the report.")
    report = data.load_comparison(v4_manifest_path)
    output_dir.mkdir(exist_ok=True, parents=True)
    source = "manifest" if v4_manifest_path is not None else "preflight"
    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".stage-") as tmp:
        stage = pathlib.Path(tmp)
        figures.save_figures(report, stage)
        _write_summary(report, stage, source)
        _publish(stage, output_dir)


def main() -> None:
    """Read the command line and generate the report.

    Raises:
        ValueError: The input records disagree.
        OSError: A file is unavailable.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=pathlib.Path, default=_OUTPUT)
    parser.add_argument("--v4-manifest", type=pathlib.Path)
    args = parser.parse_args()
    make_all(args.output_dir, args.v4_manifest)
    print(f"Wrote four PNG files and two summaries to {args.output_dir}")


if __name__ == "__main__":
    main()
