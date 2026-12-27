"""Extract one complete PHREEQC dataset per rock into a local directory."""

import dataclasses
import pathlib
import shutil
import stat
import tempfile
import zipfile
from collections.abc import Sequence

from conditional_model_v4_12_rocks import cache, contracts, preflight


def _check_name(name: str) -> None:
    if (
        not name
        or name.strip() != name
        or name in {".", ".."}
        or pathlib.PureWindowsPath(name).name != name
        or "\0" in name
    ):
        raise ValueError(f"Unsafe file name: {name!r}")


@dataclasses.dataclass(frozen=True)
class RockArchiveSpec:
    """Map one rock to its ZIP stem and local directory name."""

    rock: contracts.RockName
    archive_stem: str
    target_dirname: str

    def __post_init__(self) -> None:
        """Reject empty labels and paths outside the data root."""
        if not self.rock.strip():
            raise ValueError("Specify a rock.")
        _check_name(self.archive_stem)
        _check_name(self.target_dirname)


@dataclasses.dataclass(frozen=True)
class ExtractedRockDataset:
    """Identify one dataset and its inventory counts."""

    rock: contracts.RockName
    archive_path: pathlib.Path
    dataset_dir: pathlib.Path
    matched_runs: int
    failed_runs: int

    def __post_init__(self) -> None:
        """Require at least one complete run."""
        if (
            not self.rock.strip()
            or self.matched_runs < 1
            or self.failed_runs < 0
        ):
            raise ValueError(f"Invalid dataset inventory: {self.dataset_dir}")


TWELVE_ROCK_ARCHIVE_SPECS: tuple[RockArchiveSpec, ...] = tuple(
    RockArchiveSpec(contracts.RockName(rock), rock.lower(), rock.lower())
    for rock in (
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
    )
)


def resolve_rock_archive(
    archive_dir: pathlib.Path, archive_stem: str
) -> pathlib.Path:
    """Find a single ZIP file with or without the Drive copy prefix.

    Args:
        archive_dir: The directory of ZIP files.
        archive_stem: The file name without the prefix or extension.

    Returns:
        The path to the ZIP file.

    Raises:
        FileNotFoundError: Neither file exists.
        ValueError: The name is unsafe or both files exist.
    """
    _check_name(archive_stem)
    paths = [
        archive_dir / f"{prefix}{archive_stem}.zip"
        for prefix in ("", "Copy of ")
    ]
    found = [path for path in paths if path.is_file()]
    if not found:
        raise FileNotFoundError(paths[0])
    if len(found) != 1:
        raise ValueError(f"Duplicate archives for {archive_stem}.")
    return found[0]


def _unpack(source: pathlib.Path, staging: pathlib.Path) -> pathlib.Path:
    """Stream B bytes across N members in O(B + N) time and O(N) space."""
    with zipfile.ZipFile(source) as archive:
        root = preflight.dataset_root(archive.infolist()).root
        for member in archive.infolist():
            name = member.filename
            path = pathlib.PureWindowsPath(name)
            if (
                path.anchor
                or ".." in path.parts
                or "\\" in name
                or stat.S_ISLNK(member.external_attr >> 16)
            ):
                raise ValueError(f"Unsafe ZIP member: {name}")
            if (
                member.is_dir()
                or "__MACOSX" in path.parts
                or path.name == ".DS_Store"
            ):
                continue
            destination = staging / name
            if destination.exists():
                raise ValueError(f"Duplicate ZIP member: {name}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, destination.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return staging / root


def _publish(
    source: pathlib.Path, target: pathlib.Path, overwrite: bool
) -> None:
    """Restore the previous directory if publication fails."""
    if not target.exists():
        source.rename(target)
        return
    if not overwrite or not target.is_dir() or target.is_symlink():
        raise FileExistsError(target)
    backup = pathlib.Path(tempfile.mkdtemp(dir=target.parent, prefix=".old-"))
    previous = backup / target.name
    target.rename(previous)
    try:
        source.rename(target)
    except BaseException:
        previous.rename(target)
        backup.rmdir()
        raise
    shutil.rmtree(backup)


def _counts(root: pathlib.Path) -> tuple[int, int]:
    """Count N unique run IDs in O(N) time and space."""
    inputs, outputs, failed = cache.discover_run_paths(root)
    return len(inputs.keys() & outputs.keys()), len(failed)


def extract_twelve_rock_archives(
    archive_dir: pathlib.Path,
    dest_root: pathlib.Path,
    *,
    specs: Sequence[RockArchiveSpec] = TWELVE_ROCK_ARCHIVE_SPECS,
    overwrite: bool = False,
) -> tuple[ExtractedRockDataset, ...]:
    """Extract or reuse each dataset after an inventory check.

    Time is O(B + N) for B bytes and N files. Memory is O(N).

    Args:
        archive_dir: The directory of source ZIP files.
        dest_root: The local directory for the raw datasets.
        specs: The rocks in experiment order.
        overwrite: Replace a dataset only after the new copy passes checks.

    Returns:
        The verified datasets in the specified order.

    Raises:
        ValueError: A path or inventory is invalid.
        OSError: An archive is missing or the destination is unavailable.
        zipfile.BadZipFile: The ZIP file is corrupt.
    """
    dest_root.mkdir(parents=True, exist_ok=True)
    results = []
    for spec in specs:
        source = resolve_rock_archive(archive_dir, spec.archive_stem)
        target = dest_root / spec.target_dirname
        if target.is_symlink():
            raise ValueError(f"Unsafe dataset path: {target}")
        if target.exists() and not overwrite:
            counts = _counts(target)
        else:
            with tempfile.TemporaryDirectory(dir=dest_root) as temporary:
                raw = _unpack(source, pathlib.Path(temporary))
                counts = _counts(raw)
                _publish(raw, target, overwrite)
        results.append(ExtractedRockDataset(spec.rock, source, target, *counts))
    return tuple(results)
