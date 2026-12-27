"""Audit PHREEQC ZIP files without extraction or unit conversion."""

import collections
import hashlib
import math
import os
import pathlib
import re
import struct
import tempfile
import warnings
import zipfile
import zlib
from collections.abc import Iterator

from conditional_model_v4_12_rocks import contracts

_TIME_TOLERANCE = 1e-12
_MIN_MINERALS = 2
_INPUT_LINE = re.compile(r"^\s*\{([^}]+)\}\s*(.*)$")
_MINERAL = re.compile(r"(.+)_(MOLES|AREA)")
_UNIT_SYSTEMS: dict[str, contracts.DetectedUnitSystem] = {
    "mol/kgw": "mol_kgw",
    "mg/l": "mg_L",
}
_BLOCK_END = re.compile(
    r"END|USE|SAVE|MIX|KINETICS|RATES|REACTION|TRANSPORT|EXCHANGE|SURFACE|"
    r"PHASES|PRINT|KNOBS|ADVECTION|TITLE|[A-Z]+_[A-Z_]+"
)


def _discover(
    directory: pathlib.Path,
) -> dict[contracts.RockName, pathlib.Path]:
    """Index A archives in O(A log A) time and O(A) space."""
    paths: dict[contracts.RockName, pathlib.Path] = {}
    for path in sorted(directory.glob("*.zip")):
        if not path.is_file():
            continue
        rock = contracts.RockName(path.stem.removeprefix("Copy of ").strip())
        if not rock or rock in paths:
            raise ValueError(f"Empty or duplicate rock name: {rock!r}")
        paths[rock] = path
    return paths


def _members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    """Keep each of N data files in O(N) time and space."""
    return [
        info
        for info in archive.infolist()
        if not info.is_dir()
        and "__MACOSX" not in info.filename.split("/")
        and info.filename.rsplit("/", 1)[-1] != ".DS_Store"
    ]


class _LayoutError(ValueError):
    """Indicate that the ZIP does not contain one dataset root."""


class _Runs:
    """Index run IDs for one candidate dataset root."""

    def __init__(self, root: str) -> None:
        self.root = root
        self.inputs: dict[str, str] = {}
        self.outputs: dict[str, str] = {}
        self.failed: dict[str, str] = {}


def dataset_root(members: list[zipfile.ZipInfo]) -> _Runs:
    """Find one dataset in O(N) time and space for N ZIP members.

    Args:
        members: All ZIP entries, including empty directories.

    Returns:
        The root prefix and run paths for each role.

    Raises:
        ValueError: The layout is ambiguous or a run ID occurs twice.
    """
    roots: dict[str, _Runs] = {}
    for info in members:
        path = pathlib.PurePosixPath(info.filename)
        if "__MACOSX" in path.parts or path.name == ".DS_Store":
            continue
        folder = path if info.is_dir() else path.parent
        if folder.name not in {"input", "output", "failed"}:
            continue
        prefix = folder.parent.as_posix()
        root = "" if prefix == "." else prefix + "/"
        if root not in roots:
            roots[root] = _Runs(root)
        if not info.is_dir():
            _index_run(roots[root], folder.name, info.filename)
    if len(roots) != 1:
        names = ", ".join(root or "./" for root in roots) or "none"
        raise _LayoutError(f"Expected one dataset root. Found roots: {names}.")
    runs = next(iter(roots.values()))
    if not runs.inputs or not runs.outputs:
        raise _LayoutError(f"Invalid dataset root: {runs.root or './'}")
    return runs


def _index_run(runs: _Runs, folder: str, path: str) -> None:
    """Index a file name of length L in O(L) time and space."""
    name = path.rsplit("/", 1)[-1]
    suffix = "_output.txt" if folder == "output" else "_input.txt"
    if not name.lower().endswith(suffix) or len(name) == len(suffix):
        return
    paths = {
        "failed": runs.failed,
        "input": runs.inputs,
        "output": runs.outputs,
    }[folder]
    run = name[: -len(suffix)]
    if run in paths:
        raise ValueError(f"Duplicate run ID {run!r} in {runs.root}{folder}.")
    paths[run] = path


def _statements(raw: bytes) -> Iterator[tuple[str, list[str]]]:
    """Split L bytes in O(L) time and space. Keep single-line evidence."""
    line = raw.decode("utf-8-sig", errors="replace").strip()
    statements = line.partition("#")[0].split(";")
    for statement in statements:
        if parts := statement.split():
            yield (line if len(statements) == 1 else statement.strip()), parts


def _phr_findings(
    archive: zipfile.ZipFile, info: zipfile.ZipInfo
) -> Iterator[contracts.PhrUnitFinding]:
    """Scan B bytes in O(B) time and O(L) space for maximum line length L."""
    active = found = False
    units = alkalinity = None
    system: contracts.DetectedUnitSystem = "not_found"
    path = info.filename
    with archive.open(info) as stream:
        statements = (s for raw in stream for s in _statements(raw))
        for line, parts in statements:
            key = parts[0].lstrip("-").upper()
            if key == "SOLUTION" or _BLOCK_END.fullmatch(key):
                if active:
                    yield contracts.PhrUnitFinding(
                        path, system, units, alkalinity
                    )
                active = key == "SOLUTION"
                found |= active
                units = alkalinity = None
                system = "not_found"
            elif active and key == "UNITS" and len(parts) > 1:
                detected = _UNIT_SYSTEMS.get(parts[1].lower(), "other")
                if units is None:
                    units = line
                    system = detected
                else:
                    units = f"{units} | {line}"
                    if detected != system:
                        system = "other"
            elif active and key == "ALKALINITY":
                alkalinity = line
    if active or not found:
        yield contracts.PhrUnitFinding(path, system, units, alkalinity)


def _natural_key(run: str) -> tuple[str | int, ...]:
    """Split digit groups in O(L) time and space for L characters."""
    return tuple(
        int(part) if part.isascii() and part.isdigit() else part
        for part in re.split(r"([0-9]+)", run)
    )


def _sample(matched: set[str], limit: int | None) -> list[str]:
    """Select evenly spaced IDs in O(N log N) time and O(N) space."""
    ordered = sorted(matched, key=lambda run: (_natural_key(run), run))
    if limit is None or limit >= len(ordered):
        return ordered
    if limit == 1:
        return ordered[:1]
    return [
        ordered[round(i * (len(ordered) - 1) / (limit - 1))]
        for i in range(limit)
    ]


def _identical(values: list[float]) -> bool:
    """Compare M positive values in O(M) time and O(1) extra space."""
    return len(values) >= _MIN_MINERALS and all(
        math.isclose(value, values[0]) for value in values
    )


class _Samples:
    """Accumulate counts and keep one reference time axis per archive."""

    def __init__(self, reference: contracts.DataContract) -> None:
        self.reference = reference
        self.required = (
            set(reference.scalar_features) - reference.optional_scalars
        )
        self.keys: set[str] = set()
        self.minerals: set[str] = set()
        self.columns: set[str] = set()
        self.missing: set[str] = set()
        self.negatives: collections.Counter[str] = collections.Counter()
        self.bad_inputs = self.bad_outputs = self.identical = 0
        self.axis: list[float] = []
        self.consistent = True
        self.warnings: list[str] = []

    def read_input(self, archive: zipfile.ZipFile, path: str) -> None:
        """Scan B input bytes in O(B + K log K) time and O(K) space for K keys.

        Args:
            archive: The open ZIP file.
            path: The input member for one run.

        Raises:
            zipfile.BadZipFile: The member fails the ZIP integrity check.
        """
        seen: set[str] = set()
        values: dict[str, float] = {}
        with archive.open(path) as stream:
            for raw in stream:
                line = raw.decode("utf-8-sig", errors="replace")
                match = _INPUT_LINE.match(line)
                if not match:
                    continue
                key, value = match.groups()
                if key in seen:
                    self.warnings.append(f"{path}: Duplicate input key {key}.")
                seen.add(key)
                if mineral := _MINERAL.fullmatch(key):
                    self.minerals.add(mineral[1])
                if key == "DATABASE":
                    continue
                try:
                    values[key] = float(value)
                except ValueError:
                    self.warnings.append(f"{path}: Invalid value for {key}.")
        self.keys.update(seen)
        if missing := sorted(self.required - seen):
            self.warnings.append(
                f"{path}: Missing scalars: {', '.join(missing)}."
            )
        self.bad_inputs += not all(map(math.isfinite, values.values()))
        self._check_minerals(values, path)

    def _check_minerals(self, values: dict[str, float], path: str) -> None:
        """Check mineral amounts and areas in O(K) time and space for K keys."""
        positive = {
            key.removesuffix("_MOLES"): value
            for key, value in values.items()
            if key.endswith("_MOLES") and value > 0 and math.isfinite(value)
        }
        if not positive:
            self.warnings.append(
                f"{path}: No mineral with positive finite moles."
            )
        areas = [values.get(f"{name}_AREA", 0.0) for name in positive]
        self.identical += _identical(list(positive.values())) or _identical(
            [area for area in areas if area > 0 and math.isfinite(area)]
        )

    def _output_fields(
        self, names: list[str], path: str
    ) -> list[tuple[int, str]]:
        """Select C columns for F features in O(C + F) time and space."""
        counts = collections.Counter(names)
        self.columns.update(names)
        features = set(self.reference.output_features)
        self.missing.update(features.difference(names))
        for name, count in counts.items():
            if count > 1:
                self.warnings.append(f"{path}: Duplicate output column {name}.")
            if name in {"run_id", "output_path"}:
                self.warnings.append(f"{path}: Reserved output column {name}.")
        if counts["time_d"] == 1:
            features.add("time_d")
        return [(i, name) for i, name in enumerate(names) if name in features]

    def read_output(self, archive: zipfile.ZipFile, path: str) -> None:
        """Scan T rows and C columns in O(T*C) time and O(T+C) space.

        Args:
            archive: The open ZIP file.
            path: The output member for one run. The time unit is days.

        Raises:
            zipfile.BadZipFile: The member fails the ZIP integrity check.
        """
        times: list[float] = []
        finite = complete = True
        with archive.open(path) as stream:
            rows = (line for line in stream if line.strip())
            header = next(rows, b"").decode("utf-8-sig", errors="replace")
            names = header.split()
            fields = self._output_fields(names, path)
            logs = set(self.reference.log_output_features)
            for line in rows:
                row = line.split()
                try:
                    if len(row) != len(names):
                        raise ValueError("Invalid column count.")
                    values = [(name, float(row[i])) for i, name in fields]
                except ValueError as error:
                    self.warnings.append(f"{path}: {error}")
                    complete = False
                    continue
                for name, value in values:
                    finite &= math.isfinite(value)
                    if name == "time_d":
                        times.append(value)
                    elif name in logs and value < 0 and math.isfinite(value):
                        self.negatives[name] += 1
        self.bad_outputs += not finite
        if complete and names.count("time_d") <= 1:
            self._check_axis(times, path)
        else:
            self.consistent = False

    def _check_axis(self, times: list[float], path: str) -> None:
        """Compare T days in O(T) time and O(1) extra space."""
        if not times or not all(map(math.isfinite, times)):
            self.consistent = False
            self.warnings.append(f"{path}: Missing or non-finite time_d.")
            return
        if any(times[i] <= times[i - 1] for i in range(1, len(times))):
            self.consistent = False
            self.warnings.append(f"{path}: time_d must increase strictly.")
            return
        if not self.axis:
            self.axis = times
        elif len(times) != len(self.axis) or any(
            abs(a - b) > _TIME_TOLERANCE
            for a, b in zip(times, self.axis, strict=True)
        ):
            self.consistent = False
            self.warnings.append(f"{path}: Inconsistent time_d.")


def _axis_digest(times: list[float]) -> str | None:
    """Hash T float64 days in O(T) time and O(1) extra space."""
    if not times:
        return None
    digest = hashlib.sha256()
    for day in times:
        digest.update(struct.pack(">d", day or 0.0))
    return digest.hexdigest()


class _Inventory:
    """Keep archive metadata and the complete run index."""

    def __init__(self, path: pathlib.Path, rock: contracts.RockName) -> None:
        self.path = path
        self.rock = rock
        self.compressed = self.size = 0
        self.entries: tuple[str, ...] = ()
        self.extensions: tuple[tuple[str, int], ...] = ()
        self.findings: tuple[contracts.PhrUnitFinding, ...] = ()
        self.layout: contracts.ArchiveLayout = "unknown"
        self.runs = _Runs("")
        self.matched: set[str] = set()
        self.warnings: list[str] = []

    def scan(self, archive: zipfile.ZipFile) -> None:
        """Scan N paths and B bytes in O(N log N + B) time and O(N+B) space.

        Args:
            archive: The open ZIP file.
        """
        members = sorted(_members(archive), key=lambda info: info.filename)
        paths = collections.Counter(info.filename for info in members)
        for path, count in paths.items():
            if count > 1:
                self.warnings.append(f"Duplicate ZIP member: {path}.")
        self.size = sum(info.file_size for info in members)
        self.entries = tuple(sorted({p.partition("/")[0] for p in paths}))
        extensions = collections.Counter(
            pathlib.PurePosixPath(info.filename).suffix.lower()
            for info in members
        )
        self.extensions = tuple(sorted(extensions.items()))
        self.findings = tuple(
            finding
            for info in members
            if info.filename.lower().endswith(".phr")
            for finding in _phr_findings(archive, info)
        )
        try:
            self.runs = dataset_root(archive.infolist())
        except _LayoutError as error:
            self.warnings.append(str(error))
            return
        self.layout = "phreeqc_txt_dirs"
        self.matched = self.runs.inputs.keys() & self.runs.outputs.keys()
        if not self.matched:
            self.warnings.append("No matching input and output files.")


def _result(
    index: _Inventory, sample: _Samples, count: int
) -> contracts.RockArchiveAudit:
    """Use O(N+T+F log F) time and O(N+F) space for N IDs, T days, F fields."""
    runs = index.runs
    axis = sample.axis
    new = sample.minerals.difference(sample.reference.mineral_vocab)
    extra = sample.columns.difference(sample.reference.output_features)
    return contracts.RockArchiveAudit(
        zip_name=index.path.name,
        rock=index.rock,
        layout=index.layout,
        compressed_bytes=index.compressed,
        uncompressed_bytes=index.size,
        top_level_entries=index.entries,
        extension_counts=index.extensions,
        matched_runs=len(index.matched),
        failed_runs=len(runs.failed),
        missing_input_runs=len(runs.outputs.keys() - runs.inputs.keys()),
        missing_output_runs=len(runs.inputs.keys() - runs.outputs.keys()),
        failed_overlap_runs=len(
            (runs.inputs.keys() | runs.outputs.keys()) & runs.failed.keys()
        ),
        phr_unit_findings=index.findings,
        sampled_runs=count,
        input_keys=tuple(sorted(sample.keys)),
        minerals=tuple(sorted(sample.minerals)),
        unknown_minerals=tuple(sorted(new)),
        identical_mineral_bug_runs=sample.identical,
        output_columns=tuple(sorted(sample.columns)),
        missing_v2_outputs=tuple(sorted(sample.missing)),
        extra_outputs=tuple(sorted(extra - {"time_d"})),
        n_timesteps=len(axis) or None,
        time_min=min(axis, default=None),
        time_max=max(axis, default=None),
        time_axis_consistent=bool(axis) and sample.consistent,
        time_axis_sha256=_axis_digest(axis),
        non_finite_input_runs=sample.bad_inputs,
        non_finite_output_runs=sample.bad_outputs,
        negative_log_feature_counts=tuple(sorted(sample.negatives.items())),
        warnings=tuple(index.warnings + sample.warnings),
    )


def _audit(
    path: pathlib.Path,
    rock: contracts.RockName,
    request: contracts.PreflightRequest,
) -> contracts.RockArchiveAudit:
    """Scan N paths and B bytes in O(N log N + B) time and O(N+B) space."""
    index = _Inventory(path, rock)
    sample = _Samples(request.reference_contract)
    try:
        index.compressed = path.stat().st_size
        with zipfile.ZipFile(path) as archive:
            index.scan(archive)
            selected = _sample(index.matched, request.sample_runs_per_archive)
            for run in selected:
                sample.read_input(archive, index.runs.inputs[run])
                sample.read_output(archive, index.runs.outputs[run])
    except (
        zipfile.BadZipFile,
        NotImplementedError,
        OSError,
        RuntimeError,
        UnicodeDecodeError,
        zlib.error,
    ) as exc:
        index.layout = "unknown"
        index.warnings.append(f"{path.name}: {type(exc).__name__}: {exc}")
        return _result(index, _Samples(request.reference_contract), 0)
    return _result(index, sample, len(selected))


def _summary(
    archives: tuple[contracts.RockArchiveAudit, ...],
) -> contracts.ContractDiffSummary:
    """Compare F recorded fields in O(F log F) time and O(F) space."""
    known = [a for a in archives if a.layout == "phreeqc_txt_dirs"]
    keys = [set(a.input_keys) for a in known]
    columns = [set(a.output_columns) for a in known]
    common = set.intersection(*keys) if keys else set()
    outputs = set.intersection(*columns) if columns else set()
    minerals = {m for a in known for m in a.minerals}
    new = {m for a in known for m in a.unknown_minerals}
    missing = {name for a in known for name in a.missing_v2_outputs}
    return contracts.ContractDiffSummary(
        audited_phreeqc_archives=len(known),
        unknown_layout_archives=tuple(
            a.zip_name for a in archives if a.layout == "unknown"
        ),
        common_input_keys=tuple(sorted(common)),
        partial_input_keys=tuple(sorted(set().union(*keys) - common)),
        all_minerals=tuple(sorted(minerals)),
        new_minerals_outside_v2=tuple(sorted(new)),
        common_output_columns=tuple(sorted(outputs)),
        missing_v2_outputs_union=tuple(sorted(missing)),
        non_mol_kgw_archives=tuple(
            a.zip_name
            for a in known
            if not a.phr_unit_findings
            or any(f.unit_system != "mol_kgw" for f in a.phr_unit_findings)
        ),
        all_time_axes_match=(
            all(a.time_axis_consistent for a in known)
            and len({a.time_axis_sha256 for a in known}) == 1
        ),
    )


def run_preflight(
    request: contracts.PreflightRequest,
) -> contracts.PreflightReport:
    """Audit ZIP files in name order. Do not extract the members.

    For N paths and B bytes read, time is O(N log N + B). Space is O(N + B)
    in the worst case. Each table needs only one row and its time axis.

    Args:
        request: The archive directory, limits, and reference features.

    Returns:
        Archive results and differences from the reference.

    Raises:
        ValueError: An archive name or a run ID is ambiguous.
    """
    paths = _discover(request.archive_dir)
    expected = request.expected_archive_count
    if expected is not None and len(paths) != expected:
        warnings.warn(
            f"Expected {expected} archives. Found {len(paths)}.",
            stacklevel=2,
        )
    archives = tuple(
        _audit(path, rock, request) for rock, path in paths.items()
    )
    return contracts.PreflightReport(
        archive_dir=str(request.archive_dir),
        total_archives=len(archives),
        total_compressed_bytes=sum(a.compressed_bytes for a in archives),
        total_uncompressed_bytes=sum(a.uncompressed_bytes for a in archives),
        archives=archives,
        contract_summary=_summary(archives),
        reference_schema=request.reference_contract.schema_version,
    )


def write_report(
    report: contracts.PreflightReport, output_path: pathlib.Path
) -> pathlib.Path:
    """Write B JSON bytes in O(B) time and space.

    Args:
        report: The audit results.
        output_path: The destination JSON file.

    Returns:
        The path of the report.

    Raises:
        ValueError: The destination can overwrite an archive.
        OSError: The destination is not writable.
    """
    if output_path.suffix.lower() != ".json" or output_path.is_symlink():
        raise ValueError("Use a .json file for the report.")
    if output_path.exists():
        for archive in report.archives:
            source = pathlib.Path(report.archive_dir) / archive.zip_name
            if source.exists() and output_path.samefile(source):
                raise ValueError("The report path points to an archive.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent, delete=False
        ) as stream:
            temporary = pathlib.Path(stream.name)
            stream.write(contracts.report_to_json(report))
        os.replace(temporary, output_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output_path


def format_summary(report: contracts.PreflightReport) -> str:
    """Format A archives and W warnings in O(A + W) time and space.

    Args:
        report: The audit results.

    Returns:
        A table with one row per archive and the time axis check.
    """
    lines = [
        "Archive\tLayout\tMatched\tFailed\tSampled\tIdentical\tTime OK\t"
        "Warnings"
    ]
    for audit in report.archives:
        lines.append(
            f"{audit.zip_name}\t{audit.layout}\t{audit.matched_runs}\t"
            f"{audit.failed_runs}\t{audit.sampled_runs}\t"
            f"{audit.identical_mineral_bug_runs}\t"
            f"{audit.time_axis_consistent}\t{len(audit.warnings)}"
        )
    summary = report.contract_summary
    lines.append(f"Archives: {report.total_archives}")
    lines.append(f"Time axes match: {summary.all_time_axes_match}")
    lines.append(f"New minerals: {', '.join(summary.new_minerals_outside_v2)}")
    lines.append(
        f"Missing outputs: {', '.join(summary.missing_v2_outputs_union)}"
    )
    lines.append(f"Check units: {', '.join(summary.non_mol_kgw_archives)}")
    return "\n".join(lines)
