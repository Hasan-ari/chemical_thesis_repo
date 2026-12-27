"""Define the archive audit request and its immutable results.

The v2 models use conditional_model_v1.data. Import its feature lists to
compare the archives with the same columns that the v2 loader uses.
"""

import dataclasses
import json
import math
import pathlib
from typing import Literal, NewType

from conditional_model_v1 import data

RockName = NewType("RockName", str)
ArchiveLayout = Literal["phreeqc_txt_dirs", "unknown"]
DetectedUnitSystem = Literal["mol_kgw", "mg_L", "other", "not_found"]


@dataclasses.dataclass(frozen=True)
class DataContract:
    """Specify the feature names for comparison in their original order."""

    scalar_features: tuple[str, ...]
    optional_scalars: frozenset[str]
    mineral_vocab: tuple[str, ...]
    output_features: tuple[str, ...]
    log_output_features: tuple[str, ...]
    schema_version: str

    def __post_init__(self) -> None:
        """Reject empty, duplicate, or inconsistent feature names."""
        groups = (
            self.scalar_features,
            self.mineral_vocab,
            self.output_features,
            self.log_output_features,
        )
        if not self.schema_version.strip() or not self.output_features:
            raise ValueError("Specify the schema version and output features.")
        for names in groups:
            if len(set(names)) != len(names) or any(
                not n.strip() for n in names
            ):
                raise ValueError("Use unique, nonempty feature names.")
        if not self.optional_scalars.issubset(self.scalar_features):
            raise ValueError("Optional scalars must be scalar features.")
        if not set(self.log_output_features).issubset(self.output_features):
            raise ValueError("Log features must be output features.")


def v2_reference_contract() -> DataContract:
    """Build the v2 reference with the Factory pattern.

    Returns:
        The eight-rock feature lists. Validation uses O(F) time and space
        for F feature names.
    """
    return DataContract(
        scalar_features=data.SCALAR_CONDITION_FEATURES,
        optional_scalars=data.OPTIONAL_SCALAR_CONDITION_FEATURES,
        mineral_vocab=data.MINERAL_VOCAB,
        output_features=data.OUTPUT_FEATURES,
        log_output_features=data.LOG_OUTPUT_FEATURES,
        schema_version="v2",
    )


@dataclasses.dataclass(frozen=True)
class PreflightRequest:
    """Set the archive directory and limits. None removes a limit."""

    archive_dir: pathlib.Path
    expected_archive_count: int | None = 12
    sample_runs_per_archive: int | None = 25
    reference_contract: DataContract = dataclasses.field(
        default_factory=v2_reference_contract
    )

    def __post_init__(self) -> None:
        """Reject invalid counts and missing directories."""
        for count in (
            self.expected_archive_count,
            self.sample_runs_per_archive,
        ):
            if count is not None and (type(count) is not int or count < 1):
                raise ValueError(
                    "Use a positive integer or None for each limit."
                )
        if not self.archive_dir.is_dir():
            raise ValueError(f"Missing archive directory: {self.archive_dir}")
        object.__setattr__(self, "archive_dir", self.archive_dir.resolve())


@dataclasses.dataclass(frozen=True)
class PhrUnitFinding:
    """Keep the source lines for one SOLUTION block or a missing block."""

    member_path: str
    unit_system: DetectedUnitSystem
    raw_units_line: str | None
    alkalinity_line: str | None

    def __post_init__(self) -> None:
        """Check that the classification has source evidence."""
        if not self.member_path.strip():
            raise ValueError("Specify the template path.")
        if (self.unit_system == "not_found") != (self.raw_units_line is None):
            raise ValueError("The unit classification conflicts with the line.")


@dataclasses.dataclass(frozen=True)
class RockArchiveAudit:
    """Store the complete inventory and sample results. Time uses days."""

    zip_name: str
    rock: RockName
    layout: ArchiveLayout
    compressed_bytes: int
    uncompressed_bytes: int
    top_level_entries: tuple[str, ...]
    extension_counts: tuple[tuple[str, int], ...]
    matched_runs: int
    failed_runs: int
    missing_input_runs: int
    missing_output_runs: int
    failed_overlap_runs: int
    phr_unit_findings: tuple[PhrUnitFinding, ...]
    sampled_runs: int
    input_keys: tuple[str, ...]
    minerals: tuple[str, ...]
    unknown_minerals: tuple[str, ...]
    identical_mineral_bug_runs: int
    output_columns: tuple[str, ...]
    missing_v2_outputs: tuple[str, ...]
    extra_outputs: tuple[str, ...]
    n_timesteps: int | None
    time_min: float | None
    time_max: float | None
    time_axis_consistent: bool
    time_axis_sha256: str | None
    non_finite_input_runs: int
    non_finite_output_runs: int
    negative_log_feature_counts: tuple[tuple[str, int], ...]
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        """Check the inventory, sample counts, and time bounds."""
        if not self.rock.strip() or not self.zip_name.strip():
            raise ValueError("Specify the rock and archive names.")
        counts = (
            self.compressed_bytes,
            self.uncompressed_bytes,
            self.missing_input_runs,
            self.missing_output_runs,
        )
        if min(counts) < 0 or not 0 <= self.sampled_runs <= self.matched_runs:
            raise ValueError("Invalid archive inventory.")
        unmatched = self.missing_input_runs + self.missing_output_runs
        max_overlap = min(self.failed_runs, self.matched_runs + unmatched)
        if not 0 <= self.failed_overlap_runs <= max_overlap:
            raise ValueError("Invalid failed run count.")
        for count in (
            self.identical_mineral_bug_runs,
            self.non_finite_input_runs,
            self.non_finite_output_runs,
        ):
            if not 0 <= count <= self.sampled_runs:
                raise ValueError("Invalid sample count.")
        if self.time_axis_consistent and self.time_axis_sha256 is None:
            raise ValueError("Missing time axis digest.")
        if self.n_timesteps is None:
            if self.time_axis_sha256 is not None:
                raise ValueError("Missing time axis.")
        elif (
            self.n_timesteps < 1
            or self.time_min is None
            or self.time_max is None
            or not math.isfinite(self.time_min)
            or not math.isfinite(self.time_max)
            or self.time_min > self.time_max
        ):
            raise ValueError("Invalid time bounds.")


@dataclasses.dataclass(frozen=True)
class ContractDiffSummary:
    """Compare the sampled features across recognized archives."""

    audited_phreeqc_archives: int
    unknown_layout_archives: tuple[str, ...]
    common_input_keys: tuple[str, ...]
    partial_input_keys: tuple[str, ...]
    all_minerals: tuple[str, ...]
    new_minerals_outside_v2: tuple[str, ...]
    common_output_columns: tuple[str, ...]
    missing_v2_outputs_union: tuple[str, ...]
    non_mol_kgw_archives: tuple[str, ...]
    all_time_axes_match: bool

    def __post_init__(self) -> None:
        """Check that the feature groups agree."""
        if self.audited_phreeqc_archives < 0:
            raise ValueError("The archive count cannot be negative.")
        if set(self.common_input_keys).intersection(self.partial_input_keys):
            raise ValueError("Common keys cannot be partial keys.")
        if not set(self.new_minerals_outside_v2).issubset(self.all_minerals):
            raise ValueError("The mineral list omits a new mineral.")


@dataclasses.dataclass(frozen=True)
class PreflightReport:
    """Store each archive result and the totals for the directory."""

    archive_dir: str
    total_archives: int
    total_compressed_bytes: int
    total_uncompressed_bytes: int
    archives: tuple[RockArchiveAudit, ...]
    contract_summary: ContractDiffSummary
    reference_schema: str = "v2"

    def __post_init__(self) -> None:
        """Check the totals in O(A) time and O(1) space for A archives."""
        if not self.reference_schema.strip():
            raise ValueError("Specify a reference schema.")
        if not self.archive_dir.strip() or self.total_archives != len(
            self.archives
        ):
            raise ValueError("Invalid directory or archive count.")
        if self.total_compressed_bytes != sum(
            item.compressed_bytes for item in self.archives
        ) or self.total_uncompressed_bytes != sum(
            item.uncompressed_bytes for item in self.archives
        ):
            raise ValueError("The byte counts do not match the archives.")


def report_to_json(report: PreflightReport) -> str:
    """Encode the report in O(B) time and space for B output bytes.

    Args:
        report: The complete audit.

    Returns:
        The JSON text with a final newline.

    Raises:
        ValueError: The report contains a non-finite number.
    """
    return (
        json.dumps(dataclasses.asdict(report), indent=2, allow_nan=False) + "\n"
    )


_V4_SCALARS = (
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
_V4_OPTIONAL_SCALARS = frozenset(
    [
        "HCO3",
        "SO4",
        "S(6)",
        "NA",
        "MG",
        "CL",
        "CA",
        "K",
        "MN",
        "FE(2)",
        "SI",
        "AL",
    ]
)
_V4_MINERALS = (
    "ALBITE",
    "ANDALUSITE",
    "ANHYDRITE",
    "BARITE",
    "CALCITE",
    "CHLORITE",
    "DOLOMITE",
    "EPIDOTE",
    "HALITE",
    "HEMATITE",
    "ILLITE",
    "KAOLINITE",
    "KFELDSPAR",
    "MONTMORILLONITE",
    "MONTMOR_CA",
    "MONTMOR_NA",
    "MUSCOVITE",
    "NORTHUPITE",
    "PARAGONITE",
    "PYRITE",
    "QUARTZ",
    "SEARLESITE",
    "SHORTITE",
    "TRONA",
)


def v4_twelve_rock_contract() -> DataContract:
    """Build the twelve-rock contract with the Factory pattern.

    Returns:
        The v4 conditions and shared v1 outputs. Time and space are O(F)
        for F features.
    """
    return DataContract(
        scalar_features=_V4_SCALARS,
        optional_scalars=_V4_OPTIONAL_SCALARS,
        mineral_vocab=_V4_MINERALS,
        output_features=data.OUTPUT_FEATURES,
        log_output_features=data.LOG_OUTPUT_FEATURES,
        schema_version="v4_12_rocks",
    )


def mineral_condition_features(contract: DataContract) -> tuple[str, ...]:
    """List moles before areas in O(M) time and space for M minerals.

    Args:
        contract: The mineral order for the model.

    Returns:
        Two blocks of M names each.
    """
    return tuple(
        f"{name}_{suffix}"
        for suffix in ("MOLES", "AREA")
        for name in contract.mineral_vocab
    )


def condition_features(contract: DataContract) -> tuple[str, ...]:
    """List F static conditions in O(F) time and space.

    Args:
        contract: The scalar and mineral order for the model.

    Returns:
        The feature names without time or rock labels.
    """
    return contract.scalar_features + mineral_condition_features(contract)
