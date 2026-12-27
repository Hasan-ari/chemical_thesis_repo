"""Check the public audit results and the command line."""

import ast
import dataclasses
import json
import pathlib
import subprocess
import sys
import zipfile

import pytest

from conditional_model_v4_12_rocks import contracts, preflight

_INPUT = (
    "{DATABASE} db.dat\n{TEMPERATURE} 25\n{POROSITY} 0.1\n"
    "{WATER_VOLUME} 1\n{GAS_VOLUME} 1\n{ALKALINITY} 1\n"
    "{NA} 1\n{MG} 1\n{CL} 1\n{CA} 1\n{H2} 1\n{CH4} 1\n"
    "{CO2} 1\n{N2} 1\n{H2S} 1\n{QUARTZ_MOLES} 1\n"
)
_OUTPUT = "time_d pH H2_g_mol Calcite\n0 7 1 2\n1 8 2 3\n2 9 3 4\n"


def _pair(
    run: str = "1", values: str = _INPUT, table: str = _OUTPUT
) -> dict[str, str]:
    return {
        f"input/{run}_Input.txt": values,
        f"output/{run}_Output.txt": table,
    }


def _archive(path: pathlib.Path, files: dict[str, str]) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, contents in files.items():
            archive.writestr(name, contents)


def _audit(
    directory: pathlib.Path, sample: int | None = None
) -> contracts.PreflightReport:
    request = contracts.PreflightRequest(
        archive_dir=directory,
        expected_archive_count=None,
        sample_runs_per_archive=sample,
        reference_contract=contracts.v2_reference_contract(),
    )
    return preflight.run_preflight(request)


def test_inventory_and_read_only_access(tmp_path: pathlib.Path) -> None:
    files = _pair() | {
        "input/2_Input.txt": _INPUT,
        "output/3_Output.txt": _OUTPUT,
        "failed/1_Input.txt": _INPUT,
        "failed/4_Input.txt": _INPUT,
    }
    path = tmp_path / "Copy of beypazari.zip"
    _archive(
        path,
        {f"root/rock/{k}": v for k, v in files.items()}
        | {"__MACOSX/input/10_Input.txt": "x", "root/.DS_Store": "x"},
    )
    before = path.read_bytes()
    report = _audit(tmp_path)
    (audit,) = report.archives
    assert audit.rock == "beypazari"
    assert audit.layout == "phreeqc_txt_dirs"
    assert audit.top_level_entries == ("root",)
    assert audit.extension_counts == ((".txt", 6),)
    assert audit.matched_runs == audit.sampled_runs == 1
    assert audit.failed_runs == 2
    assert audit.failed_overlap_runs == 1
    assert audit.missing_input_runs == audit.missing_output_runs == 1
    assert report.total_compressed_bytes == len(before)
    assert report.total_uncompressed_bytes == sum(map(len, files.values()))
    assert audit.non_finite_input_runs == 0
    assert not audit.warnings
    assert audit.n_timesteps == 3
    assert (audit.time_min, audit.time_max) == (0, 2)
    assert report.contract_summary.all_time_axes_match
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == before


def test_duplicate_rock(tmp_path: pathlib.Path) -> None:
    for name in ("Copy of beypazari.zip", "beypazari.zip"):
        _archive(tmp_path / name, _pair())
    with pytest.raises(ValueError, match="beypazari"):
        _audit(tmp_path)


def test_all_solution_units_and_alkalinity(tmp_path: pathlib.Path) -> None:
    _archive(
        tmp_path / "mica.zip",
        _pair()
        | {
            "a.phr": "SOLUTION 1\n units mol/kgw\n Alkalinity 1 as HCO3",
            "b.PHR": "solution 2\n-units mg/L # mol/kgw\nAlkalinity 2",
            "c.phr": "SOLUTION\nunits ppm\n",
            "d.phr": "SOLUTION 1\n# units mg/L\nEND\nunits mol/kgw",
            "e.phr": "SOLUTION_MASTER_SPECIES\nunits mg/L",
            "nested/f.phr": "SOLUTION 1\nunits mol/kgw\nSOLUTION 2\nunits mg/L",
            "__MACOSX/hidden.phr": "SOLUTION 1",
        },
    )
    report = _audit(tmp_path)
    findings = report.archives[0].phr_unit_findings
    assert [line.unit_system for line in findings] == [
        "mol_kgw",
        "mg_L",
        "other",
        "not_found",
        "not_found",
        "mol_kgw",
        "mg_L",
    ]
    assert findings[0].alkalinity_line == "Alkalinity 1 as HCO3"
    assert findings[1].raw_units_line == "-units mg/L # mol/kgw"
    assert findings[3].raw_units_line is None
    assert report.contract_summary.non_mol_kgw_archives == ("mica.zip",)


@pytest.mark.parametrize(
    ("moles", "areas", "expected"),
    [
        ("1.0000000001", "2", 1),
        ("3", "1", 1),
        ("3", "2", 0),
        ("0", "1", 0),
        ("3", "0", 0),
    ],
)
def test_mineral_check(
    tmp_path: pathlib.Path, moles: str, areas: str, expected: int
) -> None:
    values = _INPUT + (
        f"{{NEW_ROCK_MOLES}} {moles}\n{{NEW_ROCK_AREA}} {areas}\n"
        "{QUARTZ_AREA} 1\n{ALBITE_MOLES} 0\n"
    )
    _archive(tmp_path / "rock.zip", _pair(values=values))
    (audit,) = _audit(tmp_path).archives
    assert audit.minerals == ("ALBITE", "NEW_ROCK", "QUARTZ")
    assert audit.unknown_minerals == ("NEW_ROCK",)
    assert audit.identical_mineral_bug_runs == expected


def test_output_and_input_checks(tmp_path: pathlib.Path) -> None:
    table = "time_d pH H2_g_mol Calcite\n0 nan -1 1\n1 -2 -2 inf"
    values = _INPUT.replace("{NA} 1", "{NA} inf") + "{FE(2)} nan\n"
    _archive(tmp_path / "rock.zip", _pair(values=values, table=table))
    (audit,) = _audit(tmp_path).archives
    assert audit.non_finite_input_runs == audit.non_finite_output_runs == 1
    assert audit.negative_log_feature_counts == (("H2_g_mol", 2),)
    assert "Fe(OH)3" in audit.missing_v2_outputs
    assert "pH" not in audit.missing_v2_outputs
    assert audit.extra_outputs == ("Calcite",)
    assert "FE(2)" in audit.input_keys


@pytest.mark.parametrize(
    ("times", "valid"),
    [
        ("0 1.0000000000005 2", True),
        ("0 1.000000000002 2", False),
        ("0 1 1", False),
        ("0 1", False),
        ("0 nan 2", False),
        ("0 2 1", False),
    ],
)
def test_within_archive_time_axis(
    tmp_path: pathlib.Path, times: str, valid: bool
) -> None:
    table = "time_d pH\n" + "".join(f"{t} 7\n" for t in times.split())
    _archive(tmp_path / "a.zip", _pair() | _pair("2", table=table))
    report = _audit(tmp_path)
    assert report.archives[0].time_axis_consistent is valid
    assert report.contract_summary.all_time_axes_match is valid
    assert "H2_g_mol" in report.archives[0].missing_v2_outputs
    json.loads(contracts.report_to_json(report))


def test_time_axis_interior_and_summary(tmp_path: pathlib.Path) -> None:
    _archive(tmp_path / "a.zip", _pair())
    values = "{TEMPERATURE} 30\n{NEW_AREA} 3\n"
    table = "time_d pH\n0 7\n1.5 7\n2 8"
    _archive(tmp_path / "b.zip", _pair(values=values, table=table))
    report = _audit(tmp_path)
    first, second = report.archives
    assert first.time_axis_consistent and second.time_axis_consistent
    assert first.time_axis_sha256 != second.time_axis_sha256
    summary = report.contract_summary
    assert not summary.all_time_axes_match
    assert summary.common_input_keys == ("TEMPERATURE",)
    assert "NEW_AREA" in summary.partial_input_keys
    assert summary.common_output_columns == ("pH", "time_d")
    assert summary.new_minerals_outside_v2 == ("NEW",)
    assert "H2_g_mol" in summary.missing_v2_outputs_union


def test_unknown_layout_keeps_sibling(tmp_path: pathlib.Path) -> None:
    _archive(tmp_path / "a.zip", {"sub/a.csv": "x", "a.phr": "SOLUTION"})
    _archive(tmp_path / "b.zip", _pair())
    report = _audit(tmp_path)
    first, second = report.archives
    assert first.layout == "unknown" and first.warnings
    assert first.top_level_entries == ("a.phr", "sub")
    assert dict(first.extension_counts) == {".csv": 1, ".phr": 1}
    assert first.phr_unit_findings[0].unit_system == "not_found"
    assert second.rock == "b" and second.sampled_runs == 1
    assert report.contract_summary.unknown_layout_archives == ("a.zip",)
    assert report.contract_summary.audited_phreeqc_archives == 1
    assert "a.zip" in preflight.format_summary(report)


def test_natural_sampling(tmp_path: pathlib.Path) -> None:
    files: dict[str, str] = {}
    for run in ("run10", "run2", "run3", "run4", "run5"):
        files.update(_pair(run, f"{{KEY_{run}}} 1"))
    _archive(tmp_path / "sample.zip", files)
    (audit,) = _audit(tmp_path, 2).archives
    assert audit.matched_runs == 5 and audit.sampled_runs == 2
    assert set(audit.input_keys) == {"KEY_run2", "KEY_run10"}
    assert set(_audit(tmp_path, 3).archives[0].input_keys) == {
        "KEY_run2",
        "KEY_run4",
        "KEY_run10",
    }
    assert _audit(tmp_path).archives[0].sampled_runs == 5


def test_invalid_settings_and_count_warning(tmp_path: pathlib.Path) -> None:
    reference = contracts.v2_reference_contract()
    assert len(reference.output_features) == 26
    assert len(reference.mineral_vocab) == 17
    request = contracts.PreflightRequest(
        archive_dir=tmp_path, reference_contract=reference
    )
    assert request.sample_runs_per_archive == 25
    with pytest.raises(ValueError):
        dataclasses.replace(request, sample_runs_per_archive=0)
    with pytest.raises(ValueError):
        dataclasses.replace(request, expected_archive_count=-1)
    with pytest.raises(ValueError):
        dataclasses.replace(reference, log_output_features=("bad",))
    with pytest.warns(UserWarning, match="12"):
        report = preflight.run_preflight(request)
    assert report.total_archives == 0
    assert not report.contract_summary.all_time_axes_match


def test_cli_and_report(tmp_path: pathlib.Path) -> None:
    _archive(tmp_path / "rock.zip", _pair())
    output = tmp_path / "reports" / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "conditional_model_v4_12_rocks.cli.preflight",
            "--archive-dir",
            str(tmp_path),
            "--output-json",
            str(output),
            "--sample-runs",
            "all",
            "--expected-count",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "rock.zip" in result.stdout
    report = _audit(tmp_path)
    assert json.loads(output.read_text()) == json.loads(
        contracts.report_to_json(report)
    )
    assert preflight.write_report(report, output) == output
    with pytest.raises(ValueError):
        preflight.write_report(report, tmp_path / "rock.zip")


def test_report_cannot_overwrite_linked_archive(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "rock.zip"
    _archive(path, _pair())
    before = path.read_bytes()
    output = tmp_path / "report.json"
    output.hardlink_to(path)
    with pytest.raises(ValueError):
        preflight.write_report(_audit(tmp_path), output)
    assert path.read_bytes() == before


def test_result_validation(tmp_path: pathlib.Path) -> None:
    _archive(tmp_path / "a.zip", _pair())
    report = _audit(tmp_path)
    with pytest.raises(ValueError):
        dataclasses.replace(report, total_archives=0)
    with pytest.raises(ValueError):
        dataclasses.replace(report.archives[0], sampled_runs=2)
    with pytest.raises(ValueError):
        dataclasses.replace(
            report.contract_summary, audited_phreeqc_archives=-1
        )
    with pytest.raises(ValueError):
        contracts.PhrUnitFinding("a.phr", "mg_L", None, None)
    with pytest.raises(ValueError):
        dataclasses.replace(report.archives[0], time_axis_sha256=None)


def test_bad_zip_keeps_sibling_in_json(tmp_path: pathlib.Path) -> None:
    (tmp_path / "a.zip").write_bytes(b"not a zip")
    _archive(tmp_path / "b.zip", _pair())
    report = _audit(tmp_path)
    output = preflight.write_report(report, tmp_path / "audit.json")
    bad, good = json.loads(output.read_text())["archives"]
    assert bad["layout"] == "unknown"
    assert "BadZipFile" in bad["warnings"][0]
    assert good["sampled_runs"] == 1
    assert report.total_compressed_bytes == sum(
        path.stat().st_size for path in tmp_path.glob("*.zip")
    )


def test_unicode_run_id(tmp_path: pathlib.Path) -> None:
    _archive(tmp_path / "a.zip", _pair("²") | _pair())
    assert _audit(tmp_path).archives[0].sampled_runs == 2


def test_invalid_header_bytes(tmp_path: pathlib.Path) -> None:
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as archive:
        archive.writestr("input/1_Input.txt", _INPUT)
        archive.writestr("output/1_Output.txt", b"time_d \xff\n0 1")
    (audit,) = _audit(tmp_path).archives
    assert audit.extra_outputs == ("\ufffd",)
    assert audit.time_axis_consistent


def test_report_after_chdir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "a.zip"
    _archive(source, _pair())
    before = source.read_bytes()
    monkeypatch.chdir(tmp_path)
    report = _audit(pathlib.Path("."))
    monkeypatch.chdir(tmp_path.parent)
    output = tmp_path / "report.json"
    output.hardlink_to(source)
    with pytest.raises(ValueError):
        preflight.write_report(report, output)
    assert source.read_bytes() == before


def test_report_replaces_only_destination(tmp_path: pathlib.Path) -> None:
    report = _audit(tmp_path)
    source = tmp_path / "later.zip"
    _archive(source, _pair())
    before = source.read_bytes()
    output = tmp_path / "report.json"
    output.hardlink_to(source)
    preflight.write_report(report, output)
    assert source.read_bytes() == before
    assert json.loads(output.read_text())["total_archives"] == 0
    link = tmp_path / "link.json"
    link.symlink_to(output)
    with pytest.raises(ValueError):
        preflight.write_report(report, link)


def test_failed_overlap_with_incomplete_pairs(tmp_path: pathlib.Path) -> None:
    files = _pair() | {
        "input/2_Input.txt": _INPUT,
        "output/3_Output.txt": _OUTPUT,
        "failed/2_Input.txt": _INPUT,
        "failed/3_Input.txt": _INPUT,
    }
    _archive(tmp_path / "a.zip", files)
    (audit,) = _audit(tmp_path).archives
    assert audit.failed_overlap_runs == 2
    with pytest.raises(ValueError):
        dataclasses.replace(audit, failed_overlap_runs=3)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (_INPUT.replace("{NA} 1\n", ""), "NA"),
        (_INPUT.replace("QUARTZ_MOLES} 1", "QUARTZ_MOLES} 0"), "positive"),
        (_INPUT.replace("QUARTZ_MOLES} 1", "QUARTZ_MOLES} inf"), "positive"),
        (_INPUT + "{NA} 2\n", "duplicate"),
        (_INPUT + "{DATABASE} db.dat\n", "duplicate"),
    ],
    ids=["missing-scalar", "zero", "infinite", "duplicate", "database"],
)
def test_input_warning_per_run(
    tmp_path: pathlib.Path, values: str, message: str
) -> None:
    _archive(tmp_path / "a.zip", _pair() | _pair("2", values))
    (audit,) = _audit(tmp_path).archives
    (warning,) = audit.warnings
    assert "input/2_Input.txt" in warning
    assert message.lower() in warning.lower()


def test_logical_statements_and_comments(tmp_path: pathlib.Path) -> None:
    text = (
        "SOLUTION 1; units mol/kgw; Alkalinity 1 # ; units ppm\n"
        "END; SOLUTION 2; units mg/L; END # ; SOLUTION 3"
    )
    _archive(tmp_path / "a.zip", _pair() | {"a.phr": text})
    first, second = _audit(tmp_path).archives[0].phr_unit_findings
    assert (first.unit_system, second.unit_system) == ("mol_kgw", "mg_L")
    assert first.alkalinity_line == "Alkalinity 1"
    assert second.raw_units_line == "units mg/L"


def test_duplicate_members_keep_both_templates(tmp_path: pathlib.Path) -> None:
    first, second = "SOLUTION\nunits mol/kgw", "SOLUTION\nunits mg/L"
    path = tmp_path / "rock.zip"
    _archive(path, _pair() | {"a.phr": first})
    with zipfile.ZipFile(path, "a") as archive, pytest.warns(UserWarning):
        archive.writestr("a.phr", second)
    (audit,) = _audit(tmp_path).archives
    assert audit.uncompressed_bytes == sum(
        map(len, (_INPUT, _OUTPUT, first, second))
    )
    assert dict(audit.extension_counts)[".phr"] == 2
    assert [f.unit_system for f in audit.phr_unit_findings] == [
        "mol_kgw",
        "mg_L",
    ]
    assert any("a.phr" in warning for warning in audit.warnings)


@pytest.mark.parametrize("name", ["time_d", "pH", "run_id", "output_path"])
def test_header_conflicts(tmp_path: pathlib.Path, name: str) -> None:
    table = f"time_d pH {name}\n0 7 1\n1 7 2"
    _archive(tmp_path / "a.zip", _pair(table=table))
    (audit,) = _audit(tmp_path).archives
    assert any(
        name in warning and "output/1_Output.txt" in warning
        for warning in audit.warnings
    )
    if name == "time_d":
        assert not audit.time_axis_consistent
        assert audit.time_axis_sha256 is None


def test_text_extra_column(tmp_path: pathlib.Path) -> None:
    table = "label time_d H2_g_mol\nA 0 -1\nnan 1 2"
    _archive(tmp_path / "a.zip", _pair(table=table))
    (audit,) = _audit(tmp_path).archives
    assert audit.time_axis_consistent and audit.n_timesteps == 2
    assert audit.negative_log_feature_counts == (("H2_g_mol", 1),)
    assert audit.non_finite_output_runs == 0


@pytest.mark.parametrize(
    "member", ["failed/1_Input.txt", "input/1_Input.txt", "output/1_Output.txt"]
)
def test_stray_root(tmp_path: pathlib.Path, member: str) -> None:
    files = {f"main/{k}": v for k, v in _pair().items()}
    _archive(tmp_path / "a.zip", files | {f"other/{member}": "x"})
    (audit,) = _audit(tmp_path).archives
    assert audit.layout == "unknown"
    assert any("main/" in w and "other/" in w for w in audit.warnings)


@pytest.mark.parametrize("rows", ["1 7\n0 7", "0 7\n1", "0 7\n1 nan\nnan 7"])
def test_first_invalid_axis_does_not_set_reference(
    tmp_path: pathlib.Path, rows: str
) -> None:
    files = _pair(table=f"time_d pH\n{rows}") | _pair("2") | _pair("3")
    _archive(tmp_path / "a.zip", files)
    _archive(tmp_path / "b.zip", _pair())
    bad, good = _audit(tmp_path).archives
    assert not bad.time_axis_consistent
    assert bad.time_axis_sha256 == good.time_axis_sha256
    (warning,) = bad.warnings
    assert "output/1_Output.txt" in warning


def test_mypy_scope(tmp_path: pathlib.Path) -> None:
    pytest.importorskip("mypy")
    other = tmp_path / "outside_v4.py"
    other.write_text("def example():\n    return 1\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--follow-imports=skip", str(other)],
        cwd=pathlib.Path(__file__).parents[2],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_corrupt_utf8_member_name_keeps_sibling(
    tmp_path: pathlib.Path,
) -> None:
    bad = tmp_path / "a.zip"
    _archive(bad, {"abcd.txt": "x"})
    raw = bytearray(bad.read_bytes())
    raw = bytearray(raw.replace(b"abcd.txt", b"\xffbcd.txt"))
    # Set UTF-8 general-purpose bit flag (bit 11) in local and central headers.
    for marker in (b"PK\x03\x04", b"PK\x01\x02"):
        pos = raw.find(marker)
        flag_offset = pos + (6 if marker == b"PK\x03\x04" else 8)
        raw[flag_offset + 1] |= 0x08
    bad.write_bytes(raw)
    _archive(tmp_path / "b.zip", _pair())
    report = _audit(tmp_path)
    first, second = report.archives
    assert first.layout == "unknown"
    assert any("UnicodeDecodeError" in w for w in first.warnings)
    assert second.sampled_runs == 1


def test_encrypted_zip_member_keeps_sibling(tmp_path: pathlib.Path) -> None:
    bad = tmp_path / "a.zip"
    _archive(bad, {"a.phr": "SOLUTION 1\nunits mol/kgw\n"})
    raw = bytearray(bad.read_bytes())
    # Set traditional encryption flag (bit 0) on local and central headers.
    for marker in (b"PK\x03\x04", b"PK\x01\x02"):
        pos = raw.find(marker)
        flag_offset = pos + (6 if marker == b"PK\x03\x04" else 8)
        raw[flag_offset] |= 0x01
    bad.write_bytes(raw)
    _archive(tmp_path / "b.zip", _pair())
    report = _audit(tmp_path)
    first, second = report.archives
    assert first.layout == "unknown"
    assert any("RuntimeError" in w for w in first.warnings)
    assert second.sampled_runs == 1


def test_conflicting_units_in_same_solution_block(
    tmp_path: pathlib.Path,
) -> None:
    phr = "SOLUTION 1\nunits mg/L\nunits mol/kgw\nEND\n"
    _archive(tmp_path / "a.zip", _pair() | {"a.phr": phr})
    report = _audit(tmp_path)
    (finding,) = report.archives[0].phr_unit_findings
    assert finding.unit_system == "other"
    assert finding.raw_units_line is not None
    assert "mg/L" in finding.raw_units_line
    assert "mol/kgw" in finding.raw_units_line
    assert report.contract_summary.non_mol_kgw_archives == ("a.zip",)


def test_summary_shows_warning_count(tmp_path: pathlib.Path) -> None:
    missing = _INPUT.replace("{NA} 1\n", "")
    _archive(tmp_path / "a.zip", _pair(values=missing))
    summary = preflight.format_summary(_audit(tmp_path))
    header, row = summary.splitlines()[:2]
    assert "Warnings" in header
    assert row.endswith("\t1")


def test_colab_notebook() -> None:
    path = pathlib.Path(__file__).parents[1] / "colab_preflight_audit.ipynb"
    notebook = json.loads(path.read_text())
    sources = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert not cell["outputs"] and cell["execution_count"] is None
            source = "".join(cell["source"])
            ast.parse(source)
            sources.append(source)
    code = "\n".join(sources)
    assert "GIT_LFS_SKIP_SMUDGE" in code and "--depth" in code
    assert "Hasan-ari/chemical_thesis_repo" in code
    assert "chemical_thesis_data/newest_usable_data" in code
    assert "chemical_thesis_repo/preflight/preflight_report.json" in code
    assert "conditional_model_v4_12_rocks.cli.preflight" in code


def test_lowercase_and_padded_members(tmp_path: pathlib.Path) -> None:
    files = {
        path.lower(): value
        for run in ("10", "1", "00001")
        for path, value in _pair(run, f"{{ID_{run}}} 1").items()
    }
    _archive(tmp_path / "haymana.zip", files)
    (audit,) = _audit(tmp_path, 1).archives
    assert audit.matched_runs == 3
    assert audit.input_keys == ("ID_00001",)
    assert audit.n_timesteps == 3


@pytest.mark.parametrize("role", ["input", "output", "failed"])
def test_duplicate_case_variant(tmp_path: pathlib.Path, role: str) -> None:
    files = _pair("00001") | {"failed/00002_Input.txt": _INPUT}
    run = "00002" if role == "failed" else "00001"
    suffix = "output" if role == "output" else "input"
    files[f"{role}/{run}_{suffix}.txt"] = _INPUT
    _archive(tmp_path / "midyat.zip", files)
    with pytest.raises(ValueError, match=run):
        _audit(tmp_path)


def test_cli_v4_schema(tmp_path: pathlib.Path) -> None:
    _archive(tmp_path / "a.zip", _pair(values=_INPUT + "{CHLORITE_AREA} 1"))
    output = tmp_path / "report.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "conditional_model_v4_12_rocks.cli.preflight",
            "--archive-dir",
            str(tmp_path),
            "--output-json",
            str(output),
            "--expected-count",
            "1",
            "--schema",
            "v4",
        ],
        check=True,
    )
    payload = json.loads(output.read_text())
    assert not payload["archives"][0]["unknown_minerals"]
    assert payload["reference_schema"] == "v4_12_rocks"
    report = _audit(tmp_path)
    assert report.reference_schema == "v2"
    with pytest.raises(ValueError):
        dataclasses.replace(report, reference_schema=" ")
