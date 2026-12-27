"""Check archive safety and the on-disk dataset layout."""

import pathlib
import stat
import zipfile

import pytest

from conditional_model_v4_12_rocks import archive_extract as archives
from conditional_model_v4_12_rocks import contracts, preflight


def _extract(root: pathlib.Path, *, overwrite: bool = False) -> pathlib.Path:
    spec = archives.RockArchiveSpec(
        contracts.RockName("Haymana"), "haymana", "haymana"
    )
    (result,) = archives.extract_twelve_rock_archives(
        root, root / "data", specs=(spec,), overwrite=overwrite
    )
    assert result.matched_runs == result.failed_runs == 1
    return result.dataset_dir


def _write(root: pathlib.Path, extra: str = "") -> None:
    with zipfile.ZipFile(root / "Copy of haymana.zip", "w") as archive:
        archive.writestr("haymana/input/00001_input.txt", "data")
        archive.writestr("haymana/output/00001_Output.txt", "output")
        archive.writestr("haymana/failed/2_Input.txt", "failed")
        if extra == "symlink":
            info = zipfile.ZipInfo("haymana/link")
            info.external_attr = stat.S_IFLNK << 16
            archive.writestr(info, "../other")
        elif extra:
            archive.writestr(extra, "extra")


def test_archive_reuse_and_overwrite(tmp_path: pathlib.Path) -> None:
    _write(tmp_path)
    root = _extract(tmp_path)
    source = root / "input" / "00001_input.txt"
    source.write_text("old")
    assert _extract(tmp_path) == root
    assert source.read_text() == "old"
    _write(tmp_path, "haymana/failed/00001_input.txt")
    with pytest.raises(ValueError):
        _extract(tmp_path, overwrite=True)
    assert source.read_text() == "old"
    _write(tmp_path)
    _extract(tmp_path, overwrite=True)
    assert source.read_text() == "data"
    source.unlink()
    with pytest.raises(ValueError):
        _extract(tmp_path)


@pytest.mark.parametrize(
    "member",
    [
        "../escape",
        "/absolute",
        "C:/absolute",
        r"..\escape",
        "symlink",
        "haymana/input/00001_Input.txt",
        "haymana/failed/00001_Input.txt",
    ],
)
def test_reject_invalid_zip(tmp_path: pathlib.Path, member: str) -> None:
    _write(tmp_path, member)
    with pytest.raises(ValueError):
        _extract(tmp_path)
    assert not list((tmp_path / "data").iterdir())


def test_resolve_archive(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError):
        archives.resolve_rock_archive(tmp_path, "haymana")
    path = tmp_path / "haymana.zip"
    path.touch()
    assert archives.resolve_rock_archive(tmp_path, "haymana") == path
    _write(tmp_path)
    with pytest.raises(ValueError):
        archives.resolve_rock_archive(tmp_path, "haymana")
    with pytest.raises(ValueError):
        archives.RockArchiveSpec(contracts.RockName("Rock"), "a", "../a")


@pytest.mark.parametrize(
    "prefix", ["", "wrapper/haymana/", "export/source/haymana/"]
)
def test_shared_root(tmp_path: pathlib.Path, prefix: str) -> None:
    path = tmp_path / "haymana.zip"
    request = contracts.PreflightRequest(tmp_path, expected_archive_count=1)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(prefix + "input/1_input.txt", "data")
        archive.writestr(prefix + "output/1_output.txt", "data")
        archive.writestr(prefix + "failed/2_input.txt", "data")
    assert preflight.run_preflight(request).archives[0].layout == (
        "phreeqc_txt_dirs"
    )
    assert (_extract(tmp_path) / "input/1_input.txt").is_file()
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("other/failed/3_input.txt", "data")
    assert preflight.run_preflight(request).archives[0].layout == "unknown"
    with pytest.raises(ValueError):
        _extract(tmp_path, overwrite=True)
