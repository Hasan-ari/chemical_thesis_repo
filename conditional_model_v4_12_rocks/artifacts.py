"""Validate regular files at the cache and experiment boundaries."""

import hashlib
import json
import pathlib
import re
import stat
from collections.abc import Sequence


def read_json(path: pathlib.Path) -> dict[str, object]:
    """Read a JSON object in O(B) time and space for B bytes.

    Args:
        path: The regular file with the object.

    Returns:
        The top-level fields.

    Raises:
        ValueError: The file is missing, linked, or invalid.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return raw


def digest(value: object) -> str:
    """Check the format of a SHA-256 digest.

    Args:
        value: The digest from a manifest.

    Returns:
        The 64 hexadecimal characters.

    Raises:
        ValueError: The digest has an invalid format.
    """
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid SHA-256 digest.")
    return value


def _sha256(path: pathlib.Path) -> str:
    """Hash B bytes in O(B) time and O(1) space."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _size(path: pathlib.Path) -> int:
    try:
        info = path.lstat()
    except FileNotFoundError as error:
        raise ValueError(f"Missing file: {path}") from error
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        raise ValueError(f"Invalid or empty file: {path}")
    return info.st_size


def file_info(path: pathlib.Path) -> dict[str, object]:
    """Describe B bytes in O(B) time and O(1) space.

    Args:
        path: The file to record.

    Returns:
        The file size in bytes and the SHA-256 digest.

    Raises:
        ValueError: The file is missing, linked, or empty.
    """
    return {"size_bytes": _size(path), "sha256": _sha256(path)}


def verify_files(
    root: pathlib.Path,
    raw: object,
    names: Sequence[str],
    *,
    deep: bool = True,
) -> dict[str, str]:
    """Check N files in O(N) space and O(N + B) time for B hashed bytes.

    Args:
        root: The directory with the files.
        raw: The manifest entries.
        names: Required relative paths from the file contract.
        deep: Read and hash the files.

    Returns:
        The recorded SHA-256 digest for each path.

    Raises:
        ValueError: A file or manifest entry fails validation.
    """
    if not isinstance(raw, dict) or raw.keys() != set(names):
        raise ValueError(f"Invalid artifact inventory: {root}")
    base = root.resolve()
    hashes: dict[str, str] = {}
    for name in names:
        path = root / name
        metadata: object = raw[name]
        if (
            not isinstance(metadata, dict)
            or path.parent.resolve() != (base / name).parent
        ):
            raise ValueError(f"Invalid artifact: {path}")
        size = metadata.get("size_bytes")
        hashes[name] = digest(metadata.get("sha256"))
        if type(size) is not int or size != _size(path):
            raise ValueError(f"Size mismatch: {path}")
        if deep and _sha256(path) != hashes[name]:
            raise ValueError(f"SHA-256 mismatch: {path}")
    return hashes
