"""Tests that the NWP run-folder name matches the store's current format and its readers."""

import importlib.util
import os
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final

import pytest
from studies.nwp_partitions import (
    INIT_TIME_FOLDER_PATTERN,
    init_time_folder_name,
    init_time_stamp,
)

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
CURRENT_FOLDER: Final[str] = "init_time=2024-04-01T00%3A00%3A00.000000Z"
"""A folder name copied from the store, written by deltalake 1.7."""


def _load(*, relative: str, name: str) -> object:
    """Import an experiment script by path, with its own folder on `sys.path`."""
    path = REPO_ROOT / relative
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def test_folder_name_matches_current_store_format() -> None:
    """A date and a datetime both give the folder name the store writes."""
    assert init_time_folder_name(run=date(2024, 4, 1)) == CURRENT_FOLDER
    assert init_time_folder_name(run=datetime(2024, 4, 1, tzinfo=UTC)) == CURRENT_FOLDER
    assert init_time_stamp(run=date(2024, 4, 1)) == CURRENT_FOLDER.removeprefix("init_time=")


def test_pattern_reads_back_the_date() -> None:
    """The pattern matches the current folder name and not the old one."""
    match = INIT_TIME_FOLDER_PATTERN.match(CURRENT_FOLDER)
    assert match is not None
    assert match.group(1) == "2024-04-01"
    assert INIT_TIME_FOLDER_PATTERN.match("init_time=2024-04-01%2000%3A00%3A00.000000") is None


@pytest.mark.skipif(
    not os.environ.get("NGED_S3_BUCKET_URL"), reason="the contracts package needs its settings"
)
@pytest.mark.parametrize(
    ("pattern", "name"),
    [
        ("ml-experiments/00048-*/e00048_build_frames.py", "e00048_build_frames"),
        (
            "ml-experiments/00033-*/e00033_build_ens_after_training.py",
            "e00033_build_ens_after_training",
        ),
        ("ml-experiments/00099-*/e00099_build_members.py", "e00099_build_members"),
    ],
)
def test_experiment_partition_path_agrees(pattern: str, name: str) -> None:
    """The `partition_path` of an experiment script names the same folder as the helper."""
    relative = next(iter(REPO_ROOT.glob(pattern))).relative_to(REPO_ROOT).as_posix()
    module = _load(relative=relative, name=name)
    folder = module.partition_path(run=datetime(2024, 4, 1, tzinfo=UTC))  # ty: ignore[unresolved-attribute]
    assert folder.name == CURRENT_FOLDER
