"""Tests for the review-marker recorder."""

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "gate_record", Path(__file__).resolve().parent / "gate_record.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
gate_record = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate_record)
RecordError = gate_record.RecordError
fingerprint = gate_record.fingerprint
record_marker = gate_record.record_marker
script_hashes = gate_record.script_hashes


def make_folders(*, tmp_path: Path) -> tuple[Path, Path]:
    """Return a code folder with two scripts and an empty data folder of the same name."""
    code = tmp_path / "code" / "e1"
    code.mkdir(parents=True)
    (code / "a.py").write_text("x = 1\n")
    (code / "b.py").write_text("y = 2\n")
    data = tmp_path / "data" / "e1"
    data.mkdir(parents=True)
    return code, data


def write_verdict(
    *, path: Path, code: Path, marker: str, last: str = "PASS", fingerprint_text: str | None = None
) -> Path:
    """Write a verdict file for the code folder and return its path."""
    named = (
        fingerprint_text
        if fingerprint_text is not None
        else fingerprint(hashes=script_hashes(code_dir=code))
    )
    path.write_text(
        f"Findings: none.\nReview-marker: {marker}\nReviewed-fingerprint: {named}\n\n{last}\n"
    )
    return path


def record(*, tmp_path: Path, marker: str, **kwargs: str) -> Path:
    """Record a marker from a fresh verdict file written outside both folders."""
    code, data = tmp_path / "code" / "e1", tmp_path / "data" / "e1"
    verdict = write_verdict(path=tmp_path / f"{marker}.txt", code=code, marker=marker, **kwargs)
    return record_marker(code_dir=code, data_dir=data, marker=marker, verdict=verdict)  # type: ignore[arg-type]


def test_marker_written_with_hashes_the_gate_reads(tmp_path: Path) -> None:
    """The marker holds the hashes that an experiment's own gate compares."""
    code, _ = make_folders(tmp_path=tmp_path)
    path = record(tmp_path=tmp_path, marker="code_review")
    body = json.loads(path.read_text())
    assert body["scripts"] == script_hashes(code_dir=code)
    assert body["verdict_sha256"]


def test_a_fail_verdict_is_refused(tmp_path: Path) -> None:
    """A verdict that does not end in PASS writes no marker."""
    make_folders(tmp_path=tmp_path)
    with pytest.raises(RecordError, match="PASS"):
        record(tmp_path=tmp_path, marker="code_review", last="FAIL")


def test_a_verdict_for_other_files_is_refused(tmp_path: Path) -> None:
    """A verdict for an earlier version of the code writes no marker."""
    code, _ = make_folders(tmp_path=tmp_path)
    stale = fingerprint(hashes=script_hashes(code_dir=code))
    (code / "a.py").write_text("x = 2\n")
    with pytest.raises(RecordError, match="Reviewed-fingerprint"):
        record(tmp_path=tmp_path, marker="code_review", fingerprint_text=stale)


def test_one_verdict_cannot_write_two_markers(tmp_path: Path) -> None:
    """A verdict names its marker, so it cannot be reused for another marker."""
    code, data = make_folders(tmp_path=tmp_path)
    verdict = write_verdict(path=tmp_path / "v.txt", code=code, marker="code_review")
    record_marker(code_dir=code, data_dir=data, marker="code_review", verdict=verdict)
    with pytest.raises(RecordError, match="Review-marker"):
        record_marker(code_dir=code, data_dir=data, marker="fixed_code_review", verdict=verdict)


def test_markers_follow_their_order(tmp_path: Path) -> None:
    """A marker needs the earlier markers first, and they must record the current files."""
    code, _ = make_folders(tmp_path=tmp_path)
    with pytest.raises(RecordError, match="must exist before"):
        record(tmp_path=tmp_path, marker="smoke_review")
    record(tmp_path=tmp_path, marker="code_review")
    (code / "a.py").write_text("x = 3\n")
    with pytest.raises(RecordError, match="records other files"):
        record(tmp_path=tmp_path, marker="fixed_code_review")
    record(tmp_path=tmp_path, marker="code_review")
    record(tmp_path=tmp_path, marker="fixed_code_review")
    record(tmp_path=tmp_path, marker="smoke_review")


def test_a_verdict_inside_the_code_folder_is_refused(tmp_path: Path) -> None:
    """A worker can write into the code folder, so a verdict there is refused."""
    code, data = make_folders(tmp_path=tmp_path)
    verdict = write_verdict(path=code / "v.txt", code=code, marker="code_review")
    with pytest.raises(RecordError, match="lies inside"):
        record_marker(code_dir=code, data_dir=data, marker="code_review", verdict=verdict)


def test_a_symbolic_link_marker_is_refused(tmp_path: Path) -> None:
    """A marker path that is a symbolic link is never written through."""
    code, data = make_folders(tmp_path=tmp_path)
    (data / "review").mkdir()
    (data / "review" / "code_review.json").symlink_to(tmp_path / "elsewhere.json")
    verdict = write_verdict(path=tmp_path / "v.txt", code=code, marker="code_review")
    with pytest.raises(RecordError, match="symbolic link"):
        record_marker(code_dir=code, data_dir=data, marker="code_review", verdict=verdict)
