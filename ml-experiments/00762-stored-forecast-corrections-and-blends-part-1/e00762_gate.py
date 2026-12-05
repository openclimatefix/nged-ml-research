"""Experiment 762: the marker gate that the sealed origins and the held-out refit sit behind.

The sealed GSP block (origins 2026-07 to 2026-10) and the held-out 2026-08 Primary refit read data
that no development decision may have seen. `require_marker_commit` refuses to open either unless
the marker file names a commit that holds the finished development verdict. Four conditions must
hold:

- the marker's first word is a 40-character commit hash;
- that commit is an ancestor of HEAD (git runs with the code folder as its working directory);
- the development report file exists (for the GSPs `scores_dev/verdict.json`, for the Primaries the
  development readouts); and
- the plan page at that commit no longer says `status: planned`, so the verdict was committed with
  the written-up page.
"""

import re
import subprocess
from pathlib import Path
from typing import Final

PLAN_PATH: Final[str] = (
    "docs/ml-experiments/00762-stored-forecast-corrections-and-blends-part-1/result.md"
)
"""The plan page, relative to the repository root (the form that `git show commit:path` takes)."""
PLANNED_STATUS: Final[str] = "status: planned"
HASH_PATTERN: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{40}")


class GateError(RuntimeError):
    """A sealed or held-out read was asked for without a valid development marker."""


def result_text_at(*, commit: str, code_dir: Path) -> str:
    """Return the plan page as it stands at a commit.

    Args:
        commit: The commit hash to read the page at.
        code_dir: The folder git runs in (a folder inside the repository).

    Returns:
        The text of the plan page at that commit.

    Raises:
        GateError: If git cannot show the page at that commit.
    """
    shown = subprocess.run(
        ["git", "show", f"{commit}:{PLAN_PATH}"],
        cwd=code_dir, capture_output=True, text=True, check=False,
    )  # fmt: skip
    if shown.returncode != 0:
        msg = f"git cannot show {PLAN_PATH} at commit {commit}: {shown.stderr.strip()}"
        raise GateError(msg)
    return shown.stdout


def require_marker_commit(*, marker: Path | None, code_dir: Path, report_file: Path) -> str:
    """Refuse unless the marker names a development-verdict commit of this history.

    Args:
        marker: A file whose first word is the hash of the commit that holds the verdict.
        code_dir: The folder git runs in (a folder inside the repository).
        report_file: The development report that must exist.

    Returns:
        The commit hash.

    Raises:
        GateError: If a condition of the module docstring fails.
    """
    if marker is None or not marker.is_file():
        msg = f"the marker file {marker} is missing; the held-out data wait for the dev verdict"
        raise GateError(msg)
    words = marker.read_text().split()
    commit = words[0] if words else ""
    if not HASH_PATTERN.fullmatch(commit):
        msg = f"{marker} does not start with a 40-character commit hash"
        raise GateError(msg)
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=code_dir, capture_output=True, check=False,
    )  # fmt: skip
    if ancestor.returncode != 0:
        msg = f"commit {commit} is not an ancestor of HEAD"
        raise GateError(msg)
    if not report_file.exists():
        msg = f"the development report {report_file} does not exist"
        raise GateError(msg)
    if PLANNED_STATUS in result_text_at(commit=commit, code_dir=code_dir):
        msg = f"the plan page at commit {commit} still says `{PLANNED_STATUS}`"
        raise GateError(msg)
    return commit
