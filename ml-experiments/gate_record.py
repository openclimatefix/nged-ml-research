r"""Record an experiment's review marker from an Opus verdict file, run by the manager session.

A gated experiment refuses to start a real phase until `review/code_review.json`,
`review/fixed_code_review.json`, and `review/smoke_review.json` exist in its data folder and each
holds the sha256 of every Python file in the experiment's code folder, as the experiment's own gate
script reads them. The auto-mode classifier denies a worker writing the marker that gates its own
work, so the manager session writes the markers with this script instead. The script refuses unless
all of these hold:

- the verdict file's last non-empty line is exactly `PASS`;
- the verdict file holds one bare line `Review-marker: <marker>` that names the marker being
  written, so one verdict cannot write two markers;
- the verdict file holds one bare line `Reviewed-fingerprint: <sha256>` equal to the fingerprint of
  the code folder as it is now, so the reviewer vouches for these exact files;
- each earlier marker in the order exists and records the code folder as it is now, so after a
  fix every marker is recorded again in order, each from a verdict that names it;
- the verdict file lies outside the code folder and the data folder, and the code folder and the
  data folder have the same name, so a worker cannot plant a verdict or cross two experiments.

The marker holds the `scripts` key that the experiment's gate reads, plus the verdict file's path,
its sha256, and a UTC time. What the script checks is the form of the verdict file, not who wrote
it. The manager keeps the rule that only a verdict file written by the manager's own Opus reviewer,
in a folder the worker cannot write to, is passed to this script, and that the reviewer is not the
author of the code.

Usage, from the repository root:

    uv run python ml-experiments/gate_record.py fingerprint --code-dir ml-experiments/00779-...
    uv run python ml-experiments/gate_record.py record --code-dir ml-experiments/00779-... \
        --data-dir <DATA_PATH_INTERNAL>/ml-experiments/00779-... --marker code_review \
        --verdict <verdict file>

A reviewer computes the fingerprint with the first command and writes both bare lines into the
verdict file.
"""

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

MarkerType = Literal["code_review", "fixed_code_review", "smoke_review"]
MARKER_ORDER: Final[tuple[MarkerType, ...]] = ("code_review", "fixed_code_review", "smoke_review")
"""The markers in the order they are written."""
FINGERPRINT_PREFIX: Final[str] = "Reviewed-fingerprint:"
"""The line of a verdict file that names the code folder the reviewer read."""
MARKER_PREFIX: Final[str] = "Review-marker:"
"""The line of a verdict file that names the marker the review is for."""


class RecordError(RuntimeError):
    """The verdict file or the marker order does not allow a marker to be written."""


def script_hashes(*, code_dir: Path) -> dict[str, str]:
    """Return the sha256 of every Python file directly in the code folder, by file name.

    Args:
        code_dir: The experiment's code folder.

    Returns:
        The hashes, sorted by file name.
    """
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(code_dir.glob("*.py"))
    }


def fingerprint(*, hashes: dict[str, str]) -> str:
    """Return one sha256 that stands for the whole set of file hashes.

    Args:
        hashes: The hash of each file, by name.

    Returns:
        The sha256 of the canonical JSON of the hashes.
    """
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def bare_lines(*, lines: list[str], prefix: str) -> list[str]:
    """Return the text after `prefix` on every line that starts with it.

    Args:
        lines: The stripped, non-empty lines of a verdict file.
        prefix: The line prefix to look for.

    Returns:
        The text after the prefix, stripped, for each matching line.
    """
    return [line.removeprefix(prefix).strip() for line in lines if line.startswith(prefix)]


def check_verdict(*, verdict: Path, marker: MarkerType, expected_fingerprint: str) -> None:
    """Refuse unless the verdict ends in PASS, names this marker, and names the current code folder.

    Args:
        verdict: The reviewer's verdict file.
        marker: The marker being written.
        expected_fingerprint: The fingerprint of the code folder as it is now.

    Raises:
        RecordError: If the last non-empty line is not `PASS`, or the marker line or the
            fingerprint line is missing, repeated, or different.
    """
    lines = [line.strip() for line in verdict.read_text().splitlines() if line.strip()]
    if not lines or lines[-1] != "PASS":
        msg = f"{verdict} does not end with a line that is exactly PASS"
        raise RecordError(msg)
    named_markers = bare_lines(lines=lines, prefix=MARKER_PREFIX)
    if named_markers != [marker]:
        msg = (
            f"{verdict} must hold exactly one '{MARKER_PREFIX} {marker}' line; "
            f"found {named_markers}"
        )
        raise RecordError(msg)
    named_fingerprints = bare_lines(lines=lines, prefix=FINGERPRINT_PREFIX)
    if named_fingerprints != [expected_fingerprint]:
        msg = (
            f"{verdict} must hold exactly one '{FINGERPRINT_PREFIX} {expected_fingerprint}' line "
            f"for the code folder as it is now; found {named_fingerprints}"
        )
        raise RecordError(msg)


def check_folders(*, code_dir: Path, data_dir: Path, verdict: Path) -> None:
    """Refuse a verdict inside either folder, and folders that belong to different experiments.

    Args:
        code_dir: The experiment's code folder.
        data_dir: The experiment's data folder.
        verdict: The reviewer's verdict file.

    Raises:
        RecordError: If the folder names differ or the verdict lies inside either folder.
    """
    if code_dir.resolve().name != data_dir.resolve().name:
        msg = f"code folder {code_dir.name} and data folder {data_dir.name} differ in name"
        raise RecordError(msg)
    for folder in (code_dir, data_dir):
        if verdict.resolve().is_relative_to(folder.resolve()):
            msg = f"the verdict {verdict} lies inside {folder}, where a worker can write"
            raise RecordError(msg)


def record_marker(*, code_dir: Path, data_dir: Path, marker: MarkerType, verdict: Path) -> Path:
    """Write a review marker after checking the verdict file and the marker order.

    Args:
        code_dir: The experiment's code folder, whose Python files the marker hashes.
        data_dir: The experiment's data folder, which holds `review/`.
        marker: The marker to write.
        verdict: The reviewer's verdict file.

    Returns:
        The path of the marker written.

    Raises:
        RecordError: If a folder or the verdict file is not acceptable, an earlier marker is
            missing or records other files, or a path under `review/` is a symbolic link.
    """
    check_folders(code_dir=code_dir, data_dir=data_dir, verdict=verdict)
    hashes = script_hashes(code_dir=code_dir)
    if not hashes:
        msg = f"no Python files in {code_dir}"
        raise RecordError(msg)
    verdict_bytes = verdict.read_bytes()
    check_verdict(verdict=verdict, marker=marker, expected_fingerprint=fingerprint(hashes=hashes))
    review_dir = data_dir / "review"
    if review_dir.is_symlink():
        msg = f"{review_dir} is a symbolic link"
        raise RecordError(msg)
    for earlier in MARKER_ORDER[: MARKER_ORDER.index(marker)]:
        earlier_path = review_dir / f"{earlier}.json"
        if not earlier_path.is_file() or earlier_path.is_symlink():
            msg = f"marker {earlier} must exist before {marker}"
            raise RecordError(msg)
        try:
            recorded = json.loads(earlier_path.read_text())["scripts"]
        except (ValueError, KeyError, TypeError) as error:
            msg = f"marker {earlier} is not readable: {error}"
            raise RecordError(msg) from error
        if recorded != hashes:
            msg = f"marker {earlier} records other files than the code folder now holds"
            raise RecordError(msg)
    review_dir.mkdir(parents=True, exist_ok=True)
    path = review_dir / f"{marker}.json"
    if path.is_symlink():
        msg = f"{path} is a symbolic link"
        raise RecordError(msg)
    body = {
        "scripts": hashes,
        "verdict_path": str(verdict.resolve()),
        "verdict_sha256": hashlib.sha256(verdict_bytes).hexdigest(),
        "recorded_utc": datetime.now(tz=UTC).isoformat(timespec="seconds"),
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.unlink(missing_ok=True)
    temporary.write_text(json.dumps(body, indent=2) + "\n")
    temporary.replace(path)
    return path


def main() -> int:
    """Run the command line.

    Returns:
        The exit code: 0 on success, 2 where the marker was refused.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["fingerprint", "record"])
    parser.add_argument("--code-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--marker", choices=MARKER_ORDER)
    parser.add_argument("--verdict", type=Path)
    args = parser.parse_args()
    if args.command == "fingerprint":
        print(fingerprint(hashes=script_hashes(code_dir=args.code_dir)))
        return 0
    if args.data_dir is None or args.marker is None or args.verdict is None:
        parser.error("record needs --data-dir, --marker, and --verdict")
    try:
        path = record_marker(
            code_dir=args.code_dir, data_dir=args.data_dir, marker=args.marker, verdict=args.verdict
        )
    except RecordError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
