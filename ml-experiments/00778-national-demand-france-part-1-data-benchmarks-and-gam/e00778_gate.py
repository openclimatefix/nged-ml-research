"""Experiment 778: output folders, the review gate, and small helpers every phase shares.

Three review markers gate the real (non-smoke) phases, each written only when its review passes:

- `review/code_review.json` before the real table build (`e00778_tables.py`);
- `review/smoke_review.json` before the fits (`e00778_gam.py`, `e00778_benchmarks.py`);
- `review/fixed_code_review.json` before the scorer and the report (`e00778_score.py`,
  `e00778_report.py`).

Each marker holds the body that `python e00778_gate.py hashes` prints: the sha256 of every Python
file in the experiment's code folder. A phase refuses to run if its marker is missing or any hash
differs from the file on disk now. A `--smoke` run skips the gate and writes only under
`.claude/scratch/e00778_smoke/`.

Usage: `python e00778_gate.py hashes` prints a marker body.
"""

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path
from typing import Final, Literal

import polars as pl
from e00778_settings import SETTINGS_BY_NAME, CountrySettings, SourcePaths
from studies.sources import ML_EXPERIMENTS_DATA_DIR

MarkerType = Literal["code_review", "smoke_review", "fixed_code_review"]

CODE_DIR: Final[Path] = Path(__file__).resolve().parent
"""The experiment's code folder, whose Python files every marker hashes."""
SMOKE_DIR: Final[Path] = CODE_DIR.parents[1] / ".claude" / "scratch" / "e00778_smoke"
"""Where every `--smoke` run writes, so a smoke run never touches the experiment's data folder."""
EXIT_GATE: Final[int] = 5
"""The exit code of a phase that its review gate refuses."""


class GateError(RuntimeError):
    """A review marker is missing, or a script changed after the review it records."""


def script_hashes() -> dict[str, str]:
    """Return the sha256 of every Python file in the experiment's code folder, by file name."""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(CODE_DIR.glob("*.py"))
    }


def require_marker(*, settings: CountrySettings, marker: MarkerType) -> None:
    """Refuse to continue unless the marker exists and records every script as it is now.

    Args:
        settings: The country settings, which name the experiment's data folder.
        marker: The review whose marker this phase needs.

    Raises:
        GateError: If the marker is missing, or a file's hash differs, or a file is new or gone.
    """
    path = ML_EXPERIMENTS_DATA_DIR / settings.experiment_slug / "review" / f"{marker}.json"
    if not path.exists():
        msg = f"review marker {path} is missing; this phase waits for its review"
        raise GateError(msg)
    recorded: dict[str, str] = json.loads(path.read_text())["scripts"]
    now = script_hashes()
    changed = sorted(
        name for name in set(recorded) | set(now) if recorded.get(name) != now.get(name)
    )
    if changed:
        msg = f"scripts changed since the review recorded in {path}: {changed}"
        raise GateError(msg)
    print(f"Review marker {marker} found; {len(now)} script hashes match.", flush=True)


def output_root(*, settings: CountrySettings, smoke: bool) -> Path:
    """Return the folder a phase writes under: the experiment's data folder, or the smoke folder.

    Args:
        settings: The country settings.
        smoke: Whether this is a smoke run.

    Returns:
        The folder, created if missing.
    """
    root = SMOKE_DIR if smoke else ML_EXPERIMENTS_DATA_DIR / settings.experiment_slug
    root.mkdir(parents=True, exist_ok=True)
    return root


def gate_or_smoke(*, settings: CountrySettings, marker: MarkerType, smoke: bool) -> Path:
    """Check the gate of a real run, and return the folder the phase writes under.

    Args:
        settings: The country settings.
        marker: The review whose marker a real run needs.
        smoke: Whether this is a smoke run, which skips the gate.

    Returns:
        The output folder.
    """
    if not smoke:
        try:
            require_marker(settings=settings, marker=marker)
        except GateError as error:
            print(f"Refused: {error}", file=sys.stderr, flush=True)
            sys.exit(EXIT_GATE)
    return output_root(settings=settings, smoke=smoke)


def add_common_arguments(*, parser: argparse.ArgumentParser) -> None:
    """Add `--country`, `--smoke`, and `--source-study-dir` to a script's parser.

    Args:
        parser: The script's argument parser.
    """
    parser.add_argument("--country", choices=sorted(SETTINGS_BY_NAME), default="france")
    parser.add_argument("--smoke", action="store_true", help="write only to the smoke folder")
    parser.add_argument(
        "--source-study-dir",
        type=Path,
        default=None,
        help="the source study's data folder, if not under DATA_PATH_INTERNAL",
    )


def source_paths(*, settings: CountrySettings, source_study_dir: Path | None) -> SourcePaths:
    """Return the input folders; a thin wrapper kept so every script resolves them one way.

    Args:
        settings: The country settings.
        source_study_dir: The `--source-study-dir` argument.

    Returns:
        The input folders.
    """
    return settings.source_paths(source_study_dir=source_study_dir)


def month_bounds(*, month: str) -> tuple[date, date]:
    """Return the first and last local dates of a `YYYY-MM` month.

    Args:
        month: The month.

    Returns:
        The first and the last day.
    """
    year, number = (int(part) for part in month.split("-"))
    first = date(year, number, 1)
    following = date(year + number // 12, number % 12 + 1, 1)
    return first, date.fromordinal(following.toordinal() - 1)


def local_columns(*, settings: CountrySettings, time: pl.Expr) -> dict[str, pl.Expr]:
    """Return the local calendar columns of a naive UTC time expression.

    Args:
        settings: The country settings, which give the time zone.
        time: A naive UTC `Datetime` expression.

    Returns:
        Expressions for `local_date` (Date), `local_hour` (Int8), and `summer_time` (Boolean: the
        local offset is above its winter value), as keyword arguments for `with_columns`.
    """
    local = time.dt.replace_time_zone("UTC").dt.convert_time_zone(settings.time_zone)
    offset = local.dt.base_utc_offset() + local.dt.dst_offset()
    return {
        "local_date": local.dt.date(),
        "local_hour": local.dt.hour().cast(pl.Int8),
        "summer_time": local.dt.dst_offset() > pl.duration(hours=0),
        "utc_offset_hours": (offset.dt.total_minutes() / 60).cast(pl.Float32),
    }


def main() -> None:
    """Print the marker body: the hash of every script in the code folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["hashes"])
    parser.parse_args()
    print(json.dumps({"scripts": script_hashes()}, indent=2))


if __name__ == "__main__":
    main()
