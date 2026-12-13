"""Experiment 798: the review gate and the output folders of experiment 798.

Experiment 779's gate (`e00779_gate`) supplies the exit codes, the chain folder names, the staging
cleanup, and the sealed-month check. This module repeats only what depends on the folder of the
scripts: the hash of every Python file in the 798 folder and the folders it imports, the three
review markers (`code_review`, `fixed_code_review`, `smoke_review`), and the default smoke folder.

Each marker is `review/<marker>.json` in the experiment's data folder and holds the body that
`python e00798_gate.py hashes` prints. The manager writes it, never the worker, once the review has
passed. A real phase refuses, with exit code `EXIT_GATE`, if a marker is missing or any hash differs
from the file on disk now. A `--smoke` run skips the gate and writes only under `--smoke-dir`, a
folder under `.claude/scratch/`.

Usage: `python e00798_gate.py hashes` prints a marker body.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Final

from e00779_gate import (
    EXIT_CHAIN_FAILED,
    EXIT_GATE,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
    GateError,
    chain_dir,
    check_months,
    failure_path,
    input_tables,
    output_root,
    remove_stale_staging,
    write_atomic,
)
from e00779_gate import MARKERS as MARKERS_779
from e00779_settings import RunSettings
from e00798_paths import experiment_folders
from e00798_settings import SETTINGS_BY_NAME_798
from studies.sources import ML_EXPERIMENTS_DATA_DIR

__all__ = [
    "EXIT_CHAIN_FAILED",
    "EXIT_GATE",
    "EXIT_GPU_BUSY",
    "EXIT_PHASE_REFUSED",
    "EXIT_STOP_LINE",
    "GateError",
    "chain_dir",
    "check_months",
    "failure_path",
    "input_tables",
    "remove_stale_staging",
    "write_atomic",
]

MARKERS: Final[tuple[str, ...]] = MARKERS_779
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
"""The experiment's code folder, whose Python files every marker hashes with the imported ones."""
SCRATCH_DIR: Final[Path] = CODE_DIR.parents[1] / ".claude" / "scratch"
SMOKE_DIR: Final[Path] = SCRATCH_DIR / "e00798_smoke"
"""Where a `--smoke` run writes by default."""
STORED_K1_SLUG: Final[str] = "00779-national-demand-france-part-2-k1-network"
"""The data folder of experiment 779, whose chains are the K1 control."""


def script_hashes() -> dict[str, str]:
    """Return the sha256 of every Python file in the 798 folder and the folders it imports.

    Returns:
        The hashes, keyed by `<folder name>/<file name>`, so that an edit to a module of
        experiment 778 or 779 that the chain imports also invalidates the review markers.
    """
    return {
        f"{folder.name}/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in experiment_folders()
        for path in sorted(folder.glob("*.py"))
    }


def experiment_dir(*, settings: RunSettings) -> Path:
    """Return the experiment's data folder."""
    return ML_EXPERIMENTS_DATA_DIR / settings.experiment_slug


def stored_k1_root() -> Path:
    """Return experiment 779's data folder, which holds K1's stored chains."""
    return ML_EXPERIMENTS_DATA_DIR / STORED_K1_SLUG


def require_markers(*, settings: RunSettings) -> None:
    """Refuse to continue unless every marker exists and records every script as it is now.

    Args:
        settings: The run settings, which name the experiment's data folder.

    Raises:
        GateError: If a marker is missing, or a file's hash differs, or a file is new or gone.
    """
    now = script_hashes()
    for marker in MARKERS:
        path = experiment_dir(settings=settings) / "review" / f"{marker}.json"
        if not path.exists():
            msg = f"review marker {path} is missing; this phase waits for its review"
            raise GateError(msg)
        recorded: dict[str, str] = json.loads(path.read_text())["scripts"]
        changed = sorted(
            name for name in set(recorded) | set(now) if recorded.get(name) != now.get(name)
        )
        if changed:
            msg = f"scripts changed since the review recorded in {path}: {changed}"
            raise GateError(msg)
    print(f"Review markers {list(MARKERS)} found; {len(now)} script hashes match.", flush=True)


def gate_or_smoke(*, settings: RunSettings, smoke: bool, smoke_dir: Path = SMOKE_DIR) -> Path:
    """Check the gate of a real run, and return the folder the phase writes under.

    A refused real run exits with `EXIT_GATE`.

    Args:
        settings: The run settings.
        smoke: Whether this is a smoke run, which skips the gate.
        smoke_dir: The smoke run's folder, which must lie under `SCRATCH_DIR`.

    Returns:
        The output folder.
    """
    if not smoke:
        try:
            require_markers(settings=settings)
        except GateError as error:
            print(f"Refused: {error}", file=sys.stderr, flush=True)
            sys.exit(EXIT_GATE)
    return output_root(settings=settings, smoke=smoke, smoke_dir=smoke_dir)


def add_common_arguments(*, parser: argparse.ArgumentParser) -> None:
    """Add `--country`, `--smoke`, `--smoke-dir`, and `--sealed`.

    Args:
        parser: The script's argument parser.
    """
    parser.add_argument("--country", choices=sorted(SETTINGS_BY_NAME_798), default="france")
    parser.add_argument("--smoke", action="store_true", help="write only to the smoke folder")
    parser.add_argument(
        "--smoke-dir", type=Path, default=SMOKE_DIR, help="the smoke folder, under .claude/scratch/"
    )
    parser.add_argument(
        "--sealed", action="store_true", help="allow the sealed months (needs approval)"
    )


def main() -> None:
    """Print the marker body: the hash of every script in the code folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["hashes"])
    parser.parse_args()
    print(json.dumps({"scripts": script_hashes()}, indent=2))


if __name__ == "__main__":
    main()
