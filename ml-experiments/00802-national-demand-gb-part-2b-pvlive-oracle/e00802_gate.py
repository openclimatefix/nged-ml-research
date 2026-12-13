"""Experiment 802: the review gate, the output folders, and the code fingerprint.

The gate is experiment 799's (`e00799_gate`), with two changes: the markers live in experiment
802's data folder, and each marker records the hash of every Python file of this folder and of
experiment 799's folder, whose code every chain imports. A phase refuses, with `EXIT_GATE`, if a
marker is missing or any hash differs from the file on disk now. A `--smoke` run skips the gate and
writes only under `--smoke-dir`, a folder under `.claude/scratch/`.

The exit codes, the sealed-month check, the chain folders, and the atomic writes are experiment
799's and are imported unchanged.

Usage: `python e00802_gate.py hashes` prints a marker body.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Final

from e00799_gate import (
    EXIT_CHAIN_FAILED,
    EXIT_GATE,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
    MARKERS,
    GateError,
    chain_dir,
    chain_fingerprint,
    check_months,
    failure_path,
    pid_alive,
    remove_stale_staging,
    write_atomic,
)
from e00802_paths import CODE_DIR, REPO_ROOT
from e00802_settings import EXPERIMENT_SLUG, REFERENCE_SLUG, SETTINGS_BY_NAME
from studies.sources import ML_EXPERIMENTS_DATA_DIR

__all__ = [
    "EXIT_CHAIN_FAILED",
    "EXIT_GATE",
    "EXIT_GPU_BUSY",
    "EXIT_PHASE_REFUSED",
    "EXIT_STOP_LINE",
    "MARKERS",
    "GateError",
    "chain_dir",
    "check_months",
    "failure_path",
    "pid_alive",
    "remove_stale_staging",
    "write_atomic",
]

SCRATCH_DIR: Final[Path] = REPO_ROOT / ".claude" / "scratch"
"""The only folder a `--smoke` run may write under."""
SMOKE_DIR: Final[Path] = SCRATCH_DIR / "e00802_smoke"
"""Where a `--smoke` run writes by default."""
REUSED_DIR: Final[Path] = next((REPO_ROOT / "ml-experiments").glob("00799-*"))
"""Experiment 799's code folder, whose files this experiment imports and the markers hash."""


def experiment_dir() -> Path:
    """Return experiment 802's data folder."""
    return ML_EXPERIMENTS_DATA_DIR / EXPERIMENT_SLUG


def reference_dir() -> Path:
    """Return experiment 799's data folder, whose tables and K1 chains this experiment reads."""
    return ML_EXPERIMENTS_DATA_DIR / REFERENCE_SLUG


def script_hashes() -> dict[str, str]:
    """Return the sha256 of every Python file of this folder and of experiment 799's, by name.

    Experiment 799's files carry the prefix `e00799/`, so a file of either folder is named once.
    """
    own = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(CODE_DIR.glob("*.py"))
    }
    reused = {
        f"e00799/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(REUSED_DIR.glob("*.py"))
    }
    return own | reused


def code_fingerprint() -> str:
    """Return one sha256 that stands for the hash of every script of both folders now."""
    return hashlib.sha256(json.dumps(script_hashes(), sort_keys=True).encode()).hexdigest()


def chain_finished(*, folder: Path) -> bool:
    """Return whether a chain finished under the code as it is now.

    Args:
        folder: The chain's folder.

    Returns:
        Whether `done.json` exists and records the current code fingerprint.
    """
    return chain_fingerprint(folder=folder) == code_fingerprint()


def foreign_chains(*, root: Path, accepted: frozenset[str] = frozenset()) -> dict[str, str | None]:
    """Return each finished chain whose recorded code fingerprint is not the current one.

    Args:
        root: The output folder.
        accepted: Fingerprints the caller accepts as well as the current one.

    Returns:
        The chain folder (relative to the root) mapped to its recorded fingerprint, or None.
    """
    current = code_fingerprint()
    foreign: dict[str, str | None] = {}
    for done in sorted((root / "chains").glob("*/*/s*/done.json")):
        recorded = chain_fingerprint(folder=done.parent)
        if recorded != current and recorded not in accepted:
            foreign[str(done.parent.relative_to(root))] = recorded
    return foreign


def require_markers() -> None:
    """Refuse to continue unless every marker exists and records every script as it is now.

    Raises:
        GateError: If a marker is missing, or a file's hash differs, or a file is new or gone.
    """
    now = script_hashes()
    for marker in MARKERS:
        path = experiment_dir() / "review" / f"{marker}.json"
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


def output_root(*, smoke: bool, smoke_dir: Path = SMOKE_DIR) -> Path:
    """Return the folder a phase writes under: the experiment's data folder, or the smoke folder.

    Args:
        smoke: Whether this is a smoke run.
        smoke_dir: The smoke run's folder, which must lie under `SCRATCH_DIR`.

    Returns:
        The folder, created if missing.

    Raises:
        ValueError: If the smoke folder is not under `SCRATCH_DIR`.
    """
    if smoke and not smoke_dir.resolve().is_relative_to(SCRATCH_DIR.resolve()):
        msg = f"the smoke folder {smoke_dir} is not under {SCRATCH_DIR}"
        raise ValueError(msg)
    root = smoke_dir if smoke else experiment_dir()
    root.mkdir(parents=True, exist_ok=True)
    return root


def gate_or_smoke(*, smoke: bool, smoke_dir: Path = SMOKE_DIR) -> Path:
    """Check the gate of a real run, and return the folder the phase writes under.

    A refused real run exits with `EXIT_GATE`.

    Args:
        smoke: Whether this is a smoke run, which skips the gate.
        smoke_dir: The smoke run's folder.

    Returns:
        The output folder.
    """
    if not smoke:
        try:
            require_markers()
        except GateError as error:
            print(f"Refused: {error}", file=sys.stderr, flush=True)
            sys.exit(EXIT_GATE)
    return output_root(smoke=smoke, smoke_dir=smoke_dir)


def add_common_arguments(*, parser: argparse.ArgumentParser) -> None:
    """Add `--country`, `--smoke`, `--smoke-dir`, and `--sealed`.

    Args:
        parser: The script's argument parser.
    """
    parser.add_argument("--country", choices=sorted(SETTINGS_BY_NAME), default="gb")
    parser.add_argument("--smoke", action="store_true", help="write only to the smoke folder")
    parser.add_argument(
        "--smoke-dir", type=Path, default=SMOKE_DIR, help="the smoke folder, under .claude/scratch/"
    )
    parser.add_argument(
        "--sealed", action="store_true", help="allow the sealed months (needs approval)"
    )


def main() -> None:
    """Print the marker body: the hash of every script of both folders."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["hashes"])
    parser.parse_args()
    print(json.dumps({"scripts": script_hashes()}, indent=2))


if __name__ == "__main__":
    main()
