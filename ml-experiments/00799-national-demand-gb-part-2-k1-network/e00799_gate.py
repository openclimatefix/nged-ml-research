"""Experiment 799: the review gate, the output folders, the exit codes, and the sealed months.

Three review markers gate every real (non-smoke) phase, and each is written only when its review
passes. The order is: `code_review` (the first review of the code), `fixed_code_review` (the review
of the fixed code), then the smoke test on the real device and files, then `smoke_review`. A real
chain, the launcher, the scorer, and the report all need all three markers.

Each marker is `review/<marker>.json` in the experiment's data folder and holds the body that
`python e00799_gate.py hashes` prints: the sha256 of every Python file in this folder. A phase
refuses, with exit code `EXIT_GATE`, if a marker is missing or any hash differs from the file on
disk now. A `--smoke` run skips the gate and writes only under `--smoke-dir`, a folder under
`.claude/scratch/`.

A script given test months refuses every month from `sealed_from_month` onwards unless it is given
`--sealed`, also with `EXIT_GATE`.

The exit codes differ, so a supervisor can tell the cases apart:

- `EXIT_GATE` (5): a review gate or the sealed-month check refused the phase;
- `EXIT_CHAIN_FAILED` (6): a chain raised; its folder holds `failure.json` with the traceback;
- `EXIT_GPU_BUSY` (7): the launcher found another process on the GPU and started nothing;
- `EXIT_STOP_LINE` (8): the launcher reached the stop line of GPU-process-hours;
- `EXIT_PHASE_REFUSED` (9): the launcher's phase needs an earlier result that is missing.

Usage: `python e00799_gate.py hashes` prints a marker body.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Final, Literal

from e00799_settings import SETTINGS_BY_NAME, RunSettings
from studies.sources import ML_EXPERIMENTS_DATA_DIR

MarkerType = Literal["code_review", "fixed_code_review", "smoke_review"]
MARKERS: Final[tuple[MarkerType, ...]] = ("code_review", "fixed_code_review", "smoke_review")
D1_MARKERS: Final[tuple[str, ...]] = ("d1_code_review", "d1_fixed_code_review", "d1_smoke_review")
"""The markers of stage D1 (`K1-P` and its controls). Each records the hash of every script in this
folder, the D1 scripts included, so a D1 stage refuses until its own three reviews have passed."""

CODE_DIR: Final[Path] = Path(__file__).resolve().parent
"""The experiment's code folder, whose Python files every marker hashes."""
SCRATCH_DIR: Final[Path] = CODE_DIR.parents[1] / ".claude" / "scratch"
"""The only folder a `--smoke` run may write under."""
SMOKE_DIR: Final[Path] = SCRATCH_DIR / "e00799_smoke"
"""Where a `--smoke` run writes by default."""
EXIT_GATE: Final[int] = 5
EXIT_CHAIN_FAILED: Final[int] = 6
EXIT_GPU_BUSY: Final[int] = 7
EXIT_STOP_LINE: Final[int] = 8
EXIT_PHASE_REFUSED: Final[int] = 9


class GateError(RuntimeError):
    """A review marker is missing, or a script changed after the review it records."""


def script_hashes() -> dict[str, str]:
    """Return the sha256 of every Python file in the experiment's code folder, by file name."""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(CODE_DIR.glob("*.py"))
    }


def code_fingerprint() -> str:
    """Return one sha256 that stands for the hash of every script in the code folder now."""
    return hashlib.sha256(json.dumps(script_hashes(), sort_keys=True).encode()).hexdigest()


def chain_fingerprint(*, folder: Path) -> str | None:
    """Return the code fingerprint a finished chain's `done.json` records, or None if none.

    Args:
        folder: The chain's folder.

    Returns:
        The fingerprint, or None where `done.json` is missing or records no fingerprint.
    """
    path = folder / "done.json"
    if not path.exists():
        return None
    recorded = json.loads(path.read_text()).get("fingerprint")
    return recorded if isinstance(recorded, str) else None


def chain_finished(*, folder: Path) -> bool:
    """Return whether a chain finished under the code as it is now.

    A chain that finished under other code counts as unfinished, so a resume never mixes two code
    versions in one stage.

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


def experiment_dir(*, settings: RunSettings) -> Path:
    """Return the experiment's data folder."""
    return ML_EXPERIMENTS_DATA_DIR / settings.experiment_slug


def input_tables(*, settings: RunSettings) -> Path:
    """Return the folder of the input experiment's built tables, which 799 only reads."""
    return ML_EXPERIMENTS_DATA_DIR / settings.input_slug / "tables"


def require_markers(*, settings: RunSettings, markers: tuple[str, ...] = MARKERS) -> None:
    """Refuse to continue unless every marker exists and records every script as it is now.

    Args:
        settings: The run settings, which name the experiment's data folder.
        markers: The marker names; `MARKERS` for stages A to E and `D1_MARKERS` for stage D1.

    Raises:
        GateError: If a marker is missing, or a file's hash differs, or a file is new or gone.
    """
    now = script_hashes()
    for marker in markers:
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
    print(f"Review markers {list(markers)} found; {len(now)} script hashes match.", flush=True)


def output_root(*, settings: RunSettings, smoke: bool, smoke_dir: Path = SMOKE_DIR) -> Path:
    """Return the folder a phase writes under: the experiment's data folder, or the smoke folder.

    Args:
        settings: The run settings.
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
    root = smoke_dir if smoke else experiment_dir(settings=settings)
    root.mkdir(parents=True, exist_ok=True)
    return root


def gate_or_smoke(
    *,
    settings: RunSettings,
    smoke: bool,
    smoke_dir: Path = SMOKE_DIR,
    markers: tuple[str, ...] = MARKERS,
) -> Path:
    """Check the gate of a real run, and return the folder the phase writes under.

    A refused real run exits with `EXIT_GATE`.

    Args:
        settings: The run settings.
        smoke: Whether this is a smoke run, which skips the gate.
        smoke_dir: The smoke run's folder.
        markers: The marker names a real run needs (`MARKERS` or `D1_MARKERS`).

    Returns:
        The output folder.
    """
    if not smoke:
        try:
            require_markers(settings=settings, markers=markers)
        except GateError as error:
            print(f"Refused: {error}", file=sys.stderr, flush=True)
            sys.exit(EXIT_GATE)
    return output_root(settings=settings, smoke=smoke, smoke_dir=smoke_dir)


def check_months(*, settings: RunSettings, months: list[str], sealed: bool) -> None:
    """Exit with `EXIT_GATE` if a month is sealed and the run was not given `--sealed`.

    Args:
        settings: The run settings, whose country names the first sealed month.
        months: The test months, `YYYY-MM`.
        sealed: Whether `--sealed` was given.
    """
    first_sealed = settings.country.sealed_from_month
    refused = sorted(month for month in months if month >= first_sealed)
    if refused and not sealed:
        print(
            f"Refused: {refused} are sealed (from {first_sealed}); pass --sealed only once the "
            "maintainer has approved the sealed run.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(EXIT_GATE)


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


def chain_dir(*, root: Path, arm: str, month: str, seed: int) -> Path:
    """Return a chain's folder under an output root."""
    return root / "chains" / arm / month / f"s{seed}"


def failure_path(*, root: Path, arm: str, month: str, seed: int) -> Path:
    """Return the failure record of a chain, beside its folder."""
    return chain_dir(root=root, arm=arm, month=month, seed=seed).with_name(f"s{seed}.failure.json")


def pid_alive(*, pid: int) -> bool:
    """Return whether a process with this id exists (`os.kill(pid, 0)` succeeds or is refused)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def remove_stale_staging(*, root: Path, arm: str, month: str, seed: int) -> int:
    """Remove every staging folder that an interrupted run of a chain left beside its folder.

    A staging folder is `.s<seed>.<pid>.tmp`. Only a folder whose process no longer exists is
    removed, so two processes running the same chain never delete each other's folder.

    Args:
        root: The output folder.
        arm: The arm.
        month: The fold's test month.
        seed: The seed.

    Returns:
        How many staging folders were removed.
    """
    folder = chain_dir(root=root, arm=arm, month=month, seed=seed)
    stale = sorted(folder.parent.glob(f".{folder.name}.*.tmp")) if folder.parent.exists() else []
    removed = 0
    for path in stale:
        pid = path.name.removeprefix(f".{folder.name}.").removesuffix(".tmp")
        if pid.isdigit() and pid_alive(pid=int(pid)):
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed += 1
    return removed


def write_atomic(*, path: Path, text: str) -> None:
    """Write a text file through a temporary name in the same folder, then rename it into place.

    Args:
        path: The destination.
        text: The content.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text)
    temporary.replace(path)


def main() -> None:
    """Print the marker body: the hash of every script in the code folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["hashes"])
    parser.parse_args()
    print(json.dumps({"scripts": script_hashes()}, indent=2))


if __name__ == "__main__":
    main()
