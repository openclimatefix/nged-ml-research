"""Experiment 801: the review gate, the output folders, the exit codes, and the sealed months.

Three review markers gate every real (non-smoke) phase, and each is written only when its review
passes. The order is: `code_review` (the first review of the code), `fixed_code_review` (the review
of the fixed code), then the smoke test on the real device and files, then `smoke_review`. A real
chain, the launcher, the scorer, and the report all need all three markers. The look-ahead script
needs none, so that it runs on the real tables before the review.

Each marker is `review/<marker>.json` in the experiment's data folder and holds, under `scripts`,
the sha256 of every Python file directly in this folder: the body that `python e00801_gate.py
hashes` prints, and the body that `ml-experiments/gate_record.py record` writes (its `fingerprint`
command prints the sha256 that a reviewer's verdict file names). A phase refuses, with exit code
`EXIT_GATE`, if a marker is missing or any hash differs from the file on disk now, including a file
that is new or gone. The marker does not list the files of experiments 799, 778, 713, 559, and
397 that 801 imports. The gate compares each with the sha256 in `PINNED_IMPORT_HASHES`, the hash
of that file at commit 66ce4d657 (the pin the plan names), and refuses the phase on any difference.
The code fingerprint that a chain's `done.json` records covers those files too, so an edit to one
of them, such as an edit that experiment 799's open pull request makes, turns every finished chain
foreign. A `--smoke` run skips the gate and writes only under `--smoke-dir`, a folder under
`.claude/scratch/`, so a smoke run on the CPU needs no marker.

A script given test months refuses every month from `sealed_from_month` onwards unless it is given
`--sealed`, also with `EXIT_GATE`.

The comparison phase (stage C) needs the manager's approval file, `approvals/comparison.json` under
the experiment's data folder; `comparison_approved` reads it.

The exit codes differ, so a supervisor can tell the cases apart:

- `EXIT_GATE` (5): a review gate or the sealed-month check refused the phase;
- `EXIT_CHAIN_FAILED` (6): a chain raised; its folder holds `failure.json` with the traceback;
- `EXIT_GPU_BUSY` (7): the launcher found another process on the GPU and started nothing;
- `EXIT_STOP_LINE` (8): the launcher reached the stop line of GPU-process-hours;
- `EXIT_PHASE_REFUSED` (9): the launcher's phase needs an earlier result or an approval that is
  missing.

Usage: `python e00801_gate.py hashes` prints a marker body.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Final, Literal

from e00799_gate import (
    chain_dir,
    failure_path,
    remove_stale_staging,
    write_atomic,
)
from e00799_settings import EXPERIMENT_SLUG as REFERENCE_SLUG
from e00801_paths import experiment_folders
from e00801_settings import APPROVAL_FILE, SETTINGS_BY_NAME, MsaSettings
from studies.sources import ML_EXPERIMENTS_DATA_DIR

__all__ = [
    "chain_dir",
    "failure_path",
    "remove_stale_staging",
    "write_atomic",
]

MarkerType = Literal["code_review", "fixed_code_review", "smoke_review"]
MARKERS: Final[tuple[MarkerType, ...]] = ("code_review", "fixed_code_review", "smoke_review")

CODE_DIR: Final[Path] = Path(__file__).resolve().parent
"""The experiment's code folder, whose Python files every marker hashes."""
SCRATCH_DIR: Final[Path] = CODE_DIR.parents[1] / ".claude" / "scratch"
"""The only folder a `--smoke` run may write under."""
SMOKE_DIR: Final[Path] = SCRATCH_DIR / "e00801_smoke"
"""Where a `--smoke` run writes by default."""
EXIT_GATE: Final[int] = 5
EXIT_CHAIN_FAILED: Final[int] = 6
EXIT_GPU_BUSY: Final[int] = 7
EXIT_STOP_LINE: Final[int] = 8
EXIT_PHASE_REFUSED: Final[int] = 9


PINNED_IMPORT_HASHES: Final[dict[str, str]] = {
    "e00799_chain.py": "5e9effb214a09b2143e9b14f2f3f8f310415fbe609271226578d9e7938eb8f99",
    "e00799_gate.py": "93fd5113cf4bd716cd3cafe3381456acc9bbf71348b624e743953c7b1cf275ac",
    "e00799_launch.py": "9cb75d256ce7461a32bdd524a473401f51b64312e6dfc240074e8f02cfa7b1c0",
    "e00799_lookahead.py": "72fb02a2573679cb4dcf6cf71741f02849c20338e30478207607035061d2a904",
    "e00799_model.py": "1e32a142a7bf87f521772b3c6a02c4248a180d410f62b9bfbb977ca867087b31",
    "e00799_paths.py": "1b7780047cabd1d049bb1acf3163a1318da619176c734a5b947683acd92e1276",
    "e00799_score.py": "ae66d2b2ba311991b788e8729cb93afaa52c4d495513fe9cf2c3747044a6c2a4",
    "e00799_settings.py": "f1fa6ab4e08e4a731896e0fa57d8ab3e1f7bce5fd0bd4e593b42d6946e3433af",
    "e00799_train.py": "473304dae32a8cb8ae6dcd5c92d21cb04f65159f4b809fec607b0881c95124d5",
    "e00799_world.py": "b934626c1d3e820da54c99982c6228b1145f6a276ee2be16f0a7c17070e0dac2",
    "e00778_gate.py": "84983cf6fd2c8311d25362e2fe90b9d875dd5e6461e28597a1fb43346a9f6982",
    "e00713_model.py": "acf90439fd7cff92f45b6f9a05f0f23e1056a08bbf0bd61cafb1cae1e87d1e9b",
    "e00559_model.py": "c1c4c97768b66c80e99a8532970bf9ba333625d0dc901b4e5f597fb1a7075f9b",
    "e00397_models.py": "c93170a7cd0d1c1859f8ce91bf3bac4345899db538e1a3041a366c01c6eb265f",
}
"""The sha256 of each imported file (experiments 799, 778, 713, 559, 397) at commit 66ce4d657."""


class GateError(RuntimeError):
    """A review marker is missing, or a script changed after the review it records."""


def script_hashes(*, code_dir: Path = CODE_DIR) -> dict[str, str]:
    """Return the sha256 of every Python file directly in a code folder, by file name.

    The same files and the same digest as `gate_record.script_hashes`, so a marker that
    `gate_record.py` writes passes this gate.

    Args:
        code_dir: The code folder; the experiment's own by default.

    Returns:
        The hashes, sorted by file name.
    """
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(code_dir.glob("*.py"))
    }


def imported_hashes(*, folders: list[Path] | None = None) -> dict[str, str]:
    """Return the sha256 of each file in `PINNED_IMPORT_HASHES` as it is on disk now.

    Args:
        folders: The experiment folders to search; `e00801_paths.experiment_folders()` by default.

    Returns:
        The hashes by file name; a file that is not found is left out.
    """
    folders = experiment_folders() if folders is None else folders
    found: dict[str, str] = {}
    for name in PINNED_IMPORT_HASHES:
        for folder in folders:
            path = folder / name
            if path.is_file():
                found[name] = hashlib.sha256(path.read_bytes()).hexdigest()
                break
    return found


def changed_imports(*, imported: dict[str, str] | None = None) -> list[str]:
    """Return the imported files whose hash differs from the pin, or that are missing.

    Args:
        imported: The hashes now; `imported_hashes()` by default.

    Returns:
        The file names, sorted.
    """
    imported = imported_hashes() if imported is None else imported
    return sorted(
        name for name, pinned in PINNED_IMPORT_HASHES.items() if imported.get(name) != pinned
    )


def fingerprint(*, hashes: dict[str, str]) -> str:
    """Return the sha256 of the canonical JSON of the hashes, as `gate_record.fingerprint` does.

    Args:
        hashes: The hash of each file, by name.

    Returns:
        The fingerprint a reviewer's verdict file names.
    """
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


CHAIN_FILES: Final[tuple[str, ...]] = (
    "e00801_chain.py",
    "e00801_gate.py",
    "e00801_model.py",
    "e00801_paths.py",
    "e00801_settings.py",
    "e00801_train.py",
    "e00801_world.py",
)
"""The scripts of this folder that a chain runs; an edit to another script leaves chains valid."""


def code_fingerprint() -> str:
    """Return one sha256 that stands for the code a chain runs: `CHAIN_FILES` and the imports.

    The hashes of the imported files enter under the key `imported/<name>`. An edit to the
    launcher, the scorer, the report, the look-ahead script, or a test does not change the
    fingerprint, so it does not turn finished chains foreign. The review markers still cover every
    script of the folder. The fingerprint differs from the one a reviewer's verdict names
    (`gate_record.fingerprint`, which covers every script of this folder).

    Returns:
        The fingerprint.
    """
    hashes = script_hashes()
    return fingerprint(
        hashes={
            **{name: hashes[name] for name in CHAIN_FILES},
            **{f"imported/{name}": digest for name, digest in imported_hashes().items()},
        }
    )


LOOKAHEAD_FILES: Final[tuple[str, ...]] = (
    "e00801_lookahead.py",
    "e00801_settings.py",
    "e00801_world.py",
)
"""The scripts of this folder whose edit makes a look-ahead report stale."""


def lookahead_fingerprint() -> str:
    """Return the sha256 that a look-ahead report records, over the files it exercises.

    The fingerprint covers `LOOKAHEAD_FILES` and the pinned imported files, and no other script,
    so an edit to the trainer, the scorer, or a test leaves a report valid.

    Returns:
        The fingerprint.
    """
    hashes = script_hashes()
    return fingerprint(
        hashes={
            **{name: hashes[name] for name in LOOKAHEAD_FILES},
            **{f"imported/{name}": digest for name, digest in imported_hashes().items()},
        }
    )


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


def experiment_dir(*, settings: MsaSettings) -> Path:
    """Return the experiment's data folder."""
    return ML_EXPERIMENTS_DATA_DIR / settings.experiment_slug


def reference_root() -> Path:
    """Return the folder of experiment 799's output (rows, vintages, K1's chains), read only.

    Returns:
        The folder `ML_EXPERIMENTS_DATA_DIR / <799 slug>`.
    """
    return ML_EXPERIMENTS_DATA_DIR / REFERENCE_SLUG


def input_tables(*, settings: MsaSettings) -> Path:
    """Return the folder of experiment 793's built tables, which 801 only reads."""
    return ML_EXPERIMENTS_DATA_DIR / settings.base.input_slug / "tables"


def require_markers(*, settings: MsaSettings, code_dir: Path = CODE_DIR) -> None:
    """Refuse to continue unless every marker exists and records every script as it is now.

    Args:
        settings: The run settings, which name the experiment's data folder.
        code_dir: The code folder whose scripts the markers must record.

    Raises:
        GateError: If an imported file differs from its pinned hash, or a marker is missing or
            unreadable, or a file's hash differs, or a file is new or gone.
    """
    now = script_hashes(code_dir=code_dir)
    edited = changed_imports()
    if edited:
        msg = f"imported files differ from the pinned commit 66ce4d657: {edited}"
        raise GateError(msg)
    for marker in MARKERS:
        path = experiment_dir(settings=settings) / "review" / f"{marker}.json"
        if not path.is_file():
            msg = f"review marker {path} is missing; this phase waits for its review"
            raise GateError(msg)
        try:
            recorded: dict[str, str] = json.loads(path.read_text())["scripts"]
        except (ValueError, KeyError, TypeError) as error:
            msg = f"review marker {path} is not readable: {error}"
            raise GateError(msg) from error
        changed = sorted(
            name for name in set(recorded) | set(now) if recorded.get(name) != now.get(name)
        )
        if changed:
            msg = f"scripts changed since the review recorded in {path}: {changed}"
            raise GateError(msg)
    print(f"Review markers {list(MARKERS)} found; {len(now)} script hashes match.", flush=True)


def output_root(*, settings: MsaSettings, smoke: bool, smoke_dir: Path = SMOKE_DIR) -> Path:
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


def gate_or_smoke(*, settings: MsaSettings, smoke: bool, smoke_dir: Path = SMOKE_DIR) -> Path:
    """Check the gate of a real run, and return the folder the phase writes under.

    A refused real run exits with `EXIT_GATE`.

    Args:
        settings: The run settings.
        smoke: Whether this is a smoke run, which skips the gate.
        smoke_dir: The smoke run's folder.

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


def check_months(*, settings: MsaSettings, months: list[str], sealed: bool) -> None:
    """Exit with `EXIT_GATE` if a month is sealed and the run was not given `--sealed`.

    Args:
        settings: The run settings, whose country names the first sealed month.
        months: The test months, `YYYY-MM`.
        sealed: Whether `--sealed` was given.
    """
    first_sealed = settings.base.country.sealed_from_month
    refused = sorted(month for month in months if month >= first_sealed)
    if refused and not sealed:
        print(
            f"Refused: {refused} are sealed (from {first_sealed}); pass --sealed only once the "
            "maintainer has approved the sealed run.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(EXIT_GATE)


def comparison_approved(*, root: Path) -> bool:
    """Return whether the manager approved the comparison phase (stage C).

    Args:
        root: The experiment's output folder.

    Returns:
        True when `approvals/comparison.json` exists and holds `"approved": true`.
    """
    path = root / APPROVAL_FILE
    if not path.is_file():
        return False
    try:
        return bool(json.loads(path.read_text()).get("approved", False))
    except ValueError, AttributeError:
        return False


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
    """Print the marker body (the hash of every script) and the fingerprint a verdict names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["hashes", "fingerprint"])
    args = parser.parse_args()
    hashes = script_hashes()
    if args.command == "fingerprint":
        print(fingerprint(hashes=hashes))
        return
    print(json.dumps({"scripts": hashes}, indent=2))


if __name__ == "__main__":
    main()
