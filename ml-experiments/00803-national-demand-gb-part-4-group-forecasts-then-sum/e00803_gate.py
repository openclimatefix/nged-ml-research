"""Experiment 803: the review gate, the output folders, the exit codes, and the sealed months.

Three review markers gate every real (non-smoke) phase: `code_review`, `fixed_code_review`, then
`smoke_review`, each written by `ml-experiments/gate_record.py` from an Opus verdict file. Each
marker is `review/<marker>.json` in the experiment's data folder and holds, under `scripts`, the
sha256 of every Python file directly in this folder (the body that `python e00803_gate.py hashes`
prints). A phase refuses, with `EXIT_GATE`, if a marker is missing or any hash differs from the
file on disk now.

The files of experiments 799, 778, 559, 560, 677, and 397 that 803 imports are not in the marker.
The gate compares each with its sha256 in `PINNED_IMPORT_HASHES` (the file at commit 26868b5d0) and
refuses the phase on any difference. A `--smoke` run skips the gate and writes only under
`--smoke-dir`, a folder under `.claude/scratch/`.

The exit codes differ, so a supervisor can tell the cases apart:

- `EXIT_GATE` (5): a review gate or the sealed-month check refused the phase;
- `EXIT_CHAIN_FAILED` (6): a chain raised; its failure record holds the message and traceback;
- `EXIT_GPU_BUSY` (7): the launcher found another process on the GPU and started nothing;
- `EXIT_STOP_LINE` (8): the launcher reached a stop line of GPU-process-hours;
- `EXIT_PHASE_REFUSED` (9): the launcher's phase needs an earlier result that is missing.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Final, Literal

from e00799_gate import (
    EXIT_CHAIN_FAILED,
    EXIT_GATE,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
    pid_alive,
)
from e00803_paths import experiment_folders
from e00803_settings import EXPERIMENT_SLUG
from studies.sources import ML_EXPERIMENTS_DATA_DIR

__all__ = [
    "EXIT_CHAIN_FAILED",
    "EXIT_GATE",
    "EXIT_GPU_BUSY",
    "EXIT_PHASE_REFUSED",
    "EXIT_STOP_LINE",
    "pid_alive",
]

MarkerType = Literal["code_review", "fixed_code_review", "smoke_review"]
MARKERS: Final[tuple[MarkerType, ...]] = ("code_review", "fixed_code_review", "smoke_review")
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
SCRATCH_DIR: Final[Path] = CODE_DIR.parents[1] / ".claude" / "scratch"
SMOKE_DIR: Final[Path] = SCRATCH_DIR / "e00803_smoke"

PINNED_IMPORT_HASHES: Final[dict[str, str]] = {
    "e00799_chain.py": "5e9effb214a09b2143e9b14f2f3f8f310415fbe609271226578d9e7938eb8f99",
    "e00799_launch.py": "9cb75d256ce7461a32bdd524a473401f51b64312e6dfc240074e8f02cfa7b1c0",
    "e00799_gate.py": "93fd5113cf4bd716cd3cafe3381456acc9bbf71348b624e743953c7b1cf275ac",
    "e00799_model.py": "1e32a142a7bf87f521772b3c6a02c4248a180d410f62b9bfbb977ca867087b31",
    "e00799_score.py": "ae66d2b2ba311991b788e8729cb93afaa52c4d495513fe9cf2c3747044a6c2a4",
    "e00799_settings.py": "f1fa6ab4e08e4a731896e0fa57d8ab3e1f7bce5fd0bd4e593b42d6946e3433af",
    "e00799_train.py": "473304dae32a8cb8ae6dcd5c92d21cb04f65159f4b809fec607b0881c95124d5",
    "e00799_world.py": "b934626c1d3e820da54c99982c6228b1145f6a276ee2be16f0a7c17070e0dac2",
    "e00778_gate.py": "84983cf6fd2c8311d25362e2fe90b9d875dd5e6461e28597a1fb43346a9f6982",
    "e00677_model.py": "28a6b0ac11f5c31d4fec6879b103af0f9f66b23a5c9a679984c57e1dda19dd6d",
    "e00560_model.py": "d087f1c5a91f86046f30c8e1eb080b46913137b699bd3addc08d840fd37d4273",
    "e00559_model.py": "c1c4c97768b66c80e99a8532970bf9ba333625d0dc901b4e5f597fb1a7075f9b",
    "e00397_models.py": "c93170a7cd0d1c1859f8ce91bf3bac4345899db538e1a3041a366c01c6eb265f",
    "e00572_model.py": "7ed2388da51ad4cecfe9add2c549d235e6db0fcd3fee38f19ca0d022292c3331",
    "e00574_model.py": "b3e775daae1684eb810c5ef348d4d750f47103fed916393652c2c2c7176df663",
    "e00591_model.py": "33a2e8be6a4a617891e2bbe69cea645cc7f064a7951b0e54e4470c1c14aafaee",
    "e00545_model.py": "d2e6183e6c0e2d7bf8ed873b66b0e5dfeef55e1aca500da00ce6a3a7588db266",
    "e00778_settings.py": "a79dc10dfff6b0242c51414ca630dcbcae5e626d54b985b9995a06f984ba20af",
    "e00778_tables.py": "5940036e531473206a8ed0d5a33366b39d90da619d0d79bf5ccd0564e32da205",
    "e00799_paths.py": "1b7780047cabd1d049bb1acf3163a1318da619176c734a5b947683acd92e1276",
    "e00565_model_variants.py": "edd6271fdab86e92357b2c470392426f5616cffca6718fcc8abe531947ea963a",
    "e00559_model_drift.py": "32a4bce525f469c1310e3dd3f33ffd8fb3b2037fd03cf9d9d1e20291ced1b86a",
    "e00778_ens_interpolation.py": (
        "1bddc5ca0360a05adec576c9af22787bbddfdc473bb1ab407c74eab55d8691c1"
    ),
}
"""The sha256 of each imported file at commit 26868b5d0 (experiments 799, 778, 677, and earlier)."""


EXIT_SHORT_FOLD: Final[int] = 10
"""A pair stopped because a fold has too few hours for an out-of-fold network."""


class GateError(RuntimeError):
    """A review marker is missing, a script changed after its review, or an import changed."""


def script_hashes(*, code_dir: Path = CODE_DIR) -> dict[str, str]:
    """Return the sha256 of every Python file directly in a code folder, by file name.

    Same files and digest as `gate_record.script_hashes`.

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
        folders: The folders to search; `e00803_paths.experiment_folders()` by default.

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


def edited_imports(*, folders: list[Path] | None = None) -> list[str]:
    """Return the imported files whose hash differs from the pin, or that are missing."""
    now = imported_hashes(folders=folders)
    return sorted(name for name, pinned in PINNED_IMPORT_HASHES.items() if now.get(name) != pinned)


def code_fingerprint() -> str:
    """Return one sha256 over this folder's scripts and the pinned imported files."""
    payload = {"own": script_hashes(), "imports": imported_hashes()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def experiment_dir() -> Path:
    """Return the experiment's data folder."""
    return ML_EXPERIMENTS_DATA_DIR / EXPERIMENT_SLUG


def require_markers() -> None:
    """Refuse unless every marker exists, every script matches, and every import is pinned.

    Raises:
        GateError: On a missing marker, a changed script, or an edited import.
    """
    edited = edited_imports()
    if edited:
        msg = f"imported files differ from the pinned commit 26868b5d0: {edited}"
        raise GateError(msg)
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


def gate_or_smoke(*, smoke: bool, smoke_dir: Path = SMOKE_DIR) -> Path:
    """Check the gate of a real run, and return the folder the phase writes under.

    A refused real run exits with `EXIT_GATE`.

    Args:
        smoke: Whether this is a smoke run, which skips the gate.
        smoke_dir: The smoke run's folder, which must lie under `SCRATCH_DIR`.

    Returns:
        The output folder, created if missing.

    Raises:
        ValueError: If the smoke folder is not under `SCRATCH_DIR`.
    """
    if not smoke:
        try:
            require_markers()
        except GateError as error:
            print(f"Refused: {error}", file=sys.stderr, flush=True)
            sys.exit(EXIT_GATE)
    elif not smoke_dir.resolve().is_relative_to(SCRATCH_DIR.resolve()):
        msg = f"the smoke folder {smoke_dir} is not under {SCRATCH_DIR}"
        raise ValueError(msg)
    root = smoke_dir if smoke else experiment_dir()
    root.mkdir(parents=True, exist_ok=True)
    return root


def check_months(*, months: list[str], sealed: bool, first_sealed: str) -> None:
    """Exit with `EXIT_GATE` if a month is sealed and the run was not given `--sealed`."""
    refused = sorted(month for month in months if month >= first_sealed)
    if refused and not sealed:
        print(f"Refused: {refused} are sealed (from {first_sealed}).", file=sys.stderr, flush=True)
        sys.exit(EXIT_GATE)


def pair_dir(*, root: Path, month: str, seed: int) -> Path:
    """Return the folder of one pair of month and seed under an output root."""
    return root / "pairs" / month / f"s{seed}"


def failure_path(*, root: Path, month: str, seed: int) -> Path:
    """Return the failure record of a pair, beside its folder."""
    return pair_dir(root=root, month=month, seed=seed).with_name(f"s{seed}.failure.json")


def pair_finished(*, folder: Path) -> bool:
    """Return whether a pair finished under the code as it is now."""
    path = folder / "done.json"
    if not path.exists():
        return False
    return json.loads(path.read_text()).get("fingerprint") == code_fingerprint()


def write_atomic(*, path: Path, text: str) -> None:
    """Write a text file through a temporary name in the same folder, then rename it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text)
    temporary.replace(path)


def add_common_arguments(*, parser: argparse.ArgumentParser) -> None:
    """Add `--smoke`, `--smoke-dir`, and `--sealed`."""
    parser.add_argument("--smoke", action="store_true", help="write only to the smoke folder")
    parser.add_argument("--smoke-dir", type=Path, default=SMOKE_DIR)
    parser.add_argument("--sealed", action="store_true", help="allow the sealed months")


def main() -> None:
    """Print the marker body: the hash of every script in the code folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["hashes"])
    parser.parse_args()
    print(json.dumps({"scripts": script_hashes()}, indent=2))


if __name__ == "__main__":
    main()
