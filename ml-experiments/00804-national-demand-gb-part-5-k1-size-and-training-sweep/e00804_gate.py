"""Experiment 804: the review gate, the pinned imports, the output folder, and the exit codes.

Three review markers gate every real (non-smoke) phase, in the order `code_review`,
`fixed_code_review`, `smoke_review`. Each is `review/<marker>.json` in the experiment's data folder
and holds `{"scripts": {name: sha256}}` for every Python file in this folder, as
`ml-experiments/gate_record.py` writes it. A phase refuses with `EXIT_GATE` if a marker is missing
or any hash differs from the file on disk now.

The code this experiment imports from earlier experiments is pinned in `e00804_pins.py`
(`PINNED_SHA256`, written by `python e00804_gate.py pin`, whose file then enters the fingerprint
of this folder). A phase refuses with `EXIT_GATE` if an imported file differs from its pin. The
tables of experiment 799 that the chains read are hashed, and the hash is recorded at the first
real launch and checked on every later one.

A `--smoke` run skips the markers, writes only under a folder in `.claude/scratch/`, and reads
experiment 799's tables and nothing else of the real data folder's output.

The exit codes are those of `e00799_gate`; the launcher's busy-GPU code differs from the chain's
failure code.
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
    chain_dir,
    failure_path,
    remove_stale_staging,
    write_atomic,
)
from e00804_paths import EXPERIMENT_IDS, REPO_ROOT
from e00804_settings import BASE_EXPERIMENT_SLUG, EXPERIMENT_SLUG
from studies.sources import ML_EXPERIMENTS_DATA_DIR

__all__ = [
    "EXIT_CHAIN_FAILED",
    "EXIT_GATE",
    "EXIT_GPU_BUSY",
    "EXIT_PHASE_REFUSED",
    "EXIT_STOP_LINE",
    "chain_dir",
    "failure_path",
    "remove_stale_staging",
    "write_atomic",
]

MARKERS: Final[tuple[str, ...]] = ("code_review", "fixed_code_review", "smoke_review")
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
SCRATCH_DIR: Final[Path] = CODE_DIR.parents[1] / ".claude" / "scratch"
SMOKE_DIR: Final[Path] = SCRATCH_DIR / "e00804_smoke"
PINS_FILE: Final[Path] = CODE_DIR / "e00804_pins.py"


class GateError(RuntimeError):
    """A marker is missing, or a script or a pinned import changed after its review."""


def script_hashes() -> dict[str, str]:
    """Return the sha256 of every Python file in this folder, by file name."""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(CODE_DIR.glob("*.py"))
    }


def code_fingerprint() -> str:
    """Return one sha256 for the hash of every script in this folder now (pins file included)."""
    return hashlib.sha256(json.dumps(script_hashes(), sort_keys=True).encode()).hexdigest()


def imported_files() -> list[Path]:
    """Return every top-level Python file of the folders this experiment imports."""
    files: list[Path] = []
    for experiment_id in EXPERIMENT_IDS:
        folder = min((REPO_ROOT / "ml-experiments").glob(f"{experiment_id}-*"))
        files += sorted(folder.glob("*.py"))
    return files


def imported_hashes() -> dict[str, str]:
    """Return the sha256 of every imported file, keyed by `<folder>/<file>`."""
    return {
        f"{path.parent.name}/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
        for path in imported_files()
    }


def pinned_hashes() -> dict[str, str]:
    """Return the pins of `e00804_pins.py`, or an empty dict if the file is missing."""
    if not PINS_FILE.exists():
        return {}
    namespace: dict[str, dict[str, str]] = {}
    exec(PINS_FILE.read_text(), namespace)  # noqa: S102 - our own generated, reviewed file
    return namespace["PINNED_SHA256"]


def check_pins() -> list[str]:
    """Return the imported files that differ from their pin, or are new or gone."""
    pins, now = pinned_hashes(), imported_hashes()
    return sorted(name for name in set(pins) | set(now) if pins.get(name) != now.get(name))


def experiment_dir() -> Path:
    """Return this experiment's data folder."""
    return ML_EXPERIMENTS_DATA_DIR / EXPERIMENT_SLUG


def rows_root() -> Path:
    """Return experiment 799's data folder, whose `tables/` the chains only read."""
    return ML_EXPERIMENTS_DATA_DIR / BASE_EXPERIMENT_SLUG


def tables_hash() -> str:
    """Return one sha256 over the bytes of every file under 799's `tables/`, in path order."""
    digest = hashlib.sha256()
    root = rows_root() / "tables"
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(root)).encode())
        with path.open("rb") as handle:
            while block := handle.read(1 << 24):
                digest.update(block)
    return digest.hexdigest()


def check_tables_hash() -> None:
    """Record the tables hash at the first real launch, and refuse if a later one differs.

    Raises:
        GateError: If the tables differ from the hash recorded at the first launch.
    """
    path = experiment_dir() / "logs" / "rows_tables_sha256.json"
    now = tables_hash()
    if not path.exists():
        write_atomic(path=path, text=json.dumps({"sha256": now}))
        return
    recorded = json.loads(path.read_text())["sha256"]
    if recorded != now:
        msg = f"experiment 799's tables changed since the first launch: {recorded} -> {now}"
        raise GateError(msg)


def require_markers() -> None:
    """Refuse unless every marker exists and records every script as it is now, and pins hold.

    Raises:
        GateError: If a marker is missing or stale, or an imported file differs from its pin.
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
    drifted = check_pins()
    if drifted:
        msg = f"imported files differ from their pins: {drifted}"
        raise GateError(msg)
    check_tables_hash()
    print(f"Review markers {list(MARKERS)}, pins, and tables hash hold.", flush=True)


def output_root(*, smoke: bool, smoke_dir: Path = SMOKE_DIR) -> Path:
    """Return the folder a phase writes under: this data folder, or the smoke folder.

    Args:
        smoke: Whether this is a smoke run.
        smoke_dir: The smoke folder, which must lie under `SCRATCH_DIR`.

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

    Args:
        smoke: Whether this is a smoke run, which skips the markers.
        smoke_dir: The smoke folder.

    Returns:
        The output folder. A refused real run exits with `EXIT_GATE`.
    """
    if not smoke:
        try:
            require_markers()
        except GateError as error:
            print(f"Refused: {error}", file=sys.stderr, flush=True)
            sys.exit(EXIT_GATE)
    return output_root(smoke=smoke, smoke_dir=smoke_dir)


def chain_fingerprint(*, folder: Path) -> str | None:
    """Return the fingerprint a finished chain's `done.json` records, or None."""
    path = folder / "done.json"
    if not path.exists():
        return None
    recorded = json.loads(path.read_text()).get("fingerprint")
    return recorded if isinstance(recorded, str) else None


def chain_finished(*, folder: Path) -> bool:
    """Return whether a chain finished under the code (and pins) as they are now."""
    return chain_fingerprint(folder=folder) == code_fingerprint()


def main() -> None:
    """Print the marker body (`hashes`), or write `e00804_pins.py` from the imports now (`pin`)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["hashes", "pin"])
    args = parser.parse_args()
    if args.command == "hashes":
        print(json.dumps({"scripts": script_hashes()}, indent=2))
        return
    lines = [
        "# ruff: noqa: E501 - a pin is a long path and a 64-character hash",
        '"""The sha256 of every imported file at launch (written by `e00804_gate.py pin`)."""',
        "",
    ]
    lines += ["PINNED_SHA256: dict[str, str] = {"]
    lines += [f'    "{name}": "{digest}",' for name, digest in sorted(imported_hashes().items())]
    lines += ["}", ""]
    PINS_FILE.write_text("\n".join(lines))
    print(f"Wrote {PINS_FILE} with {len(imported_hashes())} pins.")


if __name__ == "__main__":
    main()
