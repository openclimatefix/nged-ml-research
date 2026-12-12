"""Experiment 793: the review gate and the sealed-month guard every phase shares.

Three review markers gate the real (non-smoke) phases, each written only when its review passes:

- `review/code_review.json` before the table build, the ENS reduction, the GAM (P0 included), and
  the benchmarks;
- `review/smoke_review.json` before the scorer and the report;
- `review/t925_download_review.md`, ending in `PASS`, before `e00793_dynamical.py fetch`.

A JSON marker holds the body that `python e00793_gate.py hashes` prints: the sha256 of every
Python file in this folder. A phase refuses (exit code 5) if its marker is missing or a hash
differs from the file on disk. A `--smoke` run skips the gate, reads the tables a smoke run of
`e00793_tables.py` wrote, and writes only under `.claude/scratch/e00793_smoke/`. A run given both
`--smoke` and `--sealed` is refused.

```bash
.venv/bin/python ml-experiments/<this folder>/e00793_gate.py hashes
```
"""

import hashlib
import json
import sys
from pathlib import Path
from typing import Final, Literal

from e00793_settings import EXPERIMENT_DIR, GB

MarkerType = Literal["code_review", "smoke_review"]

CODE_DIR: Final[Path] = Path(__file__).resolve().parent
SMOKE_DIR: Final[Path] = CODE_DIR.parents[1] / ".claude" / "scratch" / "e00793_smoke"
EXIT_GATE: Final[int] = 5
"""The exit code of a refused phase, distinct from a crash (1)."""


class GateError(RuntimeError):
    """A phase's review marker is missing or out of date."""


def script_hashes() -> dict[str, str]:
    """Return the sha256 of every Python file in this folder, by file name."""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(CODE_DIR.glob("*.py"))
    }


def require_marker(*, marker: MarkerType, review_dir: Path = EXPERIMENT_DIR / "review") -> None:
    """Refuse to continue unless the marker exists and records every script as it is now.

    Args:
        marker: The review whose marker this phase needs.
        review_dir: The folder of markers.

    Raises:
        GateError: If the marker is missing or a script's hash differs.
    """
    path = review_dir / f"{marker}.json"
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


def gate_or_smoke(*, smoke: bool, marker: MarkerType) -> Path:
    """Check a real run's gate and return the folder the phase writes under.

    Args:
        smoke: Whether this is a smoke run, which skips the gate.
        marker: The marker a real run needs.

    Returns:
        The experiment's data folder, or the smoke folder.
    """
    if not smoke:
        try:
            require_marker(marker=marker)
        except GateError as error:
            print(f"Refused: {error}", file=sys.stderr, flush=True)
            sys.exit(EXIT_GATE)
    root = SMOKE_DIR if smoke else EXPERIMENT_DIR
    root.mkdir(parents=True, exist_ok=True)
    return root


def check_months(*, months: list[str], sealed: bool, smoke: bool) -> None:
    """Refuse a sealed month (June 2026 onwards) unless the run was given `--sealed`.

    A smoke run never reads a sealed month, so `--smoke` with `--sealed` is refused too.

    Args:
        months: The test months, `YYYY-MM`.
        sealed: Whether `--sealed` was given.
        smoke: Whether `--smoke` was given.
    """
    if sealed and smoke:
        print("Refused: --smoke and --sealed together.", file=sys.stderr, flush=True)
        sys.exit(EXIT_GATE)
    refused = sorted(month for month in months if month >= GB.sealed_from_month)
    if refused and not sealed:
        print(f"Refused: {refused} are sealed.", file=sys.stderr, flush=True)
        sys.exit(EXIT_GATE)


if __name__ == "__main__":
    print(json.dumps({"scripts": script_hashes()}, indent=2))
