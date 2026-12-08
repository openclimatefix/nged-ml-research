"""Experiment 750: constants, paths, and the review gates of the ten-seed run of arm R.

Experiment 750 refits experiment 740's arm R (the lag-enabled mixture-density neural network at the
2 grid supply points, trained on the right sign of series 28) with seeds 0 to 9. The fits run
experiment 740's reviewed scripts unchanged, with `E00740_ROOT` set to this experiment's data
folder, so experiment 740's own data folder is only read. Experiment 740's scripts gate themselves
on experiment 740's review markers; this module adds experiment 750's own markers, which record the
hashes of this folder's scripts and of everything experiment 740's markers cover.

Four marker files gate the chain, each written only when its review passes:

- `reviews/code_review.json` and `reviews/e740/code_review.json` before the smoke run;
- `reviews/smoke_review.json` and `reviews/e740/smoke_review.json` before the full fits.

Each `reviews/<marker>.json` holds the body `python e00750_common.py hashes` prints; each
`reviews/e740/<marker>.json` holds the body experiment 740's `python e00740_common.py hashes`
prints, which experiment 740's scripts check through `e00750_run740.py`.

Usage: `python e00750_common.py hashes` prints the review-marker body;
`python e00750_common.py require MARKER SCRIPT` exits 5 if the marker is missing or stale.
"""

import hashlib
import json
import sys
from pathlib import Path
from typing import Final, Literal

import e00740_common as k740  # ty: ignore[unresolved-import]
from studies.sources import ML_EXPERIMENTS_DATA_DIR

MarkerType = Literal["code_review", "fixed_code_review", "smoke_review", "results_review"]
"""`code_review` gates the smoke run; `smoke_review`, written after the smoke run and the second
review of the fixed code, gates the full fits; `fixed_code_review` gates the scorer and report, and
`results_review` the figures."""

NAME: Final[str] = "00750-gsp-lag-network-ten-seeds"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
"""The experiment's private data folder, which becomes experiment 740's `E00740_ROOT`."""
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REVIEWS_DIR: Final[Path] = DATA_DIR / "reviews"
ARM: Final[str] = "R"
SEEDS: Final[tuple[int, ...]] = tuple(range(10))
GATE_SEEDS: Final[tuple[int, ...]] = (0, 1)
"""The seeds experiment 740 stored for arm R, refitted here for the reproduction gate."""
NEW_SEEDS: Final[tuple[int, ...]] = tuple(s for s in SEEDS if s not in GATE_SEEDS)
MONTHS: Final[tuple[str, ...]] = k740.MONTHS
TAG: Final[str] = k740.TAG
DELIVERY_COLUMNS: Final[tuple[str, ...]] = k740.DELIVERY_COLUMNS
DELIVERY_LEVELS: Final[tuple[float, ...]] = (
    0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, 0.99,
)  # fmt: skip
"""NGED's 13 delivery levels, in the order of `DELIVERY_COLUMNS`."""
SERIES: Final[tuple[int, ...]] = (k740.SERIES_28, k740.SERIES_27)
SELECTION_END: Final[str] = "2026-07-01"
"""Valid times before this date are the selection months, the only rows that decide the verdict."""
GATE_TOLERANCE: Final[float] = 1e-3
"""The largest allowed absolute quantile difference from experiment 740's stored arm R forecasts,
as a share of capacity, over all 13 levels; experiment 740's own gate allowed it on 11 levels."""
GATE_LOOSE: Final[float] = 1e-4
"""A pass with a larger difference than this is reported as a loose reproduction."""

E740_ROOT: Final[Path] = k740.DATA_DIR
E740_SEED_PREDS13: Final[Path] = E740_ROOT / "arm_R" / "work" / "gsp" / "seed_preds13" / TAG
"""Experiment 740's stored arm R forecasts at 13 levels (share of capacity, native origin)."""
E740_BASELINES: Final[Path] = E740_ROOT / "arm_R" / "baselines" / "test"
"""Experiment 740's climatology and manual-heuristic forecasts for arm R's test rows."""
E740_OBSERVED: Final[Path] = E740_ROOT / "arm_R" / "inputs" / "observed.parquet"
"""Experiment 740's arm R power grid (series 28 negated), which the rebuilt grid must equal."""
SEED_PREDS13: Final[Path] = DATA_DIR / "arm_R" / "work" / "gsp" / "seed_preds13" / TAG
"""This experiment's forecasts at 13 levels, one Parquet file per month and seed."""

MISSING_MARKER_EXIT: Final[int] = 5
FAILED_EXIT: Final[int] = 3


class GateError(RuntimeError):
    """A review marker is missing or records scripts that have changed since the review."""


def script_hashes() -> dict[str, str]:
    """Return the SHA-256 of this folder's scripts and of every file experiment 740's markers hash.

    This folder's files are keyed as `e750/<name>`; experiment 740's keys are kept as they are.
    """
    files = {f"e750/{p.name}": p for p in [*CODE_DIR.glob("*.py"), *CODE_DIR.glob("*.sh")]}
    out = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    out.update(k740.script_hashes())
    return dict(sorted(out.items()))


def require_marker(*, marker: MarkerType, script: str) -> None:
    """Refuse to continue unless the marker exists and records every script as it is now.

    Args:
        marker: The review whose marker is required.
        script: The script asking for the gate, keyed as in `script_hashes` (`e750/<name>` for this
            folder's scripts, the bare file name for experiment 740's).

    Raises:
        GateError: If the marker is missing, a recorded hash differs from the hash now, or the
            asking script is not in the marker.
    """
    path = REVIEWS_DIR / f"{marker}.json"
    if not path.exists():
        msg = f"review marker {path} is missing; this phase waits for its review"
        raise GateError(msg)
    recorded: dict[str, str] = json.loads(path.read_text())["scripts"]
    now = script_hashes()
    changed = sorted(n for n in recorded if recorded[n] != now.get(n))
    if changed:
        msg = f"scripts changed since the review in {path}: {changed}; re-check the diff first"
        raise GateError(msg)
    if script not in recorded:
        msg = f"{script} is not among the scripts the review in {path} recorded"
        raise GateError(msg)
    print(f"review marker {marker} found; {len(recorded)} script hashes match", flush=True)


def main() -> None:
    """Print the review-marker body, or check a marker (exit 5 when it is missing or stale)."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "hashes":
        print(json.dumps({"scripts": script_hashes()}, indent=1))
    elif command == "require" and len(sys.argv) == 4:
        try:
            require_marker(marker=sys.argv[2], script=sys.argv[3])  # ty: ignore[invalid-argument-type]
        except GateError as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            sys.exit(MISSING_MARKER_EXIT)
    else:
        print("usage: e00750_common.py hashes | require MARKER SCRIPT", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
