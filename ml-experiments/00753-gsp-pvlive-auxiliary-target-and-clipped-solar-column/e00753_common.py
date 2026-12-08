"""Experiment 753: constants, paths, and review gates.

The arms are the PV_Live auxiliary-target arm (X) and the clipped-solar-column arm (S), which
refit experiment 740's arm R with seeds 0 to 9.

Every fit runs experiment 740's reviewed scripts, or this folder's `e00753_fit.py` (which imports
them), with `E00740_ROOT` set to `<experiment 753's data folder>/<ARM>`, where `ARM` is X, S, or one
of the known-answer gates X0 and S0. Experiment 740's own data folder, experiment 750's data folder,
and `arm_R` of both are only read. Experiment 740's scripts gate themselves on experiment 740's
review markers; this module adds experiment 753's own markers, which record the hashes of this
folder's scripts and of everything experiment 740's markers cover.

Four marker files gate the chain, each written only when its review passes:

- `reviews/code_review.json` and `reviews/e740/code_review.json` before the smoke run;
- `reviews/smoke_review.json` and `reviews/e740/smoke_review.json` before gate G and the full fits;
- `reviews/fixed_code_review.json` before the scorer and the report;
- `reviews/results_review.json` before the figures.

Each `reviews/<marker>.json` holds the body `python e00753_common.py hashes` prints; each
`reviews/e740/<marker>.json` holds the body experiment 740's `python e00740_common.py hashes`
prints, which experiment 740's scripts check through `e00753_run740.py`.

Smoke mode (`E753_SMOKE=1`, set by `run_score.sh --smoke`) runs the scorer, the report, the checks,
and the figures once on validation forecasts under a scratch `E753_ROOT`, for fold 2026-03 and seeds
0 and 9. It needs only `reviews/code_review.json` to exist (its hashes are not compared, because
the smoke run edits scripts after that review) and refuses every other marker and the experiment's
own data folder, so it can never write a number that a verdict reads.

Usage: `python e00753_common.py hashes` prints the review-marker body;
`python e00753_common.py require MARKER SCRIPT` exits 5 if the marker is missing or stale.
"""

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Final, Literal

import e00740_common as k740  # ty: ignore[unresolved-import]
from studies.sources import ML_EXPERIMENTS_DATA_DIR, STUDIES_DATA_DIR

MarkerType = Literal["code_review", "fixed_code_review", "smoke_review", "results_review"]
"""`code_review` gates the smoke run; `smoke_review`, written after the smoke run and the second
review of the fixed code, gates gate G and the full fits; `fixed_code_review` gates the scorer and
report, and `results_review` the figures."""
ArmType = Literal["X", "S", "X0", "S0"]

NAME: Final[str] = "00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
"""The experiment's private data folder; each arm's root is a folder of it."""
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REVIEWS_DIR: Final[Path] = DATA_DIR / "reviews"
ARMS: Final[tuple[ArmType, ...]] = ("X", "S", "X0", "S0")
FULL_ARMS: Final[tuple[ArmType, ...]] = ("X", "S")
"""The arms scored against the control; X0 and S0 are the known-answer gates."""
GATE_OF: Final[dict[str, str]] = {"X": "X0", "S": "S0"}
SEEDS: Final[tuple[int, ...]] = tuple(range(10))
FIRST_SEEDS: Final[tuple[int, ...]] = (0, 1)
"""The seeds fitted first, so that a fault shows early; seeds 2 to 9 follow."""
REST_SEEDS: Final[tuple[int, ...]] = tuple(s for s in SEEDS if s not in FIRST_SEEDS)
GATE_MONTHS: Final[tuple[str, ...]] = ("2025-12", "2026-06")
GATE_SEED: Final[int] = 0
MONTHS: Final[tuple[str, ...]] = k740.MONTHS
TAG: Final[str] = k740.TAG
GROUP: Final[str] = k740.GROUP
DELIVERY_COLUMNS: Final[tuple[str, ...]] = k740.DELIVERY_COLUMNS
DELIVERY_LEVELS: Final[tuple[float, ...]] = (
    0.01,
    0.02,
    0.05,
    0.10,
    0.20,
    0.35,
    0.50,
    0.65,
    0.80,
    0.90,
    0.95,
    0.98,
    0.99,
)
"""NGED's 13 delivery levels, in the order of `DELIVERY_COLUMNS`."""
SERIES: Final[tuple[int, ...]] = (k740.SERIES_28, k740.SERIES_27)
SELECTION_END: Final[str] = "2026-07-01"
"""Valid times before this date are the selection months, the only rows that decide the verdict."""

AUX_WEIGHT: Final[float] = 0.2
"""Weight of the auxiliary PV_Live loss in arm X's pre-training; zero in arm X0 and in every stage
after pre-training."""
AUX_HEAD_SEED: Final[int] = 4321
"""Seed of the auxiliary head's initialisation, drawn inside `torch.random.fork_rng` so that every
other module's draws equal arm R's."""
AUX_LABEL_EMBARGO_DAYS: Final[int] = 3
"""PV_Live labels exist only for pre-training rows with valid time up to the refit minus this."""
LABEL_MISSING: Final[float] = -1.0e9
"""The finite sentinel of a missing label (experiment 574's pre-training builder asserts that
every extra column is finite); the network treats a label below `LABEL_LIMIT` as missing."""
LABEL_LIMIT: Final[float] = -1.0e8
SOFTMIN_TAU: Final[float] = 0.05
K_START: Final[float] = 1 / 1.3
"""The initial clip level of every grid supply point, in load-factor units."""
LOAD_FACTOR_SCALE: Final[tuple[float, float]] = (0.1, 0.2)
"""Mean and scale of the fixed affine map applied to the PV_Live label and to both solar columns."""
TILT_DEG: Final[float] = 35.0
ALBEDO: Final[float] = 0.2
DAYLIGHT_FLOOR_W_M2: Final[float] = 20.0
"""Production's `DAYLIGHT_FLOOR_W_M2`: below this clear-sky mean the sky index is not defined."""
SMOKE_PRETRAIN_EPOCHS_X: Final[int] = 3
"""Epochs of arm X's smoke pre-training, so that the auxiliary-loss stop rule can be read."""
AUX_STOP_RATIO: Final[float] = 0.8
"""Stop rule 2: after the smoke epochs, the auxiliary validation loss must be below this share of
the loss of a constant predictor."""
PVLIVE_GSP_OF_PRIMARY: Final[tuple[int, int]] = (24, 298)
"""PV_Live grid supply point IDs of network primaries 0 (D1, series 28) and 1 (D6, series 27)."""
PVLIVE_GSP_NAMES: Final[tuple[str, str]] = ("BICF_1", "WALP_B")
"""The names the download's `gsp_name` column holds for those two IDs, asserted by the label
builder."""

E740_ROOT: Final[Path] = k740.DATA_DIR
E740_BASELINES: Final[Path] = E740_ROOT / "arm_R" / "baselines" / "test"
"""Experiment 740's climatology and manual-heuristic forecasts for arm R's test rows."""
E740_OBSERVED: Final[Path] = E740_ROOT / "arm_R" / "inputs" / "observed.parquet"
E750_NAME: Final[str] = "00750-gsp-lag-network-ten-seeds"
E750_ROOT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E750_NAME
E750_SEED_PREDS13: Final[Path] = E750_ROOT / "arm_R" / "work" / "gsp" / "seed_preds13" / TAG
"""Experiment 750's stored arm R forecasts at 13 levels, seeds 0 to 9: the control C."""
PVLIVE_MARKET: Final[Path] = (
    STUDIES_DATA_DIR / "downloads" / "market" / "pv_live_gsp" / "pv_live_gsp.parquet"
)
"""PV_Live half-hours from 2019 (start-labelled), fetched by the market download."""

SMOKE_ENV: Final[str] = "E753_SMOKE"
"""The environment variable (set to `1`) that switches the scoring stages to smoke mode."""
SMOKE_MONTH: Final[str] = "2026-03"
"""The one fold the smoke run holds."""
SMOKE_SEEDS: Final[tuple[int, ...]] = (0, 9)
"""The seeds the smoke run holds."""
SMOKE_CONTROL_ARM: Final[str] = "R"
"""The smoke run's control: its own arm R (experiment 750's stored forecasts are never read)."""
SMOKE_MARKER: Final[MarkerType] = "code_review"
"""The only marker a smoke run may use."""
VALIDATION_SUBDIR: Final[str] = "seed_preds13_val"
"""The folder of validation-row forecasts at 13 levels, beside `seed_preds13` (test rows)."""

MISSING_MARKER_EXIT: Final[int] = 5
FAILED_EXIT: Final[int] = 3
GATE_FAILED_EXIT: Final[int] = 4


class GateError(k740.GateError):
    """A review marker is missing or records scripts that have changed since the review.

    The class derives from experiment 740's `GateError`, so `k740.run_guarded` returns the marker
    exit code (5) for a refusal raised inside this experiment's fit script.
    """


def is_smoke() -> bool:
    """Return whether the scoring stages run in smoke mode (`E753_SMOKE=1`)."""
    return os.environ.get(SMOKE_ENV) == "1"


def active_months() -> tuple[str, ...]:
    """Return the folds the scoring stages read: the smoke fold in smoke mode, else `MONTHS`."""
    return (SMOKE_MONTH,) if is_smoke() else MONTHS


def active_seeds() -> tuple[int, ...]:
    """Return the seeds the scoring stages read: the smoke seeds in smoke mode, else `SEEDS`."""
    return SMOKE_SEEDS if is_smoke() else SEEDS


def top_root() -> Path:
    """Return the folder that holds the arms: `E753_ROOT`, or the experiment's data folder.

    Returns:
        The folder that holds one sub-folder per arm.

    Raises:
        GateError: In smoke mode, if `E753_ROOT` is unset or is the experiment's data folder.
    """
    override = os.environ.get("E753_ROOT")
    root = Path(override).resolve() if override else DATA_DIR
    if is_smoke() and (override is None or root == DATA_DIR.resolve()):
        msg = "smoke mode needs E753_ROOT set to a scratch folder, not the experiment's data folder"
        raise GateError(msg)
    return root


def arm_dir(*, arm: str) -> Path:
    """Return an arm's root, which is also the arm's `E00740_ROOT`."""
    return top_root() / arm


def seed_dir(*, arm: str, validation: bool = False) -> Path:
    """Return the folder of an arm's forecasts at 13 levels (one Parquet file per month and seed).

    Args:
        arm: The arm.
        validation: Whether to return the folder of the validation rows' forecasts instead of the
            test rows' (smoke mode reads only the validation rows).

    Returns:
        The folder of the arm's forecasts.
    """
    subdir = VALIDATION_SUBDIR if validation else "seed_preds13"
    return arm_dir(arm=arm) / "arm_R" / "work" / GROUP / subdir / TAG


def reviews_dir() -> Path:
    """Return the review-marker folder (always the experiment's own, even in a smoke run)."""
    return REVIEWS_DIR


def script_hashes() -> dict[str, str]:
    """Return the SHA-256 of this folder's scripts and of every file experiment 740's markers hash.

    This folder's files are keyed as `e753/<name>`; experiment 740's keys are kept as they are.
    """
    files = {f"e753/{p.name}": p for p in [*CODE_DIR.glob("*.py"), *CODE_DIR.glob("*.sh")]}
    out = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    out.update(k740.script_hashes())
    return dict(sorted(out.items()))


def require_marker(*, marker: MarkerType, script: str) -> None:
    """Refuse to continue unless the marker exists and records every script as it is now.

    Args:
        marker: The review whose marker is required.
        script: The script asking for the gate, keyed as in `script_hashes` (`e753/<name>` for this
            folder's scripts, the bare file name for experiment 740's).

    Raises:
        GateError: If the marker is missing, a recorded hash differs from the hash now, or the
            asking script is not in the marker.
    """
    path = REVIEWS_DIR / f"{marker}.json"
    if is_smoke() and marker != SMOKE_MARKER:
        msg = f"smoke mode may use only the {SMOKE_MARKER} marker, not {marker}"
        raise GateError(msg)
    if not path.exists():
        msg = f"review marker {path} is missing; this phase waits for its review"
        raise GateError(msg)
    if is_smoke():
        print(
            f"review marker {marker} found; smoke mode does not compare script hashes", flush=True
        )
        return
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
        print("usage: e00753_common.py hashes | require MARKER SCRIPT", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
