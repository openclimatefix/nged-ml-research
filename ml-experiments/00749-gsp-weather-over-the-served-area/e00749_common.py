"""Experiment 749: paths, arms, the review gates, and the hand-over to experiment 740's machinery.

Experiment 749 refits experiment 740's arm R (the lag-enabled mixture-density network for the two
grid supply points, GSPs) twice, each with three columns appended to the trailing-weather block B1:

- arm A reads the ENS ensemble-mean shortwave, 2-metre temperature, and 10-metre wind speed averaged
  over the area each GSP serves (`kind` "area" in the tables `e00749_area.py` builds);
- arm P, the placebo, reads the same three variables built by the same code with weight 1 on the
  GSP's home H3 cell (`kind` "home").

Pre-training rows take both arms' three columns from ERA5 (experiment 607's 0.25-degree box), and
fine-tuning and test rows from the ENS archive.

Both arms run experiment 740's code for arm R (series 28's power with the repaired sign). `install`
points experiment 740's module (`e00740_common`) at this experiment: its data folder, its arm
roots (`arm_A`, `arm_P`), its review markers, and its script hashes. Arm R's observed-power file
stays experiment 740's own, read only. Nothing here imports experiment 669's closure at import time.

Usage: `python e00749_common.py hashes` prints the review-marker body (the scripts' SHA-256);
`python e00749_common.py require MARKER SCRIPT` exits 5 if the marker is missing or stale;
`python e00749_common.py exit-record PHASE ARM CODE` records a process that died outside Python.
"""

import hashlib
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Final, Literal

from studies.sources import ML_EXPERIMENTS_DATA_DIR

ArmType = Literal["A", "P"]
KindType = Literal["area", "home"]
MarkerType = Literal["code_review", "smoke_review", "results_review"]

NAME: Final[str] = "00749-gsp-weather-over-the-served-area"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
"""The experiment's private data folder; every real run writes under it."""
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REPO_DIR: Final[Path] = CODE_DIR.parents[1]
REVIEWS_DIR: Final[Path] = DATA_DIR / "reviews"
INPUTS_DIR: Final[Path] = DATA_DIR / "inputs"
"""The weight tables and the area-mean and home-cell weather tables (`e00749_area.py`)."""
E740_NAME: Final[str] = "00740-gsp-retrain-after-series-28-sign-repair"
E740_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E740_NAME
"""Experiment 740's data folder, read only."""
E740_OBSERVED: Final[Path] = E740_DIR / "arm_R" / "inputs" / "observed.parquet"
"""Arm R's observed power (series 28's sign repaired), which both arms read."""
E740_CODE_DIR: Final[Path] = REPO_DIR / "ml-experiments" / E740_NAME
E633_INPUTS: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00633-bakeoff-final-test-bg2-and-lag-enabled-bsp-gsp-network"
    / "inputs"
)
SUMMARY_DIR: Final[Path] = E633_INPUTS / "ens_summary_nodes"
"""Experiment 633's ENS ensemble summaries, one file per daily 00:00 UTC run (arm R's columns)."""
E607_WORK: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00607-bakeoff-extend-cached-inputs-to-2026-10-31" / "work"
)
ERA5_BOX_DIR: Final[Path] = E607_WORK / "era5_stage1_box_extended"
"""ERA5 hourly fields on the 121-point 0.25-degree box, one file per variable."""
ERA5_FEATURES: Final[Path] = E607_WORK / "era5_features.parquet"
"""The stage 1 pilot's half-hourly ERA5 features, rebuilt to 2026-10-31 by experiment 607."""

ARMS: Final[tuple[ArmType, ...]] = ("A", "P")
KIND_OF_ARM: Final[dict[ArmType, KindType]] = {"A": "area", "P": "home"}
KINDS: Final[tuple[KindType, ...]] = ("area", "home")
SERIES_28: Final[int] = 28
"""Bicker Fen 132kV S STN, label D1."""
SERIES_27: Final[int] = 27
"""Walpole 132kV S STN, label D6."""
SITE_OF_SERIES: Final[dict[int, str]] = {SERIES_28: "D1", SERIES_27: "D6"}
GSP_NUMBER: Final[dict[int, int]] = {SERIES_28: 690003, SERIES_27: 690005}
"""Each GSP series' substation number, the key of `Substations.csv`'s `gsp_substation_number`."""
CAPACITY_MW: Final[dict[int, float]] = {SERIES_28: 170.9, SERIES_27: 384.3}
"""Effective capacity per GSP series in MW, as experiment 740 scored it."""
NEW_COLUMNS: Final[tuple[str, ...]] = (
    "served_shortwave",
    "served_temperature_2m",
    "served_wind_speed_10m",
)
"""The three columns appended to B1, in order; arm P's hold the home cell's values."""
SOURCE_OF_COLUMN: Final[dict[str, str]] = {
    "served_shortwave": "shortwave",
    "served_temperature_2m": "temperature_2m",
    "served_wind_speed_10m": "wind_speed_10m",
}
"""Each new column's variable in the weather tables (W m-2, degrees C, m s-1)."""
N_B1_ARM_R: Final[int] = 14
"""Arm R's B1 width (experiment 569's thermal-lag and solar-gain columns)."""
N_B1: Final[int] = N_B1_ARM_R + len(NEW_COLUMNS)
MONTHS: Final[tuple[str, ...]] = (
    "2025-11",
    "2025-12",
    "2026-01",
    "2026-02",
    "2026-03",
    "2026-04",
    "2026-05",
    "2026-06",
    "2026-07",
    "2026-08",
    "2026-09",
    "2026-10",
)
SEEDS: Final[tuple[int, ...]] = tuple(range(10))
SMOKE_MONTH: Final[str] = "2026-03"
HIDDEN_GATE_SEED: Final[int] = 0
FAILED_CHAIN_EXIT: Final[int] = 3
"""Exit code of a phase that raised; differs from the launcher's refusal codes."""
MISSING_MARKER_EXIT: Final[int] = 5
STOP_RULE_EXIT: Final[int] = 6
"""Exit code of `e00749_describe.py` when the pre-fit stop rule fires."""
SIGNAL_EXIT: Final[int] = 128

INSTALLED: dict[str, str] = {}
"""The experiment-749 arm installed in this process (`arm`)."""


class GateError(RuntimeError):
    """A review marker is missing or records scripts that have changed since the review."""


class BuildError(RuntimeError):
    """A weight table or a weather table breaks one of the plan's assertions."""


def experiment_root() -> Path:
    """Return the folder that every output goes under: `E00749_ROOT`, or the data folder."""
    override = os.environ.get("E00749_ROOT")
    return Path(override).resolve() if override else DATA_DIR


def under_data_dir(*, path: Path) -> bool:
    """Return True when `path` lies in the experiment's real data folder."""
    return path.resolve().is_relative_to(DATA_DIR.resolve())


def arm_root(*, arm: ArmType) -> Path:
    """Return the arm's root, which becomes experiment 669's `E00669_ROOT` for that arm."""
    return experiment_root() / f"arm_{arm}"


def script_hashes() -> dict[str, str]:
    """Return the SHA-256 of this folder's scripts, experiment 740's, its closure, and `studies`.

    This folder's files are keyed by name, experiment 740's as `e00740/<file>`, the closure's
    modules as `closure/<file>`, and `src/studies`' files as `studies/<path>`, so an edit to any
    code a phase runs makes a marker stale.
    """
    files = {p.name: p for p in [*CODE_DIR.glob("*.py"), *CODE_DIR.glob("*.sh")]}
    for path in [*E740_CODE_DIR.glob("*.py"), *E740_CODE_DIR.glob("*.sh")]:
        files[f"e00740/{path.name}"] = path
    experiments = CODE_DIR.parent
    import e00740_common as k740  # ty: ignore[unresolved-import]

    extra = ("e00048_build_frames", "e00048_common")
    for name in (*k740.CLOSURE_MODULES, *extra):
        found = sorted(experiments.glob(f"*/{name}.py"))
        if len(found) != 1:
            msg = f"the closure module {name} is in {len(found)} experiment folders, not 1"
            raise BuildError(msg)
        files[f"closure/{name}.py"] = found[0]
    studies = REPO_DIR / "src" / "studies"
    for path in studies.rglob("*.py"):
        files[f"studies/{path.relative_to(studies)}"] = path
    return {key: hashlib.sha256(files[key].read_bytes()).hexdigest() for key in sorted(files)}


def require_marker(*, marker: MarkerType, script: str | None = None) -> None:
    """Refuse to continue unless the review marker exists and records the scripts as they are now.

    A marker is `REVIEWS_DIR/<marker>.json` holding `{"scripts": {name: sha256}}`, written from
    `python e00749_common.py hashes` when the review passes.

    Args:
        marker: The review whose marker is required.
        script: The script asking for the gate; defaults to the running script's file name.

    Raises:
        GateError: If the marker is missing, a recorded script's hash differs from its hash now,
            or the asking script is not in the marker.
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
    asking = script or Path(sys.argv[0]).name
    if asking not in recorded:
        msg = f"{asking} is not among the scripts the review in {path} recorded"
        raise GateError(msg)
    print(f"review marker {marker} found; {len(recorded)} script hashes match", flush=True)


def install(*, arm: ArmType) -> ModuleType:
    """Point experiment 740's module at this experiment's arm, then install 740's arm R.

    After this call `e00740_common.experiment_root()` is this experiment's root, `arm_root` returns
    `arm_A` or `arm_P` whatever arm name 740's code passes, the observed power is experiment 740's
    arm R file, and 740's gates, failure records, and peak log use this experiment's markers and
    log folder. Must run before experiment 669's closure is imported.

    Args:
        arm: The experiment-749 arm, "A" or "P".

    Returns:
        The patched `e00740_common` module.

    Raises:
        GateError: If an arm is already installed in this process.
    """
    import e00740_common as k740  # ty: ignore[unresolved-import]

    if INSTALLED:
        msg = f"arm {INSTALLED['arm']} is already installed in this process"
        raise GateError(msg)
    root = experiment_root()
    k740.experiment_root = experiment_root
    k740.arm_root = lambda *, arm=None: root / f"arm_{INSTALLED['arm']}"
    k740.observed_path = lambda *, arm=None: E740_OBSERVED
    k740.DATA_DIR = DATA_DIR
    k740.REVIEWS_DIR = REVIEWS_DIR
    k740.script_hashes = script_hashes
    k740.require_marker = require_marker
    k740.GateError = GateError
    INSTALLED["arm"] = arm
    return k740


def main() -> None:
    """Print the review-marker body, check a marker, or record a process that died."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "hashes":
        print(json.dumps({"scripts": script_hashes()}, indent=1))
    elif command == "require" and len(sys.argv) == 4:
        try:
            require_marker(marker=sys.argv[2], script=sys.argv[3])  # ty: ignore[invalid-argument-type]
        except GateError as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            sys.exit(MISSING_MARKER_EXIT)
    elif command == "exit-record" and len(sys.argv) == 5:
        import e00740_common as k740  # ty: ignore[unresolved-import]

        code = int(sys.argv[4])
        cause = (
            f"killed by signal {code - SIGNAL_EXIT}" if code >= SIGNAL_EXIT else "outside Python"
        )
        error = k740.ProcessExitError(f"the process exited with code {code} ({cause})")
        path = k740.write_failure_record(
            folder=experiment_root() / "logs", phase=sys.argv[2], arm=sys.argv[3], error=error
        )
        print(f"FAILED: {sys.argv[2]} exited with code {code}; record {path}", file=sys.stderr)
    else:
        print(
            "usage: e00749_common.py hashes | require MARKER SCRIPT | exit-record PHASE ARM CODE",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
