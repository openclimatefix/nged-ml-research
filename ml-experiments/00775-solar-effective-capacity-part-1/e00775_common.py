"""Paths, files, arms, rows, and run guards shared by the scripts of experiment 775.

Experiment 775 applies three capacity rules after the fact to stored solar forecasts and fits no
neural network. Every output goes to the experiment's own data folder (`DATA_DIR`), which
`E00775_DATA_DIR` redirects for a smoke test. Nothing here writes to an earlier experiment's folder.

Three guards apply to every script that writes a stored file:

- **Code-hash stamp.** `e00745_common.code_stamp`, `claim`, and `write_stamp` refuse to overwrite a
  stored file that another version of the code wrote.
- **Failure record.** `guarded_main` runs a script's `main`; on any exception it writes the
  message, the traceback, the command line, and the time to `failures/` and exits with
  `FAILURE_EXIT_CODE` (3), which differs from `BUDGET_EXIT_CODE` (8), from the review-marker
  refusal of `e00775_phases.sh` (5), and from `GPU_BUSY_EXIT_CODE` (4), the exit code of the
  launcher that refuses to start a job while the GPU is busy (this experiment's jobs run on the
  CPU, so the launcher here never returns it, but the failure code must still differ from it).
- **Imported attributes.** `e00745_common.require_attributes` raises at import if an attribute a
  script takes from another experiment's module does not exist.
"""

import json
import os
import secrets
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import e00666_common as common
import e00666_solar_fit as old_fit
import e00742_common as e742_paths  # ty: ignore[unresolved-import]
import e00745_common as e745_paths  # ty: ignore[unresolved-import]
from studies.sources import ML_EXPERIMENTS_DATA_DIR

e745_paths.require_attributes(
    required={
        common: ("QUANTILES", "LEVELS", "SOLAR_DIR", "OUTPUT_DIR", "MODEL_DIR", "FIT_DIR"),
        old_fit: ("REFITS", "REFIT_MONTHS", "MAX_LEAD_HOURS", "COLUMNS", "month_add"),
        e742_paths: ("model_dir", "fit_dir", "export_path", "DATA_DIR"),
        e745_paths: (
            "model_dir",
            "fit_dir",
            "export_path",
            "solar_inputs_dir",
            "require_attributes",
            "code_stamp",
            "claim",
            "write_stamp",
            "RefuseOverwriteError",
            "DATA_DIR",
            "SOLAR_SEEDS",
            "PMW_SEEDS",
        ),
    }
)

SLUG: Final[str] = "00775-solar-effective-capacity-part-1"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00775_DATA_DIR"])
    if "E00775_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
PARAMETERS_PATH: Final[Path] = DATA_DIR / "parameters.parquet"
PREDICT_DIR: Final[Path] = DATA_DIR / "predict"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
MARKER_DIR: Final[Path] = DATA_DIR / "review_markers"
"""One `<phase>.ok` file per phase that has passed its review; `e00775_phases.sh` checks them."""
TIME_LOG_PATH: Final[Path] = DATA_DIR / "time_log.csv"
JOB_LOG_PATH: Final[Path] = DATA_DIR / "job_log.csv"
"""One line per predict-only job: its device, start, end, and seconds."""
LABELS_PATH: Final[Path] = DATA_DIR / "private" / "labels.json"
"""The private map from `time_series_id` to the chart label; never committed."""
CONTROLS_PATH: Final[Path] = DATA_DIR / "controls.json"
"""The predict-only identity statistics, which `e00775_score.py` reads for verdict rule (a)."""

FAILURE_EXIT_CODE: Final[int] = 3
GPU_BUSY_EXIT_CODE: Final[int] = 4
"""The exit code of experiment 742's launcher when the GPU stays busy; unused here."""
MARKER_EXIT_CODE: Final[int] = 5
BUDGET_EXIT_CODE: Final[int] = 8
if len({FAILURE_EXIT_CODE, GPU_BUSY_EXIT_CODE, MARKER_EXIT_CODE, BUDGET_EXIT_CODE}) != 4:
    msg = "the exit codes must differ"
    raise AssertionError(msg)

WORKERS_DEFAULT: Final[int] = 5
"""Workers of the full run (`E775_WORKERS` in `e00775_phases.sh`); the ceiling is 8."""
CAP_PREDICT_GB: Final[int] = 14
"""The systemd scope cap of the predict phases; 12 GB for the other phases. Never above 14."""

CORE_HOURS_STOP: Final[float] = 20.0
"""The plan's stop line: after this many CPU-core-hours the worker asks the manager."""
CORE_HOURS_WARN: Final[float] = 15.0
"""At this many CPU-core-hours the worker sends the manager a message and carries on."""

REFITS: Final[tuple[datetime, ...]] = old_fit.REFITS[:3]
"""Refits 1 to 3; refit 4's origins start in August 2026 and no valid time of them is scored."""
HEADLINE_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
FIRST_ORIGIN: Final[datetime] = common.FIRST_ORIGIN
SMOKE_ORIGIN_FROM: Final[datetime] = datetime(2025, 9, 15, tzinfo=UTC)
SMOKE_ORIGIN_TO: Final[datetime] = datetime(2025, 9, 18, tzinfo=UTC)
"""The smoke test scores three 00 UTC runs before the backtest year (valid times to 2025-10-02)."""
SMOKE_IDENTITY_TO: Final[datetime] = datetime(2025, 11, 4, tzinfo=UTC)
"""The smoke test compares predicted quantiles of the first three backtest origins, no power."""
SMOKE_OBSERVED_END: Final[datetime] = datetime(2025, 11, 1, tzinfo=UTC)
"""The smoke test reads observed power from before this instant only."""
SMOKE_REFITS: Final[tuple[datetime, ...]] = (datetime(2025, 9, 1, tzinfo=UTC),)
"""The refit list the smoke scorer gives the climatology, so that its rows are before 2025-11."""

QUANTILES: Final[tuple[str, ...]] = common.QUANTILES
LEVELS: Final[tuple[float, ...]] = common.LEVELS
SIGMA_GRID: Final[tuple[float, ...]] = (0.02, 0.05, 0.10)
MARGIN_GRID: Final[tuple[float, ...]] = (1.02, 1.05, 1.10)
MARGIN_STEPS: Final[tuple[float, ...]] = tuple(round(1.0 + 0.005 * k, 3) for k in range(61))
"""The margin grid 1.000, 1.005, ..., 1.300 that arm A's rule searches."""
MARGIN_SHARE_MAX: Final[float] = 0.0005
"""Arm A's margin is the smallest on the grid with at most 0.05% of held-out half-hours above."""
QUADRATURE_NODES: Final[int] = 21
"""Gauss-Hermite nodes for the continuous part of arm C's CDF; the atom at the cap is exact."""
CLEAR_K: Final[float] = 0.75
CLOUDY_K: Final[float] = 0.4
MIN_CLEAR_FARM_DAYS: Final[int] = 60
BLOCK_DAYS: Final[int] = 14
FAMILY_SIZE: Final[int] = 9
LEVEL: Final[float] = 100.0 * (1.0 - 0.05 / FAMILY_SIZE)
"""The Bonferroni level of every interval, 99.444%."""
RESAMPLES: Final[int] = 40_000
MIN_BLOCKS: Final[int] = 8

FILE_NAMES: Final[tuple[str, ...]] = ("PM30", "C30", "IX", "666")
STORED_ONLY: Final[tuple[str, ...]] = ("666cal", "PMw10")
"""Files with no state files here: `666cal` (R and arm A) and `PMw10` (R only, descriptive)."""
GRID_FILES: Final[tuple[str, ...]] = ("PM30", "C30")
"""The files that carry arm A's descriptive margin grid, which costs no neural-network run."""
SIGMA_GRID_FILES: Final[tuple[str, ...]] = ("PM30",)
"""The only file that carries arm C's descriptive sigma grid, run on `SIGMA_GRID_SEEDS` only."""
SIGMA_GRID_SEED_COUNT: Final[int] = 10
SIGMA_GRID_SEEDS: Final[tuple[int, ...]] = tuple(sorted(e745_paths.SOLAR_SEEDS))[
    :SIGMA_GRID_SEED_COUNT
]
"""The 10 lowest seed ids of PM30, 100 to 109, on which the descriptive sigma grid runs."""
SIGMA_GRID_NOTE: Final[str] = f"on {SIGMA_GRID_SEED_COUNT} of {len(e745_paths.SOLAR_SEEDS)} seeds"
"""The label printed or plotted beside every sigma-grid row and its reference."""
SIGMA_GRID_REFERENCE: Final[str] = "R0s10"
"""R-po served from `SIGMA_GRID_SEEDS` only: the reference of every sigma-grid row."""
SIGMA_GRID_ARMS: Final[tuple[str, ...]] = tuple(f"C{s:.2f}" for s in SIGMA_GRID)
ARMS: Final[tuple[str, ...]] = ("A", "B", "C")


def arm_label(arm: str) -> str:
    """Return the arm's printed name; a sigma-grid arm and its reference carry the seed note."""
    if arm in SIGMA_GRID_ARMS or arm == SIGMA_GRID_REFERENCE:
        return f"{arm} ({SIGMA_GRID_NOTE})"
    return arm


ARM_TITLES: Final[dict[str, str]] = {
    "R": "R (stored forecast)",
    "R0": "R0 (predict-only control)",
    "A": "A (headroom margin)",
    "B": "B (raised clip)",
    "C": "C (capacity distribution)",
}
VARIANTS: Final[tuple[str, ...]] = ("Rpo", "B", "C", "Cg0.02", "Cg0.05", "Cg0.10")
"""The folders of per-seed tables under `predict/<file>/`."""


@dataclass(frozen=True)
class FileSpec:
    """One stored solar backtest file: its inputs, networks, fits, and served forecast."""

    name: str
    inputs: Path
    daylight: str
    seeds: tuple[int, ...]
    model_path: Callable[[datetime, int], Path]
    fit_dir: Path
    export: Path
    role: str


def _e745_model(*, arm: str, refit: datetime, seed: int) -> Path:
    return e745_paths.model_dir(arm=arm) / f"solar_PLP_{arm}_{refit:%Y-%m-%d}_seed{seed}.pt"


def _e742_model(*, refit: datetime, seed: int) -> Path:
    return e742_paths.model_dir(arm="IX") / f"solar_PLP_{refit:%Y-%m-%d}_seed{seed}.pt"


def _e666_model(*, refit: datetime, seed: int) -> Path:
    return common.MODEL_DIR / f"solar_PLP_{refit:%Y-%m-%d}_seed{seed}.pt"


FILES: Final[dict[str, FileSpec]] = {
    "PM30": FileSpec(
        name="PM30",
        inputs=e745_paths.solar_inputs_dir(inputs="PM"),
        daylight="daylight",
        seeds=e745_paths.SOLAR_SEEDS,
        model_path=lambda refit, seed: _e745_model(arm="PM30", refit=refit, seed=seed),
        fit_dir=e745_paths.fit_dir(arm="PM30"),
        export=e745_paths.export_path(arm="PM30"),
        role="headline",
    ),
    "C30": FileSpec(
        name="C30",
        inputs=e745_paths.solar_inputs_dir(inputs="C"),
        daylight="daylight",
        seeds=e745_paths.SOLAR_SEEDS,
        model_path=lambda refit, seed: _e745_model(arm="C30", refit=refit, seed=seed),
        fit_dir=e745_paths.fit_dir(arm="C30"),
        export=e745_paths.export_path(arm="C30"),
        role="interpolation contrast and replicate",
    ),
    "IX": FileSpec(
        name="IX",
        inputs=e745_paths.solar_inputs_dir(inputs="IX"),
        daylight="daylight",
        seeds=common.SEEDS,
        model_path=lambda refit, seed: _e742_model(refit=refit, seed=seed),
        fit_dir=e742_paths.fit_dir(arm="IX"),
        export=e742_paths.export_path(arm="IX"),
        role="descriptive",
    ),
    "666": FileSpec(
        name="666",
        inputs=common.SOLAR_DIR,
        daylight="daylight",
        seeds=common.SEEDS,
        model_path=lambda refit, seed: _e666_model(refit=refit, seed=seed),
        fit_dir=common.FIT_DIR / "solar",
        export=common.OUTPUT_DIR / "solar.parquet",
        role="descriptive; a candidate for the file the user read",
    ),
}
STORED_EXPORTS: Final[dict[str, Path]] = {
    "666cal": common.OUTPUT_DIR / "solar_calibrated.parquet",
    "PMw10": e745_paths.export_path(arm="PMw10"),
}
C_INPUTS_DIR: Final[Path] = e745_paths.solar_inputs_dir(inputs="C")
"""Experiment 745's arm C inputs, from which every file's forecast clear-sky index is read."""
PM_INPUTS_DIR: Final[Path] = e745_paths.solar_inputs_dir(inputs="PM")
"""Experiment 745's arm PM inputs, whose `daylight` column fixes the headline rows."""
CAPACITY_PATH: Final[Path] = common.OUTPUT_DIR / "series_capacity.parquet"
CAMS_PATH: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00218-metered-solar-farm-plant-fit" / "farm_rows_cams.parquet"
)
"""Experiment 618's source of the CAMS clear-sky index (the worker confirms it holds the rows)."""
PRINTED_CRPS: Final[dict[str, float]] = {"PM30": 3.1032, "C30": 3.1141}
PRINTED_ABOVE_Q99: Final[dict[str, float]] = {"PM30": 0.0135, "C30": 0.0133}
"""Experiment 745's printed daylight CRPS and share above q99 that R must reproduce."""

PHASES: Final[tuple[str, ...]] = (
    "parameters",
    "known_answer",
    "file_identity",
    "predict_rpo",
    "data_look",
    "predict_arms",
    "score",
    "charts",
)
"""The phases, in order; `e00775_phases.sh` runs each one only behind `<phase>.ok`."""


def block_label(*, origin_date: datetime) -> str:
    """Return the 14-day block label of an origin date, counted from the first origin."""
    days = (origin_date - FIRST_ORIGIN) // timedelta(days=BLOCK_DAYS)
    return f"{days}"


def farm_labels(*, time_series_ids: list[int]) -> dict[int, str]:
    """Return the private chart label of each solar farm, drawing the labels on first use.

    The labels "Solar farm A" to "Solar farm F" are a shuffle drawn once from the operating
    system's entropy, so no committed seed can recover them, and stored only under the private data
    folder.

    Args:
        time_series_ids: The six solar farms' series ids.

    Returns:
        A map from each series id to its label.

    Raises:
        ValueError: If the stored labels miss a farm.
    """
    if LABELS_PATH.exists():
        stored = {int(k): v for k, v in json.loads(LABELS_PATH.read_text()).items()}
        missing = set(time_series_ids) - set(stored)
        if missing:
            msg = f"{LABELS_PATH} has no label for {len(missing)} farms"
            raise ValueError(msg)
        return stored
    letters = [f"Solar farm {c}" for c in "ABCDEF"[: len(time_series_ids)]]
    secrets.SystemRandom().shuffle(letters)
    labels = dict(zip(sorted(time_series_ids), letters, strict=True))
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = LABELS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps({str(k): v for k, v in labels.items()}))
    tmp.rename(LABELS_PATH)
    return labels


def served_dir(*, file: str) -> Path:
    """Return the folder of one file's served forecasts, one parquet per arm."""
    return DATA_DIR / "served" / file


def variant_dir(*, file: str, variant: str) -> Path:
    """Return the folder of one file's per-seed tables of one variant."""
    return PREDICT_DIR / file / variant


def table_path(*, file: str, variant: str, refit: datetime, seed: int) -> Path:
    """Return the per-seed table of one variant, refit, and seed, in the stored fit layout."""
    return variant_dir(file=file, variant=variant) / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"


def require_marker(*, phase: str) -> None:
    """Exit with `MARKER_EXIT_CODE` unless the phase's review marker exists.

    A script run outside `e00775_phases.sh` refuses its phase in the same way as the phases script,
    so a stage never runs past its review.

    Args:
        phase: The phase name from `PHASES`.
    """
    if not (MARKER_DIR / f"{phase}.ok").exists():
        print(
            f"no review marker {MARKER_DIR / f'{phase}.ok'}; the phase does not start",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(MARKER_EXIT_CODE)


def guarded_main(main: Callable[[], None]) -> None:
    """Run `main`; on an exception write a failure record and exit with `FAILURE_EXIT_CODE`."""
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:  # noqa: BLE001 - every failure gets a record
        folder = DATA_DIR / "failures"
        folder.mkdir(parents=True, exist_ok=True)
        now = datetime.now(tz=UTC)
        record = {
            "script": Path(sys.argv[0]).name,
            "argv": sys.argv,
            "time": f"{now}",
            "exception": repr(error),
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        path = folder / f"{Path(sys.argv[0]).stem}_{now:%Y%m%dT%H%M%S}.json"
        path.write_text(json.dumps(record, indent=2))
        print(f"FAILED: {error!r}; record in {path}", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(FAILURE_EXIT_CODE)
