"""Experiment 755: constants and helpers shared by the capacity scripts (CPU only).

The capacity scripts estimate the solar capacity behind the grid supply points of series 28 (D1)
and series 27 (D6) by three methods: a surrogate probe, a convex fit, and PV_Live's register. Every
choice that a result could tune is a constant here, and the guard tests assert that none of them
reads a valid time on or after `SELECTION_END`.

**Privacy.** The four metered farms appear only by their anonymous labels, and only in files under
`CAPACITY_DIR`, which is private. `assert_publishable` refuses a frame that holds a farm column.

Run scripts with `PYTHONPATH` set to the folders of experiments 753, 740, 669, 574, 510, 616, 474,
269, 129, and 405 as needed.
"""

import json
import math
import os
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Literal, cast

import numpy as np
import polars as pl
from scipy.stats import norm
from studies.sources import ML_EXPERIMENTS_DATA_DIR, STUDIES_DATA_DIR

NAME: Final[str] = "00755-gsp-pv-capacity-three-methods-and-s-cap-test"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
"""The experiment's private data folder."""
INPUTS_DIR: Final[Path] = DATA_DIR / "inputs"
OUTPUT_DIR: Final[Path] = Path(os.environ["E755_ROOT"]) if os.environ.get("E755_ROOT") else DATA_DIR
"""The folder that holds `capacity/` and `logs/`: `E755_ROOT` when set (the smoke runs set it under
`.claude/scratch/e755_smoke`), else the experiment's data folder. Inputs and review markers always
live under `DATA_DIR`."""
CAPACITY_DIR: Final[Path] = OUTPUT_DIR / "capacity"
"""Private per-farm recovery tables and per-fit results. Nothing here is published."""
REVIEWS_DIR: Final[Path] = DATA_DIR / "reviews"
LOGS_DIR: Final[Path] = OUTPUT_DIR / "logs"
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
DOCS_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "ml-experiments" / NAME
"""The folder that holds the published page and its charts."""
E753_NAME: Final[str] = "00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column"
E753_DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E753_NAME
E751_CAMS15_PATH: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00751-gsp-ens-only-against-era5-cams-pretraining"
    / "cams15"
    / "cams_fifteen_minute_d1_d6_2026-07_to_2026-11.parquet"
)
"""Experiment 751's 15-minute CAMS file for D1 and D6, from 2026-07-01 00:15 UTC."""
CAMS15_MAIN_PATH: Final[Path] = (
    STUDIES_DATA_DIR
    / "downloads"
    / "reanalysis"
    / "CAMS"
    / "fifteen_minute"
    / "cams_fifteen_minute.parquet"
)
"""The main 15-minute CAMS file, 2019-09-01 00:15 to 2026-07-01 00:00 UTC (end-labelled)."""
PVLIVE_PATH: Final[Path] = (
    STUDIES_DATA_DIR / "downloads" / "market" / "pv_live_gsp" / "pv_live_gsp.parquet"
)
ERA5_PATH: Final[Path] = (
    STUDIES_DATA_DIR / "per_study" / "stage1_pilot" / "demand" / "inputs" / "era5_features.parquet"
)
"""The half-hourly ERA5 demand-point file (temperature and shortwave per series), read only. The
rows of experiment 564's `raw_pretrain` come from this file, and it covers every valid time to
2026-07-31 23:00, where `raw_pretrain`'s lead-0 rows cover only one origin per day."""
FRAME_PATH: Final[Path] = INPUTS_DIR / "gsp_frame.parquet"
VALIDATION_PATH: Final[Path] = INPUTS_DIR / "validation.json"
SOURCES_PATH: Final[Path] = INPUTS_DIR / "sources.json"
PATHS_PATH: Final[Path] = INPUTS_DIR / "paths.parquet"

MarkerType = Literal[
    "plan_review",
    "code_review",
    "smoke_review",
    "paths_frozen",
    "second_review",
    "results_review",
]
MARKERS: Final[tuple[MarkerType, ...]] = (
    "plan_review",
    "code_review",
    "smoke_review",
    "paths_frozen",
    "second_review",
    "results_review",
)
"""The review gates, in order. `paths_frozen.ok` is written by `e00755_paths.py`."""

SERIES: Final[tuple[int, ...]] = (28, 27)
SITE_OF_SERIES: Final[dict[int, str]] = {28: "D1", 27: "D6"}
PVLIVE_GSP_OF_SERIES: Final[dict[int, int]] = {28: 24, 27: 298}
PVLIVE_NAME_OF_GSP: Final[dict[int, str]] = {24: "BICF_1", 298: "WALP_B"}
EFFECTIVE_CAPACITY_MW: Final[dict[int, float]] = {28: 170.949, 27: 384.262}
"""The series' effective capacities in MW, asserted against the series table when the readings
load."""
PVLIVE_CAPACITY_COLUMN: Final[str] = "capacity_mwp"
"""PV_Live's own normalising capacity, the denominator of its `generation_percent_of_capacity`
and of experiment 753's load factor. `installed_capacity_mwp` is on average 5% higher at both
points, and it is the register total that PV_Live does not use to scale its generation."""

SELECTION_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
"""Valid times before this instant are the selection months. No tuned constant reads a later one."""
CAMS_START: Final[datetime] = datetime(2019, 9, 1, tzinfo=UTC)
ERA5_END: Final[datetime] = datetime(2026, 8, 1, tzinfo=UTC)
"""The ERA5 file ends at 2026-07-31 23:00, so a window ending after this instant is held flat."""

SEASON_YEARS: Final[tuple[int, ...]] = tuple(range(2019, 2026))
"""Season-year `y` runs from 1 September of `y` to 31 August of `y + 1` (experiment 405)."""
KNOT_LAG_DAYS: Final[int] = 7
"""A knot's trailing window ends this many days before the knot (48 hours for PV_Live)."""
PVLIVE_LAG: Final[timedelta] = timedelta(hours=48)
WINDOW_DAYS: Final[int] = 365
FIRST_KNOT: Final[datetime] = datetime(2020, 10, 1, tzinfo=UTC)
"""The first month start whose trailing 365-day window lies wholly inside the CAMS record."""
LAST_KNOT: Final[datetime] = datetime(2026, 10, 1, tzinfo=UTC)
FLAT_AFTER_KNOT: Final[datetime] = datetime(2026, 9, 1, tzinfo=UTC)
"""From this knot on, the ERA5 record is too short for a 7-day lag, so the path holds flat."""
QUARTERLY_STEP_MONTHS: Final[int] = 3
CADENCE_BUDGET_HOURS: Final[float] = 3.0
"""The probe falls back to quarterly knots if the smoke-measured time exceeds this on 8 workers."""
WORKERS: Final[int] = 8

TILT_DEG: Final[float] = 35.0
ALBEDO: Final[float] = 0.2
DC_AC_FLEET: Final[float] = 1.15
"""The generic fleet plant of experiment 269: 1.15 MW DC per MW AC, south-facing, 35 degrees."""
SOFTMIN_TAU: Final[float] = 0.05
NO_CLIP: Final[float] = math.inf
KNEE_GRID: Final[tuple[float, ...]] = (
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    1.00,
    NO_CLIP,
)
"""The AC:DC knee grid in plane-of-array load-factor units, with `NO_CLIP` last."""
KNEE_UNIDENTIFIED_DROP: Final[float] = 0.01
"""The knee is not identified if the profile's drop is under this share of the residual sum of
squares."""
KNEE_INTERVAL: Final[tuple[float, float]] = (0.1, 0.9)
INTERVAL: Final[tuple[float, float]] = (0.1, 0.9)
"""The nominal 80% interval of every capacity estimate."""

FARMS: Final[tuple[str, ...]] = ("A", "B", "C", "F")
"""The four metered farms, by anonymous label (experiment 621 used the same four). Farms D and E
have daylight gaps. Never published, and the page says only "four metered farms"."""
INJECTION_MW: Final[tuple[float, ...]] = (20.0, 40.0)
INJECTION_WINDOWS: Final[tuple[int, ...]] = (2023, 2024)
"""Season-years 2023/24 and 2024/25. Both end before `SELECTION_END`."""
N_PLACEBO_CONVEX: Final[int] = 20
N_PLACEBO_PROBE: Final[int] = 3
N_BOOTSTRAP: Final[int] = 200
PROFILE_HALF_WINDOW_DAYS: Final[int] = 7
GATE_FARM_SPREAD_MAX: Final[float] = 2.0
GATE_PLACEBO_P95_MAX: Final[float] = 0.40
GATE_PLACEBO_P95_PRIMARY: Final[float] = 0.20
"""The limit experiment 474 used at Primaries, which the page states beside the 0.40 line."""
RECOVERY_BAND: Final[tuple[float, float]] = (0.40, 1.60)
"""The median recovery band of the agreement table. It no longer gates entry into S-cap, because a
constant divisor cancels in the ratio."""
DC_AC_CENTRE: Final[float] = 1.25
DC_AC_RANGE: Final[tuple[float, float]] = (1.1, 1.5)
"""PV_Live's AC capacity assumption: its DC capacity divided by this ratio (experiment 474)."""
FAMILY_ALPHA: Final[float] = 0.05

SURROGATE_HIDDEN: Final[tuple[int, int]] = (64, 64)
SURROGATE_SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
SURROGATE_HOLDOUT: Final[float] = 0.10
SURROGATE_EPOCHS: Final[int] = 40
SURROGATE_PATIENCE: Final[int] = 5
SURROGATE_BATCH: Final[int] = 1024
SURROGATE_LEARNING_RATE: Final[float] = 2e-3
SURROGATE_THREADS: Final[int] = 1
PROBE_MONTHS: Final[tuple[int, ...]] = (4, 5, 6, 7, 8, 9)
PROBE_WEEKDAY: Final[int] = 1
"""Tuesday, as `datetime.weekday` numbers it."""
DONOR_WINDOW_DAYS: Final[int] = 21
PROBE_MIN_ELEVATION_DEG: Final[float] = 10.0
BOOTSTRAP_SEED: Final[int] = 755
CONVEX_RIDGE: Final[float] = 0.1
TEMPERATURE_KNOTS_C: Final[tuple[float, ...]] = (8.0, 14.0, 20.0)
"""Hinge knots of the smooth temperature terms."""
DAYLIGHT_CLEAR_SKY_W_M2: Final[float] = 20.0

PUBLISHED_FORBIDDEN_COLUMNS: Final[frozenset[str]] = frozenset(
    {"farm", "farm_label", "farm_id", "farm_site", "farm_size", "farm_mw", "farm_distance_band"}
)
"""Column names that no published frame may hold."""


class GateError(RuntimeError):
    """A review marker is missing, or a published frame holds a forbidden column."""


def z_for(*, n_contrasts: int) -> float:
    """Return the two-sided Bonferroni z of a family of `n_contrasts` at `FAMILY_ALPHA`.

    Args:
        n_contrasts: The number of contrasts that enter S-cap.

    Returns:
        The standard normal quantile, 2.394 for 3 contrasts.
    """
    return float(norm.ppf(1.0 - FAMILY_ALPHA / (2.0 * n_contrasts)))


def season_year_of(*, moment: datetime) -> int:
    """Return the season-year that holds the instant (September starts a season-year)."""
    return moment.year if moment.month >= 9 else moment.year - 1


def season_year_window(*, season_year: int) -> tuple[datetime, datetime]:
    """Return the `(start, end)` of a season-year, with the end cut at `SELECTION_END`.

    Rows with `start < time <= end` belong to the window, because stamps are end-labelled.
    """
    start = datetime(season_year, 9, 1, tzinfo=UTC)
    end = datetime(season_year + 1, 9, 1, tzinfo=UTC)
    return start, min(end, SELECTION_END)


def month_start(*, moment: datetime) -> datetime:
    """Return the first instant of the moment's UTC calendar month."""
    return datetime(moment.year, moment.month, 1, tzinfo=UTC)


def add_months(*, moment: datetime, months: int) -> datetime:
    """Return `moment` (a month start) moved by a whole number of months."""
    index = moment.year * 12 + (moment.month - 1) + months
    return datetime(index // 12, index % 12 + 1, 1, tzinfo=UTC)


def knot_times(*, quarterly: bool = False) -> list[datetime]:
    """Return the knots from `FIRST_KNOT` to `LAST_KNOT`, monthly or quarterly."""
    step = QUARTERLY_STEP_MONTHS if quarterly else 1
    out = []
    knot = FIRST_KNOT
    while knot <= LAST_KNOT:
        out.append(knot)
        knot = add_months(moment=knot, months=step)
    return out


def window_end_of_knot(*, knot: datetime) -> datetime:
    """Return the end of a knot's data window: the knot minus `KNOT_LAG_DAYS`."""
    return knot - timedelta(days=KNOT_LAG_DAYS)


def window_of_knot(*, knot: datetime) -> tuple[datetime, datetime]:
    """Return the trailing 365-day window `(start, end)` of a knot."""
    end = window_end_of_knot(knot=knot)
    return end - timedelta(days=WINDOW_DAYS), end


def cadence_is_quarterly(*, seconds_per_fit: float, n_fits: int) -> bool:
    """Return whether the probe falls back to quarterly knots (section 1.3 of the plan).

    The rule is applied to the smoke run's measured time, before any estimate is read: the fits'
    total wall time on `WORKERS` workers must not exceed `CADENCE_BUDGET_HOURS`.
    """
    return seconds_per_fit * n_fits / WORKERS / 3600.0 > CADENCE_BUDGET_HOURS


def marker_path(*, marker: MarkerType) -> Path:
    """Return the file that holds a review marker."""
    return REVIEWS_DIR / f"{marker}.ok"


def require_marker(*, marker: MarkerType) -> None:
    """Refuse to continue unless the marker file exists.

    Args:
        marker: The review marker whose file must exist.

    Raises:
        GateError: If the marker is missing.
    """
    if not marker_path(marker=marker).exists():
        msg = f"review marker {marker_path(marker=marker)} is missing; this phase waits"
        raise GateError(msg)


def write_text_atomic(*, target: Path, text: str) -> None:
    """Write `text` to a temporary file beside `target`, then replace `target` with it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(target)


def write_parquet_atomic(*, frame: pl.DataFrame, target: Path) -> None:
    """Write `frame` to a temporary file beside `target`, then replace `target` with it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    frame.write_parquet(temporary)
    temporary.replace(target)


def write_paths_frozen(*, entering: Sequence[str], z: float, paths_hash: str) -> Path:
    """Write `paths_frozen.ok` with the entering paths, the z, and the hash of `paths.parquet`."""
    target = marker_path(marker="paths_frozen")
    write_text_atomic(
        target=target,
        text=json.dumps({"entering": list(entering), "z": z, "paths_sha256": paths_hash}, indent=1),
    )
    return target


def log_phase(*, arm: str, phase: str, device: str, start: datetime, end: datetime) -> None:
    """Append one line to `logs/phase_times.tsv`: arm, phase, device, start, and end."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    target = LOGS_DIR / "phase_times.tsv"
    line = f"{arm}\t{phase}\t{device}\t{start.isoformat()}\t{end.isoformat()}"
    with target.open("a") as handle:
        handle.write(line + "\n")


def assert_publishable(*, frame: pl.DataFrame, what: str) -> None:
    """Refuse a frame that holds a farm column, because it would be published.

    Args:
        frame: The frame about to be written to `docs/` or drawn.
        what: The artefact's name, for the message.

    Raises:
        GateError: If the frame has a column named in `PUBLISHED_FORBIDDEN_COLUMNS`.
    """
    bad = sorted(set(frame.columns) & PUBLISHED_FORBIDDEN_COLUMNS)
    if bad:
        msg = f"{what} holds the forbidden column(s) {bad}; scalar pooled recoveries only"
        raise GateError(msg)


def to_us(*, moment: datetime) -> int:
    """Return an aware datetime as microseconds since the epoch."""
    return int(moment.timestamp() * 1_000_000)


def np_us(*, moment: datetime) -> np.datetime64:
    """Return an aware datetime as a `datetime64[us]`."""
    return np.datetime64(to_us(moment=moment), "us")


def from_np_us(*, value: np.datetime64) -> datetime:
    """Return a `datetime64` (naive UTC) as an aware UTC `datetime`."""
    microseconds = int(value.astype("datetime64[us]").astype(np.int64))
    return datetime.fromtimestamp(microseconds / 1_000_000, UTC)


def latest(*, series: pl.Series) -> datetime:
    """Return the largest value of a datetime series (Polars types `max` as a broad union)."""
    return cast(datetime, series.max())


def earliest(*, series: pl.Series) -> datetime:
    """Return the smallest value of a datetime series."""
    return cast(datetime, series.min())


def as_float(*, value: object) -> float:
    """Return a Polars scalar (typed as a broad union) as a float."""
    return float(cast(float, value))


def single_thread_environment() -> None:
    """Pin every BLAS library to one thread; call before `numpy` does heavy work in a worker."""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
