"""Paths, arms, levels, constants, and run guards of experiment 807.

Experiment 807 asks whether the calibrator of experiment 806 (a small neural network that rescales
the
quantile offsets of arm A2 of experiment 795 and keeps A2's median) brings the 5% to 95% band of the
solar forecast close to 90% coverage, without a worse continuous ranked probability score (CRPS), if
its loss includes a coverage term, and whether ENS total cloud cover as an extra input helps. Every
output goes to this experiment's own data folder (`DATA_DIR`), which `E00807_DATA_DIR` redirects
for a
smoke test. Nothing here writes to the data folder of experiment 795, 796, or 806.

- **Levels.** Calibrator arms and the 13-level A2 are fitted and scored at the 13 delivery levels.
  Experiment 795's stored tables (E0, A2, A2S) hold 11 levels, which share 7 levels with the 13.
- **Clip.** Every output is clipped to `[0, CLIP_FACTOR * new_mw]` (primary). Sensitivities clip at
  `new_mw` (experiment 806's clip) and at the stored effective capacity.
- **Environment.** No process sets `E00795_DATA_DIR`, `E00795_SMOKE`, `E00796_DATA_DIR`,
  `E00792_DATA_DIR`, or `E00792_SMOKE`; `assert_environment` refuses to run otherwise.
- **Exit codes.** A failure exits with 3, a missing review marker with 5, a stop line with 8. Exit
  code 75 belongs to the launcher's GPU guard (no phase here uses a GPU), and so differs from all
  three.
"""

import csv
import hashlib
import json
import os
import resource
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final, Literal

import e00666_common as common
import e00795_common as p795
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SMOKE: Final[bool] = "E00807_DATA_DIR" in os.environ
REAL_RUN: Final[bool] = os.environ.get("E00807_REAL_RUN") == "1"
"""True when the real data folder may be written (the phase script sets `E00807_REAL_RUN=1`)."""
SLUG: Final[str] = "00807-solar-calibrator-coverage-loss"
REAL_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
DATA_DIR: Final[Path] = Path(os.environ["E00807_DATA_DIR"]) if SMOKE else REAL_DIR
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REPO_DIR: Final[Path] = CODE_DIR.parents[1]
DOC_DIR: Final[Path] = REPO_DIR / "docs" / "ml-experiments" / SLUG
A2_DIR: Final[Path] = DATA_DIR / "a2_levels"
FIT_DIR: Final[Path] = DATA_DIR / "fits"
SEED_DIR: Final[Path] = DATA_DIR / "seed_tables"
LOSS_DIR: Final[Path] = DATA_DIR / "losses"
MODEL_DIR: Final[Path] = DATA_DIR / "models"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
REVIEW_DIR: Final[Path] = REAL_DIR / "review"
"""Review markers always live in the real folder, also in a smoke test."""
TIME_LOG_PATH: Final[Path] = DATA_DIR / "time_log.csv"
CHECKS_PATH: Final[Path] = DATA_DIR / "checks.json"
FINGERPRINT_PATH: Final[Path] = DATA_DIR / "earlier_experiment_fingerprints.json"
SELECTED_FORM_PATH: Final[Path] = DATA_DIR / "selected_form.json"
TC_PATH: Final[Path] = SCORE_DIR / "tc_months.json"
SLUG_796: Final[str] = "00796-solar-a2-band-recalibration"
SLUG_806: Final[str] = "00806-solar-a2-calibration-network"
DIR_806: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG_806
EXTRA_DIR: Final[Path] = DIR_806 / "a2_refits"
"""Experiment 806's data folder of the 10 extra A2 refits, read only."""
EXTRA_FIT_DIR: Final[Path] = EXTRA_DIR / "fits"
EXTRA_MODEL_DIR: Final[Path] = EXTRA_DIR / "models"
MODEL_DIR_795: Final[Path] = p795.REAL_DIR / "models"
EARLIER_FOLDERS: Final[tuple[Path, Path, Path]] = (
    p795.REAL_DIR,
    ML_EXPERIMENTS_DATA_DIR / SLUG_796,
    DIR_806,
)
"""The data folders of experiments 795, 796, and 806, hashed before the first phase and after the
last."""

FAILURE_EXIT_CODE: Final[int] = 3
REVIEW_EXIT_CODE: Final[int] = 5
BUDGET_EXIT_CODE: Final[int] = 8
GPU_GUARD_EXIT_CODE: Final[int] = 75
"""The launcher's code for a busy GPU; no phase of this experiment uses a GPU."""
GPU_HOURS_STOP: Final[float] = 0.0
CPU_HOURS_WARN: Final[float] = 4.0
CPU_HOURS_STOP: Final[float] = 5.0
"""The plan's warn and stop lines in CPU-process-hours."""
assert len({FAILURE_EXIT_CODE, REVIEW_EXIT_CODE, BUDGET_EXIT_CODE, GPU_GUARD_EXIT_CODE}) == 4

RNG_SEED: Final[int] = 807
RESAMPLES: Final[int] = 2_000 if SMOKE else 20_000
CANDIDATE_LEVEL: Final[float] = 99.4
"""Bonferroni across 4 candidates and 2 contrasts per candidate: 100 * (1 - 0.05 / 8)."""
CLOUD_LEVEL: Final[float] = 99.4
DESCRIPTIVE_LEVEL: Final[float] = 95.0
MARGIN_SHARE: Final[float] = 0.007
"""The CRPS margin: 0.7% of C-med's CRPS over the same block (0.05 points at 7.10)."""
SELECTION_CRPS_MARGIN_POINTS: Final[float] = 0.05
INSIDE90_RANGE: Final[tuple[float, float]] = (85.0, 95.0)
INSIDE90_TIGHT: Final[tuple[float, float]] = (87.0, 93.0)
ABOVE99_MAX: Final[float] = 2.5
EQUALITY_TOLERANCE: Final[float] = 1e-9
KNOWN_ANSWER_TOLERANCE: Final[float] = 0.001
A2S_REBUILD_TOLERANCE: Final[float] = 5e-4
"""A2S rebuilt from the re-predicted A2 matches the stored A2S to this share of `new_mw`."""
A2_STORED_TOLERANCE: Final[float] = 1e-4
"""A row of the A2 re-prediction at the 11 stored levels is 'off' if a level differs from the stored
table by more than this share of `new_mw`."""
A2_STORED_MAX_GAP: Final[float] = 1e-3
"""No row of one farm and refit may differ from the stored table by more than this share."""
A2_STORED_MAX_OFF_SHARE: Final[float] = 1e-4
"""A farm may have at most max(`A2_STORED_MIN_OFF_ROWS`, this share of its rows) rows off."""
A2_STORED_MIN_OFF_ROWS: Final[int] = 2
"""The floor on the number of off rows allowed (a small farm has under 10,000 rows)."""
STEP_P99_RATIO_MAX: Final[float] = 1.5
STEP_EDGE_RATIO_MAX: Final[float] = 1.5
STEP_MIN_WIDTH_POINTS: Final[float] = 0.5
MIN_CLOUD_RUN_DAYS: Final[int] = 100

SEEDS_795: Final[tuple[int, ...]] = p795.SEEDS
REFITS_795: Final[tuple[datetime, ...]] = p795.REFITS
EXTRA_REFITS: Final[tuple[datetime, ...]] = tuple(
    datetime(2024 + (9 + k) // 12, (9 + k) % 12 + 1, 1, tzinfo=UTC) for k in range(10)
)
"""The ten extra A2 refits of experiment 806, 2024-10-01 to 2025-07-01."""
ALL_REFITS: Final[tuple[datetime, ...]] = (*EXTRA_REFITS, *REFITS_795)
"""The 26 A2 refits, 2024-10-01 to 2026-11-01."""
FOLD_MONTHS: Final[tuple[date, ...]] = p795.ORIGIN_MONTHS
"""The 15 scored origin months, 2025-09 to 2026-11, one calibrator fold each."""
Y_MONTHS: Final[tuple[date, ...]] = p795.Y_MONTHS
D_MONTHS: Final[tuple[date, ...]] = p795.D_MONTHS
K_MONTHS: Final[tuple[date, ...]] = p795.K_MONTHS
Y10_MONTHS: Final[tuple[date, ...]] = tuple(m for m in Y_MONTHS if m not in D_MONTHS)
Z_MONTHS: Final[tuple[date, ...]] = FOLD_MONTHS[:6]
"""The selection block Z: origin months 2025-09 to 2026-02."""
YZ_MONTHS: Final[tuple[date, ...]] = tuple(m for m in Y_MONTHS if m not in Z_MONTHS)
"""Y minus Z: the 8 months that V-cov's verdict reads."""
CLIP_FOLDS: Final[tuple[date, ...]] = (date(2025, 9, 1), date(2026, 5, 1))
BLOCKS: Final[dict[str, tuple[date, ...]]] = {
    "Y": Y_MONTHS,
    "Y10": Y10_MONTHS,
    "D": D_MONTHS,
    "K": K_MONTHS,
    "YZ": YZ_MONTHS,
    "Z": Z_MONTHS,
}
SEASONS: Final[dict[str, tuple[int, ...]]] = {
    "winter": (12, 1, 2),
    "spring": (3, 4, 5),
    "summer": (6, 7, 8),
    "autumn": (9, 10, 11),
}
STOP_WINDOW_DAYS: Final[int] = 61
REFIT_GAP_DAYS: Final[int] = 1
MAX_LEAD_HOURS: Final[float] = 348.0
MIN_ELEVATION_DEG: Final[float] = 0.0
"""Rows with the sun above this apparent elevation (strictly) form R0, the primary row set."""
R5_ELEVATION_DEG: Final[float] = 5.0
"""R5, experiment 806's row set, holds the R0 rows with the sun at least this high."""
V_CLEAN_MIN_ELEVATION_DEG: Final[float] = 5.0
"""V-clean drops exact-zero rows only where the sun is at least this high."""
ELEVATION_BANDS: Final[tuple[tuple[float, float], ...]] = (
    (0.0, 5.0),
    (5.0, 15.0),
    (15.0, 30.0),
    (30.0, 91.0),
)
BAND_LABELS: Final[tuple[str, ...]] = ("0-5", "5-15", "15-30", ">30")
MAX_MISSING_R0_SHARE: Final[float] = 0.001
"""A stored reference table may lack at most this share of R0's rows (Step 1 check)."""

LEVELS: Final[tuple[float, ...]] = (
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
"""The 13 delivery levels."""
STORED_LEVELS: Final[tuple[float, ...]] = common.LEVELS
"""Experiment 795's 11 stored levels."""


def level_name(*, level: float) -> str:
    """Return the column name of a quantile level, for example `q05` for 0.05."""
    return f"q{round(level * 100):02d}"


QUANTILES: Final[tuple[str, ...]] = tuple(level_name(level=v) for v in LEVELS)
STORED_QUANTILES: Final[tuple[str, ...]] = common.QUANTILES
SHARED_LEVELS: Final[tuple[float, ...]] = tuple(v for v in LEVELS if v in STORED_LEVELS)
"""The 7 levels that the delivery levels and the stored levels share."""
SHARED_QUANTILES: Final[tuple[str, ...]] = tuple(level_name(level=v) for v in SHARED_LEVELS)
UNION_LEVELS: Final[tuple[float, ...]] = tuple(sorted({*LEVELS, *STORED_LEVELS}))
"""The 17 levels that the A2 prediction pass computes."""
MEDIAN_INDEX: Final[int] = LEVELS.index(0.50)
OFFSET_POSITIONS: Final[tuple[int, ...]] = tuple(i for i in range(len(LEVELS)) if i != MEDIAN_INDEX)
Q05_INDEX: Final[int] = LEVELS.index(0.05)
Q95_INDEX: Final[int] = LEVELS.index(0.95)
N_SCALED: Final[int] = len(LEVELS) - 1
assert len(LEVELS) == 13
assert len(SHARED_LEVELS) == 7
assert MEDIAN_INDEX == 6
assert len(STORED_LEVELS) == 11
SPREAD_COLUMNS: Final[tuple[str, ...]] = ("ghi_sd", "temp_sd", "wind_sd", "pl_sd")
CLOUD_COLUMNS: Final[tuple[str, ...]] = ("tcc_mean", "tcc_sd", "has_tcc")
KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]

CLIP_FACTOR: Final[float] = 1.025
"""The primary upper clip, in units of `new_mw`."""
type ClipName = Literal["prod", "nm", "cap"]
CLIPS: Final[tuple[ClipName, ...]] = ("prod", "nm", "cap")
CLIP_LABEL: Final[dict[str, str]] = {
    "prod": "1.025 times new_mw",
    "nm": "1.0 times new_mw",
    "cap": "stored effective capacity",
}

type FormName = Literal["F0", "F1a", "F1b", "F2", "F3", "F4"]
FORMS: Final[tuple[str, ...]] = ("F1a", "F1b", "F2", "F3", "F4")
LAMBDA: Final[dict[str, float]] = {"F1a": 10.0, "F1b": 30.0, "F3": 10.0, "F4": 10.0}
INTERVAL_WEIGHT: Final[dict[str, float]] = {"F2": 1.0, "F3": 1.0}
TAU: Final[float] = 0.01
TARGET_COVERAGE: Final[float] = 0.90
RECENT_HALF_LIFE_DAYS: Final[float] = 120.0
CALIBRATOR_SEED_BASE: Final[int] = 8070
SEED_COMPARE: Final[int] = 3
SELECTION_SEEDS: Final[int] = 3
DECIDING_SEEDS: Final[int] = 5


@dataclass(frozen=True)
class ArmSpec:
    """One calibrator arm.

    Attributes:
        name: The arm's key.
        form: The loss form (`F0` is C-med's pinball loss, `selected` reads `selected_form.json`).
        use_month: True when the two day-of-year inputs are read.
        recent: True when training rows are weighted by their recency.
        drop_zero: True when exact-zero daylight rows leave the training and stopping rows.
        cloud: `none`, `real` (the three cloud inputs), or `perm` (the permuted placebo).
        seeds: The number of seeds.
        months: The folds, or None for all 15.
        clip: `prod` (1.025 times new_mw) or `nm` (1.0 times new_mw, the diagnostic arm).
    """

    name: str
    form: str
    use_month: bool = True
    recent: bool = False
    drop_zero: bool = False
    cloud: Literal["none", "real", "perm"] = "none"
    seeds: int = DECIDING_SEEDS
    months: tuple[date, ...] | None = None
    clip: Literal["prod", "nm"] = "prod"


ARMS: Final[dict[str, ArmSpec]] = {
    "Cmed": ArmSpec("Cmed", form="F0"),
    "Vcov": ArmSpec("Vcov", form="selected"),
    "Vrecent": ArmSpec("Vrecent", form="F0", recent=True),
    "Vclean": ArmSpec("Vclean", form="F0", drop_zero=True),
    "Vtcc": ArmSpec("Vtcc", form="F0", cloud="real"),
    "VtccP": ArmSpec("VtccP", form="F0", cloud="perm"),
    "VcovTcc": ArmSpec("VcovTcc", form="selected", cloud="real"),
    "VcovTccP": ArmSpec("VcovTccP", form="selected", cloud="perm"),
    "VcovNM": ArmSpec("VcovNM", form="selected", use_month=False, seeds=SEED_COMPARE),
    "Cmed806clip": ArmSpec("Cmed806clip", form="F0", months=CLIP_FOLDS, clip="nm"),
    **{
        f"Sel{f}": ArmSpec(f"Sel{f}", form=f, seeds=SELECTION_SEEDS, months=Z_MONTHS) for f in FORMS
    },
}
SELECTION_ARMS: Final[tuple[str, ...]] = tuple(f"Sel{f}" for f in FORMS)
DECIDING_FITTED: Final[tuple[str, ...]] = (
    "Vcov",
    "Vrecent",
    "Vclean",
    "Vtcc",
    "VtccP",
    "VcovTcc",
    "VcovTccP",
)
CANDIDATES: Final[tuple[str, ...]] = ("Vcov", "Vrecent", "Vclean", "Vtrail")
CLOUD_PAIRS: Final[dict[str, str]] = {"Vtcc": "VtccP", "VcovTcc": "VcovTccP"}
"""Each real-cloud arm and its permuted-cloud placebo."""
DISPLAY: Final[dict[str, str]] = {
    "Cmed": "C-med",
    "Vcov": "V-cov",
    "Vcov3": "V-cov (3 seeds)",
    "Vrecent": "V-recent",
    "Vclean": "V-clean",
    "Vtrail": "V-trail",
    "Vtcc": "V-tcc",
    "VtccP": "V-tcc-perm",
    "VcovTcc": "V-cov-tcc",
    "VcovTccP": "V-cov-tcc-perm",
    "VcovNM": "V-cov-nm",
    "Cmed806clip": "C-med-806clip",
}
PLANNED_FITS: Final[dict[str, int]] = {
    "selection": len(FORMS) * len(Z_MONTHS) * SELECTION_SEEDS,
    "deciding": len(DECIDING_FITTED) * len(FOLD_MONTHS) * DECIDING_SEEDS,
    "Cmed": len(FOLD_MONTHS) * DECIDING_SEEDS,
    "VcovNM": len(FOLD_MONTHS) * SEED_COMPARE,
    "Cmed806clip": len(CLIP_FOLDS) * DECIDING_SEEDS,
}
assert sum(PLANNED_FITS.values()) == 745


def seed_path(*, arm: str, month: date, index: int) -> Path:
    """Return one seed's quantile table of one fold."""
    return SEED_DIR / arm / f"refit={month:%Y-%m-01}_seed={index}.parquet"


def arm_path(*, arm: str, month: date) -> Path:
    """Return the seed-averaged quantile table of one fold."""
    return FIT_DIR / arm / f"refit={month:%Y-%m-01}.parquet"


def a2_stored_levels_path(*, refit: datetime) -> Path:
    """Return the 11-level A2 table (stored levels, ceiling `new_mw`) of one refit's own month."""
    return A2_DIR / "stored_levels" / f"refit={refit:%Y-%m-%d}.parquet"


def a2_path(*, refit: datetime) -> Path:
    """Return the 13-level A2 table of one refit's own month."""
    return A2_DIR / f"refit={refit:%Y-%m-%d}.parquet"


def arm_months(*, spec: ArmSpec) -> tuple[date, ...]:
    """Return the folds an arm is fitted for."""
    return spec.months if spec.months is not None else FOLD_MONTHS


def selected_form() -> str:
    """Return the loss form chosen on block Z, from `selected_form.json`.

    Returns:
        The name of the selected loss form.

    Raises:
        FileNotFoundError: If the selection has not been run and committed.
    """
    return json.loads(SELECTED_FORM_PATH.read_text())["form"]


def form_of(*, spec: ArmSpec) -> str:
    """Return the loss form an arm trains with."""
    return selected_form() if spec.form == "selected" else spec.form


FIT_FILES: Final[tuple[str, ...]] = (
    "e00807_common.py",
    "e00807_rows.py",
    "e00807_calibrator.py",
    "e00807_fit.py",
)
"""The scripts whose bytes decide what a fit table holds."""
A2_FILES: Final[tuple[str, ...]] = ("e00807_common.py", "e00807_a2_predict.py")


def code_fingerprint(*, files: tuple[str, ...]) -> str:
    """Return the SHA-256 of the named scripts, so a table made by older code is never reused."""
    digest = hashlib.sha256()
    for name in files:
        digest.update(name.encode())
        digest.update((CODE_DIR / name).read_bytes())
    return digest.hexdigest()


def stamp_path(*, table: Path) -> Path:
    """Return the stamp file beside a table."""
    return table.with_suffix(".stamp.json")


def table_is_current(*, table: Path, files: tuple[str, ...] = FIT_FILES, extra: str = "") -> bool:
    """Return True when `table` exists with a stamp that matches the current scripts and `extra`."""
    stamp = stamp_path(table=table)
    if not table.exists() or not stamp.exists():
        return False
    recorded = json.loads(stamp.read_text())
    return (
        recorded.get("fit_fingerprint") == code_fingerprint(files=files)
        and recorded.get("extra", "") == extra
    )


def write_stamp(*, table: Path, files: tuple[str, ...] = FIT_FILES, extra: str = "") -> None:
    """Write the stamp beside `table`."""
    stamp_path(table=table).write_text(
        json.dumps(
            {
                "fit_fingerprint": code_fingerprint(files=files),
                "extra": extra,
                "written_utc": f"{datetime.now(tz=UTC)}",
            }
        )
    )


def assert_environment() -> None:
    """Refuse to run when an environment variable could redirect an earlier experiment's folder.

    Raises:
        RuntimeError: If any of `E00795_DATA_DIR`, `E00795_SMOKE`, `E00796_DATA_DIR`,
            `E00792_DATA_DIR`, or `E00792_SMOKE` is set.
    """
    bad = [
        name
        for name in (
            "E00795_DATA_DIR",
            "E00795_SMOKE",
            "E00796_DATA_DIR",
            "E00792_DATA_DIR",
            "E00792_SMOKE",
        )
        if name in os.environ
    ]
    if bad:
        msg = f"{', '.join(bad)} must be unset in every process of experiment 807"
        raise RuntimeError(msg)


def folder_fingerprint(*, folder: Path) -> str:
    """Return the SHA-256 over the relative names and the contents of every file under `folder`."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(folder)).encode())
        with path.open("rb") as handle:
            while chunk := handle.read(1 << 24):
                digest.update(chunk)
    return digest.hexdigest()


def month_start(*, month: date) -> datetime:
    """Return midnight UTC on the first day of `month`."""
    return datetime(month.year, month.month, 1, tzinfo=UTC)


def clip_upper(*, name: str, new_mw: float, cap_mw: float) -> float:
    """Return the upper clip of one clip name in MW, for one row."""
    if name == "prod":
        return CLIP_FACTOR * new_mw
    if name == "nm":
        return new_mw
    return cap_mw


def assert_may_write() -> None:
    """Refuse a write to the real data folder unless `E00807_REAL_RUN=1` or a scratch folder is set.

    Raises:
        RuntimeError: If neither `E00807_DATA_DIR` nor `E00807_REAL_RUN=1` is set.
    """
    if not SMOKE and not REAL_RUN:
        msg = "set E00807_DATA_DIR (a scratch folder), or E00807_REAL_RUN=1 for a real run"
        raise RuntimeError(msg)


def a2_known_answer_path(*, refit: datetime) -> Path:
    """Return the file holding one refit's A2 known-answer record (one file per refit)."""
    return A2_DIR / "known_answer" / f"refit={refit:%Y-%m-%d}.json"


def guarded_main(main: Callable[[], None]) -> None:
    """Run `main`; on an exception write a failure record and exit with `FAILURE_EXIT_CODE`."""
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:  # noqa: BLE001 - every failure gets a record
        if not SMOKE and not REAL_RUN:
            print(f"FAILED (no record written, no scratch folder set): {error!r}", file=sys.stderr)
            traceback.print_exc()
            sys.exit(FAILURE_EXIT_CODE)
        folder = DATA_DIR / "failures"
        folder.mkdir(parents=True, exist_ok=True)
        now = datetime.now(tz=UTC)
        record = {
            "script": Path(sys.argv[0]).name,
            "argv": sys.argv,
            "time": f"{now}",
            "exception": repr(error),
            "traceback": traceback.format_exc(),
        }
        path = folder / f"{Path(sys.argv[0]).stem}_{now:%Y%m%dT%H%M%S}.json"
        path.write_text(json.dumps(record, indent=2))
        print(f"FAILED: {error!r}; record in {path}", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(FAILURE_EXIT_CODE)


COUNTED_JOBS: Final[tuple[str, ...]] = ("fit ", "build rows", "a2 predict")
"""The time-log jobs that count towards the CPU stop line."""


def cpu_seconds_logged() -> float:
    """Return the seconds of every fit, row build, and A2 prediction in the time log."""
    if not TIME_LOG_PATH.exists():
        return 0.0
    with TIME_LOG_PATH.open() as handle:
        rows = list(csv.DictReader(handle))
    return sum(
        float(r["seconds"])
        for r in rows
        if r["job"].startswith(COUNTED_JOBS) and r["status"] == "ok"
    )


def log_time(*, job: str, start: float, end: float, status: str = "ok") -> None:
    """Append one line to the time log: job, device, start and end (UTC), seconds, peak memory."""
    assert_may_write()
    TIME_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new = not TIME_LOG_PATH.exists()
    with TIME_LOG_PATH.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(
                ["job", "device", "start_utc", "end_utc", "seconds", "status", "peak_rss_mib"]
            )

        def stamp(t: float) -> str:
            return datetime.fromtimestamp(t, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

        peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
        writer.writerow(
            [job, "CPU", stamp(start), stamp(end), round(end - start, 1), status, peak_mib]
        )


def write_atomic(
    *, frame: pl.DataFrame, path: Path, files: tuple[str, ...] = FIT_FILES, extra: str = ""
) -> None:
    """Write a Parquet file through a temporary name, then stamp it."""
    assert_may_write()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp)
    tmp.rename(path)
    write_stamp(table=path, files=files, extra=extra)


def write_json_atomic(*, payload: object, path: Path) -> None:
    """Write a JSON file through a temporary name."""
    assert_may_write()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.rename(path)
