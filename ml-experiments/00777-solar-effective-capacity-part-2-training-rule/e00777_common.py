"""Paths, arms, seeds, refits, capacity inputs, review gates, and run guards of experiment 777.

Experiment 777 retrains solar neural network PLP with six capacity rules (arms R2, TA, C, D, E,
and F) and builds four forecasts from the fitted neural networks without a fit (PA, PB, PD, and
PE). Every output goes to this experiment's own data folder (`DATA_DIR`), which `E00777_DATA_DIR`
redirects for the smoke test. The files of experiments 618, 666, 742, 745, and 775 are read only;
nothing here writes into their folders.

The guards that every script of this experiment uses:

- **Review markers.** `require_marker` exits with `MARKER_EXIT_CODE` (5) unless
  `review_markers/<phase>.ok` lists every script of this folder (and any data file the phase
  needs, such as the frozen tolerances) with its SHA-256 now, so a script edited after its review
  refuses to run until the marker is rewritten.
- **Claimed outputs.** Every table a later phase reads is written only through `claim_outputs` and
  `stamp_outputs`, so a rerun with other code or inputs refuses to overwrite it.
- **Failure record.** `guarded_main` writes the message, the traceback, the command line, and the
  time to `failures/` and exits with `FAILURE_EXIT_CODE` (3). The code differs from
  `GPU_BUSY_EXIT_CODE` (4), the code of the launcher that refuses to start a GPU phase while the
  GPU is busy, from the review-marker refusal (5), from the stop line (8), and from the load wait
  (9).
- **Imported attributes.** `e00745_common.require_attributes` raises at import if an attribute a
  script takes from another experiment's module does not exist.
- **The shared GPU ledger.** `gpu_fit` records each fit's GPU-process-seconds in `gpu_ledger.csv`
  under a file lock, and `check_gpu_stop_line` sums every process's finished fits and the elapsed
  time of fits still running before each new fit, so two concurrent fit processes share one stop
  line of 15.0 GPU-process-hours and one warning at 11.0.
"""

import contextlib
import fcntl
import hashlib
import json
import os
import sys
import time
import traceback
from collections.abc import Callable, Generator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Literal

import e00666_common as common
import e00666_solar_fit as old_fit
import e00745_common as e745_paths
import numpy as np
import polars as pl
from studies.power import scan_power
from studies.sources import ML_EXPERIMENTS_DATA_DIR, REANALYSIS_DOWNLOADS_DIR

e745_paths.require_attributes(
    required={
        common: ("QUANTILES", "LEVELS", "capacity_before", "CAPACITY_DAYS", "CAPACITY_QUANTILE"),
        old_fit: (
            "REFITS",
            "REFIT_MONTHS",
            "REFIT_GAP_DAYS",
            "VALIDATION_DAYS",
            "MAX_LEAD_HOURS",
            "COLUMNS",
            "EPOCHS",
            "month_add",
        ),
        e745_paths: (
            "require_attributes",
            "code_stamp",
            "claim",
            "write_stamp",
            "stamp_path",
            "RefuseOverwriteError",
        ),
    }
)

SLUG: Final[str] = "00777-solar-effective-capacity-part-2-training-rule"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00777_DATA_DIR"])
    if "E00777_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
"""This experiment's data folder; `E00777_DATA_DIR` points it at `.claude/scratch/777-smoke`."""
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
IS_SMOKE: Final[bool] = "E00777_DATA_DIR" in os.environ

E745_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00745-ens-interpolation-fast-path-for-shipping-models"
)
PM_INPUTS_DIR: Final[Path] = E745_DIR / "solar_inputs" / "PM"
"""Experiment 745's arm PM inputs (production's smooth ENS interpolation), read only."""
PM30_FIT_DIR: Final[Path] = E745_DIR / "fits" / "PM30"
"""Experiment 745's stored PM30 per-seed tables, the reproduction control of R2, read only."""
E775_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00775-solar-effective-capacity-part-1"
E775_PARAMETERS_PATH: Final[Path] = E775_DIR / "parameters.parquet"
"""Part 1's margins m_r and starting spreads sigma_f,r, read only."""
E775_BASE_ROWS_PATH: Final[Path] = E775_DIR / "scores" / "base_rows.parquet"
E775_FARM_DAYS_PATH: Final[Path] = E775_DIR / "scores" / "farm_days.parquet"
E775_LABELS_PATH: Final[Path] = E775_DIR / "private" / "labels.json"
"""Part 1's private map from `time_series_id` to the chart label "Solar farm A" to "F"."""
E618_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00618-solar-effective-capacity-sunny-rows-and-known-answer-test"
)
E618_FARM_ROWS_PATH: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00218-metered-solar-farm-plant-fit" / "farm_rows_cams.parquet"
)
"""Experiment 618's rows; its `site` labels are `studies.pv_dataset.pv_sites`'s private labels."""
CAMS_PATH: Final[Path] = (
    REANALYSIS_DOWNLOADS_DIR / "CAMS" / "fifteen_minute" / "cams_fifteen_minute.parquet"
)
"""Experiment 744's validated 15-minute CAMS file (2019-09-01 to 2026-06-30), read only."""

FIT_ROOT: Final[Path] = DATA_DIR / "fits"
MODEL_ROOT: Final[Path] = DATA_DIR / "models"
CAPACITY_DIR: Final[Path] = DATA_DIR / "capacity"
IDENTIFIABILITY_DIR: Final[Path] = DATA_DIR / "identifiability"
CHECKS_DIR: Final[Path] = DATA_DIR / "checks"
MARKER_DIR: Final[Path] = DATA_DIR / "review_markers"
GPU_LEDGER_PATH: Final[Path] = DATA_DIR / "gpu_ledger.csv"
"""One line per finished (or failed) fit: process, arm, refit, seed, device, times, and rows."""
GPU_RUNNING_DIR: Final[Path] = DATA_DIR / "gpu_running"
"""One JSON file per fit still running, which `ledger_hours` counts up to the present."""
GPU_LOCK_PATH: Final[Path] = DATA_DIR / "gpu_ledger.lock"
GPU_WARNED_PATH: Final[Path] = DATA_DIR / "gpu_warned.flag"

FAILURE_EXIT_CODE: Final[int] = 3
GPU_BUSY_EXIT_CODE: Final[int] = 4
"""The exit code of `e00777_phases.sh` when the GPU stays busy; a failure never returns it."""
MARKER_EXIT_CODE: Final[int] = 5
GPU_QUERY_EXIT_CODE: Final[int] = 6
REPRODUCTION_STOP_EXIT_CODE: Final[int] = 7
"""R2 misses PM30's daylight CRPS by more than the frozen stop threshold; the run stops."""
BUDGET_EXIT_CODE: Final[int] = 8
LOAD_EXIT_CODE: Final[int] = 9
if (
    len(
        {
            FAILURE_EXIT_CODE,
            GPU_BUSY_EXIT_CODE,
            MARKER_EXIT_CODE,
            GPU_QUERY_EXIT_CODE,
            BUDGET_EXIT_CODE,
            LOAD_EXIT_CODE,
        }
    )
    != 6
):
    msg = "the exit codes must differ"
    raise AssertionError(msg)

GPU_HOURS_STOP: Final[float] = 15.0
"""The manager's pre-approved stop line in GPU-process-hours, summed over every fit process."""
GPU_HOURS_WARN: Final[float] = 11.0
"""At this many GPU-process-hours the worker messages the manager and the fits carry on."""
GPU_MEMORY_CAP_GB: Final[float] = 12.0

type FittedArmType = Literal["R2", "TA", "C", "D", "E", "F"]
type NoFitArmType = Literal["PA", "PB", "PD", "PE"]
type ArmType = Literal["R2", "TA", "C", "D", "E", "F", "PA", "PB", "PD", "PE"]
FITTED_ARMS: Final[tuple[FittedArmType, ...]] = ("R2", "TA", "C", "D", "E", "F")
MARGIN_ARMS: Final[tuple[FittedArmType, ...]] = ("R2", "TA")
"""Arms that call experiment 742's unedited training loop through experiment 745's path."""
CAPACITY_ARMS: Final[tuple[FittedArmType, ...]] = ("C", "D", "E", "F")
"""Arms that train through this experiment's copy of the loop with a capacity parameter."""
QUADRATURE_ARMS: Final[tuple[FittedArmType, ...]] = ("C", "D", "F")
"""Arms whose loss integrates the capacity scale out by Gauss-Hermite quadrature."""
LEARNED_LOCATION_ARMS: Final[tuple[FittedArmType, ...]] = ("D", "E")
LEARNED_SPREAD_ARMS: Final[tuple[FittedArmType, ...]] = ("C", "D")
NO_FIT_PARENT: Final[dict[NoFitArmType, FittedArmType]] = {
    "PA": "R2",
    "PB": "R2",
    "PD": "D",
    "PE": "E",
}

SEEDS_30: Final[tuple[int, ...]] = tuple(range(100, 130))
SEEDS_20: Final[tuple[int, ...]] = tuple(range(100, 120))
ARM_SEEDS: Final[dict[FittedArmType, tuple[int, ...]]] = {
    "R2": SEEDS_30,
    "TA": SEEDS_30,
    "C": SEEDS_20,
    "D": SEEDS_20,
    "E": SEEDS_20,
    "F": SEEDS_20,
}
"""The planned seeds; the stop-line rule may cut R2 and TA to 100 to 119 before launch."""

REFITS: Final[tuple[datetime, ...]] = old_fit.REFITS[:3]
"""Refits 1 to 3; no valid time of refit 4's origins is scored."""
SMOKE_REFIT: Final[datetime] = datetime(2025, 9, 1, tzinfo=UTC)
SMOKE_INIT_FROM: Final[datetime] = datetime(2025, 5, 1, tzinfo=UTC)
SMOKE_INIT_TO: Final[datetime] = datetime(2025, 9, 30, tzinfo=UTC)
SMOKE_MARGIN: Final[float] = 1.025
"""The smoke refit has no row in part 1's parameters, so the smoke test uses this margin."""
SMOKE_SPREAD_REFIT: Final[datetime] = REFITS[0]
"""The smoke test takes each farm's starting spread from part 1's refit of 2025-11-01."""
MARGIN_EXPECTED: Final[float] = 1.025
"""Part 1's margin at every refit, asserted from part 1's `parameters.parquet`."""
HEADLINE_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
FIRST_ORIGIN: Final[datetime] = datetime(2025, 11, 1, tzinfo=UTC)

LOCATION_BOUND: Final[float] = 0.1
"""Arms D and E: lambda_f = 0.1 tanh(raw), so the per-farm scale stays within about +-10%."""
LOCATION_PRIOR_SD: Final[float] = 0.05
LOCATION_BOUND_FLAG: Final[float] = 0.005
"""The report flags a lambda_f within this distance of the bound."""
NOT_CONVERGED: Final[float] = 0.01
"""A capacity parameter whose stored-epoch and epoch-20 values differ by more is "not converged"."""
FALLBACK_SPREAD: Final[float] = 1e-6
"""Arm F's spread at a farm or origin that takes the fallback (location 0)."""

QUANTILES: Final[tuple[str, ...]] = common.QUANTILES
LEVELS: Final[tuple[float, ...]] = common.LEVELS

PHASES: Final[tuple[str, ...]] = (
    "tolerances",
    "saturation",
    "smoke",
    "known_answer",
    "identifiability",
    "fit_R2_TA",
    "estimates",
    "fit_F_E",
    "fit_D_C",
    "reproduce",
    "predict_pb",
    "export",
    "score",
    "charts",
    "deliverable",
)
"""The phases in run order; each one starts only behind `review_markers/<phase>.ok`."""


def fit_dir(*, arm: str) -> Path:
    """Return the folder of an arm's per-refit, per-seed quantile tables and loss histories."""
    return FIT_ROOT / arm


def model_dir(*, arm: str) -> Path:
    """Return the folder of an arm's neural-network state files."""
    return MODEL_ROOT / arm


def table_path(*, arm: str, refit: datetime, seed: int) -> Path:
    """Return the per-seed table of one arm, refit, and seed, in experiment 745's fit layout."""
    return fit_dir(arm=arm) / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"


def state_path(*, arm: str, refit: datetime, seed: int) -> Path:
    """Return the state file of one arm's neural network at one refit and seed."""
    return model_dir(arm=arm) / f"solar_PLP_{arm}_{refit:%Y-%m-%d}_seed{seed}.pt"


def parse_day(text: str | None) -> datetime | None:
    """Return a UTC midnight from an ISO date, or None."""
    return None if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)


def quarter_end(*, refit: datetime) -> datetime:
    """Return the exclusive end of the origins a refit serves: three months after it."""
    return old_fit.month_add(start=refit, months=old_fit.REFIT_MONTHS)


def margins_of(*, refits: list[datetime]) -> dict[datetime, float]:
    """Return part 1's margin m_r at each refit, asserting that each is 1.025.

    The smoke refit has no row in part 1's table, so it takes `SMOKE_MARGIN`.

    Args:
        refits: The refit instants.

    Returns:
        A map from each refit to its margin.

    Raises:
        AssertionError: If part 1's margin differs from 1.025 at a refit, or a refit has no row.
    """
    table = pl.read_parquet(E775_PARAMETERS_PATH)
    margins: dict[datetime, float] = {}
    for refit in refits:
        if refit == SMOKE_REFIT:
            margins[refit] = SMOKE_MARGIN
            continue
        values = table.filter(pl.col("refit") == refit)["m"].unique().to_list()
        if len(values) != 1 or abs(float(values[0]) - MARGIN_EXPECTED) > 1e-12:
            msg = f"part 1's margin at {refit:%Y-%m-%d} is {values}, not {MARGIN_EXPECTED}"
            raise AssertionError(msg)
        margins[refit] = float(values[0])
    return margins


def starting_spreads(*, refit: datetime) -> dict[int, float]:
    """Return part 1's spread sigma_f,r of each farm, the starting spread of arms C and D.

    Args:
        refit: The refit; the smoke refit reads part 1's refit of 2025-11-01.

    Returns:
        A map from `time_series_id` to the spread in log units.

    Raises:
        ValueError: If part 1's table has no row for the refit.
    """
    source = SMOKE_SPREAD_REFIT if refit == SMOKE_REFIT else refit
    table = pl.read_parquet(E775_PARAMETERS_PATH).filter(pl.col("refit") == source)
    if table.height == 0:
        msg = f"part 1's parameters have no row for refit {source:%Y-%m-%d}"
        raise ValueError(msg)
    return {int(r["time_series_id"]): float(r["sigma"]) for r in table.iter_rows(named=True)}


@dataclass(frozen=True)
class FarmCapacity:
    """One farm's capacity at one refit: `capacity_before` in MW and its ratio to the stored one."""

    time_series_id: int
    site: str
    old_mw: float
    new_mw: float
    ratio: float
    latest_read: datetime


def capacity_table(*, refit: datetime, sites: pl.DataFrame) -> dict[str, FarmCapacity]:
    """Return `capacity_before` of each farm at `refit`, asserting it read no power from `refit`.

    The value is experiment 666's `capacity_before` (the 99.9th percentile of the farm's cleaned
    power over the 730 days before the refit), so the fits divide by exactly what experiment 745's
    PM30 fits divided by. The latest timestamp in the window is read separately, as part 1's
    `e00775_parameters` does, and asserted before the refit.

    Args:
        refit: The refit instant.
        sites: `pv_sites()` rows with `site`, `time_series_id`, and `effective_capacity_mw`.

    Returns:
        A map from the farm's private label to its capacity.

    Raises:
        AssertionError: If the window read power at or after the refit.
    """
    out: dict[str, FarmCapacity] = {}
    start = refit - timedelta(days=common.CAPACITY_DAYS)
    for row in sites.iter_rows(named=True):
        value = common.capacity_before(
            time_series_id=row["time_series_id"],
            refit=refit,
            old_mw=row["effective_capacity_mw"],
        )
        latest = (
            scan_power()
            .filter(
                (pl.col("time_series_id") == row["time_series_id"])
                & (pl.col("time") >= start)
                & (pl.col("time") < refit)
                & pl.col("power").is_not_null()
            )
            .select(pl.col("time").max())
            .collect()
            .item()
        )
        if latest is None or latest >= refit:
            msg = f"capacity_before at {refit:%Y-%m-%d} read power at {latest}"
            raise AssertionError(msg)
        out[row["site"]] = FarmCapacity(
            time_series_id=int(row["time_series_id"]),
            site=row["site"],
            old_mw=float(value["old_mw"]),
            new_mw=float(value["new_mw"]),
            ratio=float(value["ratio"]),
            latest_read=latest,
        )
    return out


FROZEN_TOLERANCES: Final[str] = "review_markers/frozen_tolerances.json"
"""The frozen tolerances, relative to the data folder; every fit outside the smoke needs them."""


def marker_refusal(*, marker: Path, data_files: tuple[str, ...] = ()) -> str | None:
    """Return why a review marker does not let its phase start, or None when it does.

    A marker passes only when it lists every `e00777_*.py` file of this folder, `e00777_phases.sh`,
    and each of `data_files` (paths relative to the data folder), each with the file's SHA-256 now.

    Args:
        marker: The marker file.
        data_files: Data files the phase's marker must also hash.

    Returns:
        The reason for the refusal, or None.
    """
    if not marker.exists():
        return f"no review marker {marker}"
    listed: dict[str, str] = {}
    for line in marker.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            listed[parts[1]] = parts[0]
    required = [p.name for p in sorted(CODE_DIR.glob("e00777_*.py"))]
    required += ["e00777_phases.sh", *data_files]
    missing = [name for name in required if name not in listed]
    if missing:
        return f"review marker {marker} does not list {missing}"
    for name, digest in listed.items():
        path = CODE_DIR / name if (CODE_DIR / name).exists() else DATA_DIR / name
        if not path.exists() or file_sha256(path) != digest:
            return f"review marker {marker} names {name} with a hash that differs from the file now"
    return None


def require_marker(*, phase: str, data_files: tuple[str, ...] = ()) -> None:
    """Exit with `MARKER_EXIT_CODE` unless the phase's review marker passes `marker_refusal`.

    A marker is `review_markers/<phase>.ok`, so an edit after the review stops the phase until a
    re-check writes a new marker. A smoke run (`E00777_DATA_DIR` set) reads the single marker
    `smoke.ok` for every phase.

    Args:
        phase: The phase name from `PHASES`.
        data_files: Data files (relative to the data folder) the marker must also hash.
    """
    marker = MARKER_DIR / f"{'smoke' if IS_SMOKE else phase}.ok"
    refusal = marker_refusal(marker=marker, data_files=data_files)
    if refusal is not None:
        print(f"{refusal}; the phase does not start", file=sys.stderr, flush=True)
        sys.exit(MARKER_EXIT_CODE)


def inputs_digest(*, files: list[Path]) -> str:
    """Return one SHA-256 over the names and contents of `files`, raising if one is missing."""
    digest = hashlib.sha256()
    for path in files:
        if not path.exists():
            msg = f"input {path} is missing"
            raise FileNotFoundError(msg)
        digest.update(f"{path.name}:{file_sha256(path)};".encode())
    return digest.hexdigest()


def claim_outputs(*, outputs: list[Path], stamp: str) -> bool:
    """Return True when every output must be written, False when every one exists with `stamp`.

    Args:
        outputs: The files the run writes.
        stamp: The stamp that identifies this run's configuration.

    Returns:
        True when every output must be written, False when every output exists with `stamp`.

    Raises:
        RefuseOverwriteError: When an output exists with another stamp or none, or only some
            outputs exist.
    """
    claims = [e745_paths.claim(path=path, stamp=stamp) for path in outputs]
    if any(claims) and not all(claims):
        msg = f"only some of {[p.name for p in outputs]} exist with this stamp; delete them by hand"
        raise e745_paths.RefuseOverwriteError(msg)
    return all(claims)


def stamp_outputs(
    *, outputs: list[Path], stamp: str, extra: dict[str, object] | None = None
) -> None:
    """Write each output's stamp, after the output itself; `extra` is recorded, never compared."""
    for path in outputs:
        e745_paths.write_stamp(path=path, stamp=stamp, extra=extra)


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
        path = folder / f"{Path(sys.argv[0]).stem}_{now:%Y%m%dT%H%M%S}_{os.getpid()}.json"
        path.write_text(json.dumps(record, indent=2))
        print(f"FAILED: {error!r}; record in {path}", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(FAILURE_EXIT_CODE)


LEDGER_HEADER: Final[str] = (
    "pid,arm,refit,seed,device,start_utc,end_utc,seconds,train_rows,epochs,target_rows,"
    "train_seconds,predict_seconds,status\n"
)


@contextlib.contextmanager
def _ledger_lock() -> Generator[None]:
    """Hold an exclusive lock on the ledger's lock file for the duration of the block."""
    GPU_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with GPU_LOCK_PATH.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _pid_alive(pid: int) -> bool:
    """Return True when a process with this id exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def ledger_hours(*, now: float | None = None) -> float:
    """Return the GPU-process-hours of every finished fit plus every fit still running.

    A running fit whose process no longer exists (killed without a record) counts as 0 s and is
    reported, because its true length is unknown.

    Args:
        now: The present as a Unix time; the clock when None.

    Returns:
        The GPU-process-hours so far.
    """
    now = time.time() if now is None else now
    finished = 0.0
    if GPU_LEDGER_PATH.exists():
        log = pl.read_csv(GPU_LEDGER_PATH)
        finished = float(log["seconds"].sum()) if log.height else 0.0
    running = 0.0
    if GPU_RUNNING_DIR.exists():
        for path in GPU_RUNNING_DIR.glob("*.json"):
            record = json.loads(path.read_text())
            if _pid_alive(int(record["pid"])):
                running += max(now - float(record["start"]), 0.0)
            else:
                print(f"ledger: {path.name} belongs to a dead process; counted as 0 s", flush=True)
    return (finished + running) / 3600.0


def check_gpu_stop_line() -> float:
    """Return the GPU-process-hours so far; exit with `BUDGET_EXIT_CODE` at the stop line.

    At `GPU_HOURS_WARN` the first process to cross it prints a line for the manager and writes a
    flag file, so the message is printed once.

    Returns:
        The GPU-process-hours so far.
    """
    with _ledger_lock():
        hours = ledger_hours()
        if hours >= GPU_HOURS_STOP:
            print(
                f"GPU STOP LINE: {hours:.2f} GPU-process-hours, at or over {GPU_HOURS_STOP}; this "
                "process stops before its next fit; ask the manager",
                flush=True,
            )
            sys.exit(BUDGET_EXIT_CODE)
        if hours >= GPU_HOURS_WARN and not GPU_WARNED_PATH.exists():
            GPU_WARNED_PATH.write_text(f"{datetime.now(tz=UTC)} {hours:.3f}\n")
            print(
                f"MESSAGE THE MANAGER: {hours:.2f} GPU-process-hours, past the warning line of "
                f"{GPU_HOURS_WARN}; the stop line is {GPU_HOURS_STOP}",
                flush=True,
            )
    return hours


@dataclass
class FitRecord:
    """What a fit adds to the ledger once it ends; the fit fills in the row counts."""

    train_rows: int = 0
    epochs: int = 0
    target_rows: int = 0
    train_seconds: float = 0.0
    predict_seconds: float = 0.0


@contextlib.contextmanager
def gpu_fit(*, arm: str, refit: datetime, seed: int, device: str) -> Generator[FitRecord]:
    """Record one fit in the shared ledger: running while the block runs, a line when it ends.

    A fit that raises is still recorded, with status `failed`, because it used GPU time.

    Args:
        arm: The arm (or check) name.
        refit: The refit.
        seed: The seed.
        device: The torch device the fit runs on.

    Yields:
        A record whose row counts and training seconds the fit fills in.
    """
    GPU_RUNNING_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()
    token = GPU_RUNNING_DIR / f"{os.getpid()}_{arm}_{refit:%Y%m%d}_{seed}.json"
    token.write_text(json.dumps({"pid": os.getpid(), "start": start, "arm": arm}))
    record = FitRecord()
    status = "failed"
    try:
        yield record
        status = "ok"
    finally:
        end = time.time()
        line = (
            f"{os.getpid()},{arm},{refit:%Y-%m-%d},{seed},{device},"
            f"{datetime.fromtimestamp(start, tz=UTC):%Y-%m-%dT%H:%M:%SZ},"
            f"{datetime.fromtimestamp(end, tz=UTC):%Y-%m-%dT%H:%M:%SZ},{end - start:.1f},"
            f"{record.train_rows},{record.epochs},{record.target_rows},"
            f"{record.train_seconds:.3f},{record.predict_seconds:.3f},{status}\n"
        )
        with _ledger_lock():
            if not GPU_LEDGER_PATH.exists():
                GPU_LEDGER_PATH.write_text(LEDGER_HEADER)
            descriptor = os.open(GPU_LEDGER_PATH, os.O_WRONLY | os.O_APPEND)
            try:
                os.write(descriptor, line.encode())
            finally:
                os.close(descriptor)
            token.unlink(missing_ok=True)


def file_sha256(path: Path) -> str:
    """Return the SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(*, path: Path, payload: object) -> None:
    """Write a JSON file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.rename(path)


def write_parquet(*, path: Path, frame: pl.DataFrame) -> None:
    """Write a parquet file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp, compression="zstd")
    tmp.rename(path)


def one_hot(*, index: np.ndarray, n: int) -> np.ndarray:
    """Return a float32 one-hot matrix (rows, n) from integer farm indices."""
    out = np.zeros((len(index), n), dtype=np.float32)
    out[np.arange(len(index)), index] = 1.0
    return out
