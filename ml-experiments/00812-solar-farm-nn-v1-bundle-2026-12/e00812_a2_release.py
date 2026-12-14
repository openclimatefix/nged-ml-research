# ruff: noqa: E402
r"""Fit and read out the release A2 solar networks of experiment 812.

Arm A2 is experiment 795's solar network: trained on analysis weather (15-minute CAMS irradiance
and ERA5), fed the 11 ENS ensemble-mean columns when it forecasts. This driver runs experiment 795's
unedited `train_and_forecast` and `forecast_table` and experiment 791's unedited `split_rows` and
`design` on experiment 808's extended tables. Experiment 795's `make_jobs`, `load_rows`, and
`log_time` are not used, because they point at 795's folders and at experiment 792's inputs, which
stop at the run of 2026-11-27. Every output goes under `e00812_common.A2_DIR` through
`e00812_common.safe_output`.

Modes (exactly one):

- `--gate` fits the refit of 2026-11-01 with seed 310 and compares its table with experiment 795's
  stored table of the same fit (refit gate: largest gap 1e-4 of `new_mw` on the keys both hold).
- `--release` fits the release refit of 2026-12-01 with the ten seeds 310 to 319. The refit month
  has no target rows, so `split_rows` is given one probe row per farm dated at the refit (it lands
  only in the target, which the driver discards), and the training function runs on the training
  rows that `split_rows` returns. The GPU table of each seed covers the four runs of 2026-11-27 to
  2026-11-30, whose weather is observed before the refit.
- `--levels` (CPU only) reads the saved networks at experiment 807's 13 delivery levels with
  experiment 807's `fractions_at_levels`. It runs the read-out gate (the networks of the refit gate,
  read at the 11 stored levels, against experiment 795's stored table by experiment 807's
  `judge_gaps`), the CPU-versus-GPU check of the release networks against the GPU tables that
  `--release` wrote, and writes the 13-level table of the four runs of 2026-11-27 to 2026-11-30.
  With `--december` (after `e00812_december_inputs.py`) it writes the 13-level table of the December
  runs instead.

A fit asserts that every training half-hour is before the cut-off (the refit minus one day, and
never after `CUTOFF`) and every training run before the refit. Each job appends a line to
`time_log.csv`. A failure writes a record with the exception message and traceback to the failure
folder and exits with code 3. The launcher's GPU guard (exit codes 75, 76, and 8) runs before the
fit starts.

    PYTHONPATH=<folders of experiments 666, 742, 745, 791, 792, 795, 808, and the pinned 807> \
        OMP_NUM_THREADS=1 taskset -c 20-23 .venv/bin/python \
        ml-experiments/00812-*/e00812_a2_release.py (--gate | --release | --levels [--december]) \
        [--refit 2026-12-01] [--seeds 310] [--sites A] [--epochs 1]
"""

import argparse
import csv
import importlib
import json
import os
import sys
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, Final, NamedTuple

if "--levels" in sys.argv:
    # The read-out runs on the CPU, so the GPU must be hidden before `torch` is first imported.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00742_solar_fit as e742
import e00745_common as p745
import e00745_fitting as fitting
import e00791_solar_fit as sf791
import e00795_common as p795
import e00795_solar_fit as sf795
import e00812_common as paths
import numpy as np
import polars as pl
import torch
from contracts.common import DELIVERY_QUANTILES as CONTRACT_DELIVERY_LEVELS
from studies.pv_dataset import pv_sites

REQUIRED: Final[dict[ModuleType, Iterable[str]]] = {
    common: ("QUANTILES", "LEVELS", "capacity_before"),
    network: ("DEVICE", "predict_quantiles", "MixtureHead"),
    old: ("MAX_LEAD_HOURS",),
    e742: ("fit_network_with_history",),
    p745: ("claim", "code_stamp", "write_stamp", "require_attributes", "RefuseOverwriteError"),
    fitting: ("check_gpu_memory", "files_digest", "peak_host_gb", "save_state", "write_fit"),
    sf791: ("design", "columns_of", "mixture_mean", "split_rows", "PREFIX"),
    p795: ("COLUMNS", "EPOCHS", "REFIT_GAP_DAYS", "fit_path"),
    sf795: ("train_and_forecast", "forecast_table"),
    paths: (
        "A2_DIR",
        "A2_SEEDS",
        "CUTOFF",
        "EXPERIMENT_DIRS",
        "FAILURE_DIR",
        "FAILURE_EXIT_CODE",
        "QUANTILE_CAP",
        "REFIT",
        "TIME_LOG_PATH",
        "DECEMBER_DIR",
        "safe_output",
    ),
}
"""The attributes this script takes from each imported module, checked at import and in tests."""
p745.require_attributes(required=REQUIRED)

REQUIRED_807: Final[tuple[str, ...]] = (
    "fractions_at_levels",
    "judge_gaps",
    "off_row_log",
    "mixture_offsets",
)
"""The attributes taken from experiment 807's `e00807_a2_predict`, which is imported lazily."""
MODULE_807: Final[str] = "e00807_a2_predict"

GATE_REFIT: Final[datetime] = datetime(2026, 11, 1, tzinfo=UTC)
GATE_SEEDS: Final[tuple[int, ...]] = (310,)
REFIT_GATE_MAX_GAP: Final[float] = 1e-4
"""The refit gate: no level of any shared key differs by more than this share of `new_mw`."""
RELEASE_TARGET_FROM: Final[datetime] = datetime(2026, 11, 27, tzinfo=UTC)
"""The release fit forecasts the runs from this date to the day before the refit."""
DAYLIGHT: Final[str] = "daylight"
SEED_COLUMN_PREFIX: Final[str] = sf791.PREFIX
KEYS: Final[tuple[str, ...]] = ("time_series_id", "init_time", "time")
STORED_LEVELS: Final[tuple[float, ...]] = common.LEVELS
STORED_QUANTILES: Final[tuple[str, ...]] = common.QUANTILES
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
"""The 13 delivery levels, as experiment 807 reads them."""
assert tuple(CONTRACT_DELIVERY_LEVELS) == DELIVERY_LEVELS, "levels differ from the contract"
DELIVERY_QUANTILES: Final[tuple[str, ...]] = tuple(
    f"q{round(v * 100):02d}" for v in DELIVERY_LEVELS
)
ENS_EXTENDED_DIR: Final[Path] = paths.EXPERIMENT_DIRS[808] / "ens_extended"
ANALYSIS_DIR: Final[Path] = paths.EXPERIMENT_DIRS[808] / "inputs" / "analysis_half_hours_795"
STORED_FIT_ROOT: Final[Path] = paths.EXPERIMENT_DIRS[795] / "fits"
FIT_ROOT: Final[Path] = paths.A2_DIR / "fits"
MODEL_DIR: Final[Path] = paths.A2_DIR / "models" / "A2"
LEVELS_DIR: Final[Path] = paths.A2_DIR / "levels"
GATE_DIR: Final[Path] = paths.A2_DIR / "gates"
FAMILY: Final[str] = "A2"
LOG_COLUMNS: Final[tuple[str, ...]] = ("job", "device", "start_utc", "end_utc", "seconds", "status")
PART_PRE_DECEMBER: Final[str] = "pre_december"
PART_DECEMBER: Final[str] = "december"


class MissingNetworkError(RuntimeError):
    """Raised when a saved A2 network is missing; the worker stops and asks the manager."""


class TableGaps(NamedTuple):
    """The gaps between two quantile tables on the keys both hold."""

    row_gaps: np.ndarray
    """Per row, the largest gap over the levels, as a share of `new_mw`."""
    farms: np.ndarray
    rows: int
    stored_missing: int
    """The number of rows of the reference table that the other table lacks."""
    new_mw_gap_mw: float
    mean_gap_share: float


def a2_predict() -> ModuleType:
    """Import experiment 807's A2 prediction module (CPU read-out helpers) and check its names.

    The module hides the GPU on import, so it is imported only by the `--levels` mode and the
    tests, never by a fit.

    Returns:
        The imported module.
    """
    module = importlib.import_module(MODULE_807)
    p745.require_attributes(required={module: REQUIRED_807})
    return module


def log_time(
    *,
    job: str,
    start: float,
    end: float,
    status: str = "ok",
    path: Path = paths.TIME_LOG_PATH,
) -> None:
    """Append one line to the time log: job, device, start and end in UTC, seconds, status.

    Args:
        job: The job name.
        start: The start, in seconds since the epoch.
        end: The end, in seconds since the epoch.
        status: `ok` or `failed`.
        path: The time log, which must lie inside this experiment's data folder.
    """
    path = paths.safe_output(path=path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    device = "GPU" if network.DEVICE.type == "cuda" else "CPU"
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(LOG_COLUMNS)
        writer.writerow(
            [
                job,
                device,
                datetime.fromtimestamp(start, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                datetime.fromtimestamp(end, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                f"{end - start:.1f}",
                status,
            ]
        )


def gpu_seconds_logged(*, path: Path = paths.TIME_LOG_PATH) -> float:
    """Return the seconds of every GPU row (any status) in the time log, 0.0 when it is absent."""
    if not path.exists():
        return 0.0
    with path.open(newline="") as handle:
        return sum(float(r["seconds"]) for r in csv.DictReader(handle) if r["device"] == "GPU")


def stop_at_gpu_line(*, job: str, path: Path = paths.TIME_LOG_PATH) -> None:
    """Exit with code 8 before a job that would start past the GPU stop line.

    Args:
        job: The job about to start, named in the message.
        path: The time log.

    Raises:
        SystemExit: With `CPU_STOP_EXIT_CODE` (8) when the log holds `GPU_HOURS_STOP` GPU
            process-hours or more.
    """
    logged = gpu_seconds_logged(path=path)
    if logged >= paths.GPU_HOURS_STOP * 3600.0:
        print(f"GPU stop line reached ({logged:.0f} s logged); refusing {job}", file=sys.stderr)
        raise SystemExit(paths.CPU_STOP_EXIT_CODE)


def write_failure_record(
    *, error: BaseException, script: str, folder: Path = paths.FAILURE_DIR
) -> Path:
    """Write a failure record with the exception message and traceback; return its path.

    Args:
        error: The exception.
        script: The name of the failing script.
        folder: The failure folder, which must lie inside this experiment's data folder.

    Returns:
        The path of the JSON record.
    """
    folder = paths.safe_output(path=folder)
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now(tz=UTC)
    record = {
        "script": script,
        "argv": sys.argv,
        "time": f"{now}",
        "exception": repr(error),
        "message": str(error),
        "traceback": "".join(traceback.format_exception(error)),
    }
    path = folder / f"{Path(script).stem}_{now:%Y%m%dT%H%M%S%f}.json"
    path.write_text(json.dumps(record, indent=2))
    return path


def guarded_main(*, main: Callable[[], None]) -> None:
    """Run `main`; on an exception write a failure record and exit with `FAILURE_EXIT_CODE`.

    A `SystemExit` (the budget stop, or the launcher's GPU guard with code 75) passes through
    unchanged.

    Args:
        main: The entry point.
    """
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:  # noqa: BLE001 - every failure gets a record
        record = write_failure_record(error=error, script=Path(sys.argv[0]).name)
        print(f"FAILED: {error!r}; record in {record}", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(paths.FAILURE_EXIT_CODE)


def load_frame(
    *, sites: Sequence[str], ens_dirs: Sequence[Path], analysis_dir: Path
) -> pl.DataFrame:
    """Return the farms' daylight rows with lead below 348 h, the ENS inputs, and analysis inputs.

    This is experiment 795's `load_rows` over experiment 808's tables: the same columns, the same
    filter, and the same join of the analysis weather on `time`. Several ENS folders are stacked.

    Args:
        sites: The farm identifiers to read.
        ens_dirs: The folders of one ENS input table per farm, stacked in order.
        analysis_dir: The folder of the analysis-weather tables to join on `time`.

    Returns:
        One row per farm, run, and half-hour, with the 11 ENS columns, the 11 analysis columns
        (null where the analysis table has no row), `actual`, `lead_hours`, and the keys.

    Raises:
        ValueError: If a row lacks an ENS input or a key repeats.
    """
    keep = pl.col(DAYLIGHT) & (pl.col("lead_hours") < old.MAX_LEAD_HOURS)
    selected = (
        "series",
        "time_series_id",
        "init_time",
        "time",
        "lead_hours",
        DAYLIGHT,
        "actual",
        *p795.COLUMNS,
    )
    pieces = []
    for site in sites:
        ens = pl.concat(
            [pl.read_parquet(folder / f"{site}.parquet").select(selected) for folder in ens_dirs]
        ).filter(keep)
        analysis = pl.read_parquet(analysis_dir / f"{site}.parquet").select(
            "time", **{f"{SEED_COLUMN_PREFIX}{c}": pl.col(c) for c in p795.COLUMNS}
        )
        pieces.append(ens.join(analysis, on="time", how="left", validate="m:1"))
    frame = pl.concat(pieces)
    missing = frame.select(pl.col(sf791.columns_of(source="ens")).null_count()).row(0)
    if any(missing):
        msg = f"daylight rows with missing ENS inputs: {missing}"
        raise ValueError(msg)
    if frame.select(pl.struct("series", "init_time", "time").is_duplicated().any()).item():
        msg = "a (series, init_time, time) key repeats across the input tables"
        raise ValueError(msg)
    return frame.sort("series", "init_time", "time")


def assert_training_window(*, train: pl.DataFrame, refit: datetime) -> None:
    """Assert that every training half-hour and run precedes the cut-off and the refit.

    Args:
        train: The training rows of `split_rows`, with `time` and `init_time`.
        refit: The refit date.

    Raises:
        ValueError: If `train` is empty or the refit is after the release refit.
        AssertionError: If a training half-hour is not before the refit minus one day (and
            `CUTOFF`), or a training run is not before the refit (and `REFIT`).
    """
    if train.height == 0:
        msg = "no training rows"
        raise ValueError(msg)
    if refit > paths.REFIT:
        msg = f"refit {refit} is after the release refit {paths.REFIT}"
        raise ValueError(msg)
    cutoff = min(refit - timedelta(days=p795.REFIT_GAP_DAYS), paths.CUTOFF)
    last_time = train.select(pl.col("time").max()).item()
    if not last_time < cutoff:
        msg = f"a training half-hour {last_time} is not before the cut-off {cutoff}"
        raise AssertionError(msg)
    last_init = train.select(pl.col("init_time").max()).item()
    if not last_init < min(refit, paths.REFIT):
        msg = f"a training run {last_init} is not before the refit {refit}"
        raise AssertionError(msg)


def release_split(
    *, frame: pl.DataFrame, sites: pl.DataFrame
) -> tuple[pl.DataFrame, dict[str, dict[str, float]], datetime]:
    """Return the release refit's training rows, capacities, and last training time.

    The refit month has no target rows, and `split_rows` raises on an empty target. One probe
    row per farm, copied from the farm's last row and dated at the refit, is added to the frame
    for the call. A probe row can only land in the target, because training needs a run before the
    refit, and the target is discarded.

    Args:
        frame: The farms' rows from `load_frame`, with no run on or after the refit.
        sites: The metadata table of the farms.

    Returns:
        The training rows, the capacity of each farm, and the last training time.

    Raises:
        AssertionError: If a run of the frame is on or after the refit, or the probe rows do not
            form the whole target.
    """
    if frame.filter(pl.col("init_time") >= paths.REFIT).height:
        msg = "the release frame holds a run on or after the refit"
        raise AssertionError(msg)
    probe = (
        frame.sort("series", "init_time", "time")
        .group_by("series", maintain_order=True)
        .last()
        .select(frame.columns)
        .with_columns(init_time=pl.lit(paths.REFIT).cast(frame.schema["init_time"]))
    )
    train, target, cap, last_train = sf791.split_rows(
        frame=pl.concat([frame, probe]), refit=paths.REFIT, sites=sites
    )
    if target.height != probe.height:
        msg = f"the target holds {target.height} rows, but only {probe.height} probe rows exist"
        raise AssertionError(msg)
    return train, cap, last_train


def release_target(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return the rows of the runs from `RELEASE_TARGET_FROM` to the day before the refit.

    Args:
        frame: The farms' rows from `load_frame`.

    Returns:
        The target rows of the release fit and of its CPU-versus-GPU check.

    Raises:
        ValueError: If there are no such rows.
    """
    target = frame.filter(
        (pl.col("init_time") >= RELEASE_TARGET_FROM) & (pl.col("init_time") < paths.REFIT)
    )
    if target.height == 0:
        msg = f"no rows of the runs of {RELEASE_TARGET_FROM:%Y-%m-%d} onward before the refit"
        raise ValueError(msg)
    return target


def state_path(*, refit: datetime, seed: int) -> Path:
    """Return the saved network of one A2 refit and seed."""
    return MODEL_DIR / f"solar_PLP_A2_{refit:%Y-%m-%d}_seed{seed}.pt"


def fit_table_path(*, refit: datetime, seed: int) -> Path:
    """Return the GPU quantile table of one refit and seed (its history sits beside it)."""
    return p795.fit_path(family=FAMILY, refit=refit, seed=seed, root=FIT_ROOT)


def stored_table_path(*, refit: datetime, seed: int) -> Path:
    """Return experiment 795's stored A2 table of one refit and seed (read only)."""
    return p795.fit_path(family=FAMILY, refit=refit, seed=seed, root=STORED_FIT_ROOT)


def levels_path(*, refit: datetime, part: str) -> Path:
    """Return the 13-level table of one refit; `part` is `pre_december` or `december`."""
    return LEVELS_DIR / f"refit={refit:%Y-%m-%d}_{part}.parquet"


def write_json(*, payload: dict[str, Any], path: Path) -> None:
    """Write a JSON file atomically inside this experiment's data folder."""
    path = paths.safe_output(path=path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.rename(path)


def make_stamp(*, options: str, files: Sequence[Path]) -> str:
    """Return the code-hash stamp of a fit or read-out: the scripts, the options, the inputs."""
    scripts = (
        Path(__file__),
        paths.CODE_DIR / "e00812_common.py",
        Path(p795.__file__),
        Path(sf795.__file__),
        Path(sf791.__file__),
        Path(fitting.__file__),
        Path(p745.__file__),
        Path(old.__file__),
        Path(network.__file__),
        Path(e742.__file__),
    )
    return p745.code_stamp(
        scripts=scripts, options=f"{options} digest={fitting.files_digest(files=files)}"
    )


def table_gaps(*, mine: pl.DataFrame, stored: pl.DataFrame, names: Sequence[str]) -> TableGaps:
    """Return the gaps between a quantile table and a reference table on the keys both hold.

    Args:
        mine: The table under test, with `KEYS`, `new_mw`, `mean_mw`, and the `names` columns.
        stored: The reference table with the same columns.
        names: The quantile columns to compare.

    Returns:
        The per-row largest gap as a share of `new_mw`, the farm of each row, the row counts, and
        the largest gaps of `new_mw` (MW) and of `mean_mw` (as a share of `new_mw`).
    """
    ids = mine["time_series_id"].unique().cast(pl.Int64)
    as_int64 = pl.col("time_series_id").cast(pl.Int64)
    mine = mine.with_columns(time_series_id=as_int64)
    stored = stored.with_columns(time_series_id=as_int64).filter(
        pl.col("time_series_id").is_in(ids)
    )
    joined = mine.join(stored, on=list(KEYS), how="inner", suffix="_stored", validate="1:1")
    new_mw = joined["new_mw"].to_numpy()
    gaps = np.stack(
        [np.abs(joined[q].to_numpy() - joined[f"{q}_stored"].to_numpy()) / new_mw for q in names]
    )
    mean_gap = np.abs(joined["mean_mw"].to_numpy() - joined["mean_mw_stored"].to_numpy()) / new_mw
    return TableGaps(
        row_gaps=gaps.max(axis=0),
        farms=joined["time_series_id"].to_numpy(),
        rows=joined.height,
        stored_missing=stored.height - joined.height,
        new_mw_gap_mw=float(np.abs(new_mw - joined["new_mw_stored"].to_numpy()).max()),
        mean_gap_share=float(mean_gap.max()),
    )


def refit_gate_record(*, gaps: TableGaps) -> dict[str, Any]:
    """Judge the refit gate: every stored key present, largest gap at most `REFIT_GATE_MAX_GAP`."""
    largest = float(gaps.row_gaps.max()) if gaps.rows else float("inf")
    return {
        "rows": gaps.rows,
        "stored_rows_the_fit_lacks": gaps.stored_missing,
        "max_gap_share_of_new_mw": largest,
        "max_new_mw_gap_mw": gaps.new_mw_gap_mw,
        "max_mean_gap_share_of_new_mw": gaps.mean_gap_share,
        "limit": REFIT_GATE_MAX_GAP,
        "passed": bool(
            gaps.stored_missing == 0 and gaps.rows > 0 and largest <= REFIT_GATE_MAX_GAP
        ),
    }


def assert_cpu() -> None:
    """Refuse to read out on a GPU.

    Raises:
        RuntimeError: If the device is not the CPU.
    """
    if network.DEVICE.type != "cpu":
        msg = f"the A2 read-out is CPU only, but the device is {network.DEVICE}"
        raise RuntimeError(msg)


def load_network(*, path: Path) -> tuple[network.MixtureHead, np.ndarray, np.ndarray]:
    """Return one saved A2 network on the CPU with its standardisation."""
    payload = torch.load(path, map_location="cpu")
    mean = np.asarray(payload["mean"], dtype=np.float64)
    std = np.asarray(payload["std"], dtype=np.float64)
    model = network.MixtureHead(len(mean))
    model.load_state_dict(payload["state"])
    model.eval()
    return model, mean, std


def read_out(
    *,
    frame: pl.DataFrame,
    new_mw: float,
    state_paths: Sequence[Path],
    levels: tuple[float, ...],
    ceiling: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the seed-mean quantiles and mixture mean of one farm's rows, in MW.

    Each seed's quantiles are capped at `ceiling` times `new_mw`, the seeds are averaged, the mean
    is capped again, and the levels are sorted (experiment 807's order of operations).

    Args:
        frame: One farm's rows, with the 11 ENS input columns.
        new_mw: The farm's capacity scale in MW.
        state_paths: The saved networks, one per seed.
        levels: The quantile levels.
        ceiling: The cap in units of `new_mw`.

    Returns:
        The (rows, levels) quantiles in MW, sorted along the levels, and the mixture mean in MW.
    """
    predict = a2_predict()
    x, mu = sf791.design(frame=frame, source="ens")
    per_seed: list[np.ndarray] = []
    centres: list[np.ndarray] = []
    for path in state_paths:
        model, mean, std = load_network(path=path)
        fractions = predict.fractions_at_levels(
            model=model, x=x, mu=mu, mean=mean, std=std, levels=levels, ceiling=ceiling
        )
        per_seed.append(fractions.astype(np.float64) * new_mw)
        centres.append(sf791.mixture_mean(model=model, x=x, mu=mu, mean=mean, std=std) * new_mw)
    average = np.minimum(np.mean(per_seed, axis=0), ceiling * new_mw)
    return np.sort(average, axis=1), np.mean(centres, axis=0)


def read_out_13(
    *, frame: pl.DataFrame, new_mw: float, state_paths: Sequence[Path]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the seed-mean quantiles at the 13 delivery levels, capped at 1.025 times `new_mw`.

    Args:
        frame: One farm's rows, with the 11 ENS input columns.
        new_mw: The farm's capacity scale in MW.
        state_paths: The saved networks, one per seed.

    Returns:
        The (rows, 13) quantiles in MW and the mixture mean in MW.
    """
    return read_out(
        frame=frame,
        new_mw=new_mw,
        state_paths=state_paths,
        levels=DELIVERY_LEVELS,
        ceiling=paths.QUANTILE_CAP,
    )


def level_table(
    *,
    frame: pl.DataFrame,
    sites: pl.DataFrame,
    refit: datetime,
    state_paths: Sequence[Path],
    levels: tuple[float, ...],
    names: Sequence[str],
    ceiling: float,
) -> pl.DataFrame:
    """Return the seed-mean quantile table of every farm in `sites` for the rows of `frame`.

    Args:
        frame: The rows of every farm, with `series` and the 11 ENS input columns.
        sites: The metadata table of the farms to read out.
        refit: The refit date, which sets each farm's capacity scale.
        state_paths: The saved networks, one per seed.
        levels: The quantile levels.
        names: The column name of each level.
        ceiling: The cap in units of `new_mw`.

    Returns:
        The keys, `new_mw`, `mean_mw`, and one column per level, in MW.
    """
    pieces = []
    for row in sites.iter_rows(named=True):
        part = frame.filter(pl.col("series") == row["site"])
        if part.height == 0:
            continue
        new_mw = common.capacity_before(
            time_series_id=row["time_series_id"], refit=refit, old_mw=row["effective_capacity_mw"]
        )["new_mw"]
        quantiles, centre = read_out(
            frame=part, new_mw=new_mw, state_paths=state_paths, levels=levels, ceiling=ceiling
        )
        pieces.append(
            part.select("time_series_id", "init_time", "time").with_columns(
                new_mw=pl.lit(new_mw),
                mean_mw=pl.Series(centre),
                **{q: pl.Series(quantiles[:, i]) for i, q in enumerate(names)},
            )
        )
    return pl.concat(pieces)


def parse_args(*, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gate", action="store_true", help="Fit 2026-11-01, seed 310, and compare.")
    mode.add_argument("--release", action="store_true", help="Fit the ten seeds at 2026-12-01.")
    mode.add_argument("--levels", action="store_true", help="CPU read-out at the 13 levels.")
    parser.add_argument("--december", action="store_true", help="With --levels: December runs.")
    parser.add_argument("--refit", type=str, default=None, help="Refit date (a smoke test).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    parser.add_argument("--epochs", type=int, default=p795.EPOCHS, help="Epochs (a smoke test).")
    return parser.parse_args(argv)


def select_sites(*, names: Sequence[str] | None) -> pl.DataFrame:
    """Return the farm metadata table, restricted to `names` when given."""
    sites = pv_sites()
    if names is not None:
        sites = sites.filter(pl.col("site").is_in(list(names)))
    return sites


def run_fits(*, args: argparse.Namespace) -> None:
    """Fit the seeds of the gate or the release refit and, for the gate, judge it.

    Args:
        args: The parsed options.

    Raises:
        RuntimeError: If the refit gate fails.
    """
    if args.refit is not None:
        refit = datetime.fromisoformat(args.refit).replace(tzinfo=UTC)
    else:
        refit = GATE_REFIT if args.gate else paths.REFIT
    seeds = list(args.seeds) if args.seeds else list(GATE_SEEDS if args.gate else paths.A2_SEEDS)
    sites = select_sites(names=args.sites)
    names = sites["site"].to_list()
    frame = load_frame(sites=names, ens_dirs=(ENS_EXTENDED_DIR,), analysis_dir=ANALYSIS_DIR)
    print(f"{frame.height:,} rows from {ENS_EXTENDED_DIR}; refit {refit:%Y-%m-%d}", flush=True)
    if refit == paths.REFIT:
        train, cap, last_train = release_split(frame=frame, sites=sites)
        target = release_target(frame=frame)
    else:
        train, target, cap, last_train = sf791.split_rows(frame=frame, refit=refit, sites=sites)
    assert_training_window(train=train, refit=refit)
    files = [ENS_EXTENDED_DIR / f"{n}.parquet" for n in names]
    files += [ANALYSIS_DIR / f"{n}.parquet" for n in names]
    stamp = make_stamp(
        options=f"family={FAMILY} sites={sorted(names)} epochs={args.epochs}", files=files
    )
    started = time.time()
    for seed in seeds:
        path = paths.safe_output(path=fit_table_path(refit=refit, seed=seed))
        job = f"fit {FAMILY} {refit:%Y-%m-%d} seed {seed}"
        if not path.exists():
            stop_at_gpu_line(job=job)
        if not p745.claim(path=path, stamp=stamp):
            continue
        fit_started = time.time()
        try:
            (quantiles, centre), history, payload = sf795.train_and_forecast(
                family=FAMILY,
                train=train,
                target=target,
                refit=refit,
                seed=seed,
                epochs=args.epochs,
            )
            model_path = paths.safe_output(path=state_path(refit=refit, seed=seed))
            state_tmp = fitting.save_state(path=model_path, payload=payload)
            fit_end = time.time()
            history |= {
                "seconds": fit_end - fit_started,
                "train_rows": train.height,
                "target_rows": target.height,
                "last_train_time": f"{last_train}",
                "gpu_peak_gb": fitting.check_gpu_memory(),
                "stamp": stamp,
                "family": FAMILY,
                "refit": f"{refit:%Y-%m-%d}",
                "seed": seed,
            }
            table = sf795.forecast_table(
                target=target, cap=cap, refit=refit, seed=seed, forecast=(quantiles, centre)
            )
            fitting.write_fit(
                path=path,
                table=table,
                history=history,
                stamp=stamp,
                state_tmp=state_tmp,
                state_path=model_path,
            )
        except BaseException:
            log_time(job=job, start=fit_started, end=time.time(), status="failed")
            raise
        log_time(job=job, start=fit_started, end=fit_end)
        print(
            f"{job}: {target.height:,} target rows, {history['seconds']:.0f} s, "
            f"best epoch {history['best_epoch']}, GPU peak {history['gpu_peak_gb']:.2f} GB, "
            f"{time.time() - started:.0f} s in all",
            flush=True,
        )
    if args.gate:
        judge_refit_gate(refit=refit, seeds=seeds, epochs=args.epochs)


def judge_refit_gate(*, refit: datetime, seeds: Sequence[int], epochs: int) -> None:
    """Compare the gate fits with experiment 795's stored tables and write the gate record.

    Args:
        refit: The gate refit.
        seeds: The seeds that were fitted.
        epochs: The epochs of the fit; a fit with another count than experiment 795's is only a
            smoke test and its comparison is recorded as skipped.

    Raises:
        RuntimeError: If a seed fails the gate.
    """
    record: dict[str, Any] = {"refit": f"{refit:%Y-%m-%d}", "epochs": epochs, "seeds": {}}
    for seed in seeds:
        if epochs != p795.EPOCHS:
            record["seeds"][str(seed)] = {"skipped": "epochs differ from experiment 795's"}
            continue
        mine = pl.read_parquet(fit_table_path(refit=refit, seed=seed))
        stored = pl.read_parquet(stored_table_path(refit=refit, seed=seed))
        gaps = table_gaps(mine=mine, stored=stored, names=STORED_QUANTILES)
        record["seeds"][str(seed)] = refit_gate_record(gaps=gaps)
    record["passed"] = all(v.get("passed", True) for v in record["seeds"].values())
    write_json(payload=record, path=GATE_DIR / f"refit_gate_{refit:%Y-%m-%d}.json")
    print(f"refit gate: {record}", flush=True)
    if not record["passed"]:
        msg = f"the refit gate failed: {record}"
        raise RuntimeError(msg)


def missing_networks(*, refit: datetime, seeds: Sequence[int]) -> list[Path]:
    """Return the saved networks of `refit` and `seeds` that do not exist."""
    return [
        state_path(refit=refit, seed=s)
        for s in seeds
        if not state_path(refit=refit, seed=s).exists()
    ]


def judge_against(
    *, table: pl.DataFrame, reference: pl.DataFrame, label: str, epochs_match: bool = True
) -> dict[str, Any]:
    """Apply experiment 807's `judge_gaps` rule to a CPU read-out against a reference table.

    Args:
        table: The CPU read-out at the 11 stored levels.
        reference: The reference table (GPU or experiment 795's stored table).
        label: The name of the check, for the record.
        epochs_match: False when the reference is a smoke fit; the check is then recorded as
            skipped.

    Returns:
        The record, with `passed`.
    """
    if not epochs_match:
        return {"check": label, "skipped": "the reference is a smoke fit", "passed": True}
    gaps = table_gaps(mine=table, stored=reference, names=STORED_QUANTILES)
    verdict = a2_predict().judge_gaps(row_gaps=gaps.row_gaps, farms=gaps.farms)
    return {
        "check": label,
        "rows": gaps.rows,
        "stored_rows_the_read_out_lacks": gaps.stored_missing,
        "max_gap_share_of_new_mw": float(gaps.row_gaps.max()),
        "rows_off": verdict["rows_off"],
        "max_off_share_of_a_farm": verdict["max_off_share"],
        "passed": bool(verdict["passed"] and gaps.stored_missing == 0),
    }


def run_levels(*, args: argparse.Namespace) -> None:
    """Read the saved networks out on the CPU: the gates and the 13-level tables.

    Args:
        args: The parsed options.

    Raises:
        MissingNetworkError: If a needed saved network is missing.
        RuntimeError: If the read-out gate or the CPU-versus-GPU check fails.
    """
    assert_cpu()
    sites = select_sites(names=args.sites)
    names = sites["site"].to_list()
    release_seeds = list(args.seeds) if args.seeds else list(paths.A2_SEEDS)
    if args.december:
        run_december_levels(sites=sites, seeds=release_seeds)
        return
    gate_seeds = [s for s in release_seeds if s in GATE_SEEDS] or list(GATE_SEEDS)
    needed = missing_networks(refit=GATE_REFIT, seeds=gate_seeds) + missing_networks(
        refit=paths.REFIT, seeds=release_seeds
    )
    if needed:
        msg = f"{len(needed)} saved A2 networks are missing (first: {needed[0]}); ask the manager"
        raise MissingNetworkError(msg)
    frame = load_frame(sites=names, ens_dirs=(ENS_EXTENDED_DIR,), analysis_dir=ANALYSIS_DIR)
    smoke = args.epochs != p795.EPOCHS
    checks: list[dict[str, Any]] = []
    started = time.time()
    # Read-out gate: the networks of the refit gate, at the 11 stored levels, against 795's table.
    gate_frame = frame.filter(
        (pl.col("init_time") >= GATE_REFIT) & (pl.col("init_time") < paths.REFIT)
    )
    for seed in gate_seeds:
        table = level_table(
            frame=gate_frame,
            sites=sites,
            refit=GATE_REFIT,
            state_paths=[state_path(refit=GATE_REFIT, seed=seed)],
            levels=STORED_LEVELS,
            names=STORED_QUANTILES,
            ceiling=1.0,
        )
        reference = pl.read_parquet(stored_table_path(refit=GATE_REFIT, seed=seed))
        checks.append(
            judge_against(
                table=table,
                reference=reference,
                label=f"read-out gate, refit {GATE_REFIT:%Y-%m-%d}, seed {seed}",
                epochs_match=not smoke,
            )
        )
    # CPU versus GPU: each release network, at the 11 stored levels, against the GPU table.
    target = release_target(frame=frame)
    for seed in release_seeds:
        table = level_table(
            frame=target,
            sites=sites,
            refit=paths.REFIT,
            state_paths=[state_path(refit=paths.REFIT, seed=seed)],
            levels=STORED_LEVELS,
            names=STORED_QUANTILES,
            ceiling=1.0,
        )
        reference = pl.read_parquet(fit_table_path(refit=paths.REFIT, seed=seed))
        checks.append(
            judge_against(
                table=table,
                reference=reference,
                label=f"CPU versus GPU, refit {paths.REFIT:%Y-%m-%d}, seed {seed}",
            )
        )
    record = {"checks": checks, "passed": all(c["passed"] for c in checks)}
    write_json(payload=record, path=GATE_DIR / "read_out_gates.json")
    print(f"read-out gates: {record}", flush=True)
    if not record["passed"]:
        msg = f"a read-out check failed: {[c for c in checks if not c['passed']]}"
        raise RuntimeError(msg)
    wide = level_table(
        frame=target,
        sites=sites,
        refit=paths.REFIT,
        state_paths=[state_path(refit=paths.REFIT, seed=s) for s in release_seeds],
        levels=DELIVERY_LEVELS,
        names=DELIVERY_QUANTILES,
        ceiling=paths.QUANTILE_CAP,
    )
    write_level_table(table=wide, part=PART_PRE_DECEMBER, seeds=release_seeds, names=names)
    log_time(
        job=f"a2 levels {paths.REFIT:%Y-%m-%d} {PART_PRE_DECEMBER}", start=started, end=time.time()
    )


def run_december_levels(*, sites: pl.DataFrame, seeds: Sequence[int]) -> None:
    """Write the 13-level table of the release A2 on the December runs.

    Args:
        sites: The metadata table of the farms.
        seeds: The release seeds.

    Raises:
        MissingNetworkError: If a release network is missing.
        FileNotFoundError: If a farm's December input table is missing.
    """
    needed = missing_networks(refit=paths.REFIT, seeds=seeds)
    if needed:
        msg = f"{len(needed)} saved A2 networks are missing (first: {needed[0]}); ask the manager"
        raise MissingNetworkError(msg)
    names = sites["site"].to_list()
    absent = [n for n in names if not (paths.DECEMBER_DIR / f"{n}.parquet").exists()]
    if absent:
        msg = (
            f"the December input tables of farms {absent} are missing; "
            "run e00812_december_inputs.py"
        )
        raise FileNotFoundError(msg)
    started = time.time()
    frame = load_frame(sites=names, ens_dirs=(paths.DECEMBER_DIR,), analysis_dir=ANALYSIS_DIR)
    if frame.select(pl.col("init_time").min()).item() < paths.REFIT:
        msg = "a December input row has a run before the refit"
        raise AssertionError(msg)
    wide = level_table(
        frame=frame,
        sites=sites,
        refit=paths.REFIT,
        state_paths=[state_path(refit=paths.REFIT, seed=s) for s in seeds],
        levels=DELIVERY_LEVELS,
        names=DELIVERY_QUANTILES,
        ceiling=paths.QUANTILE_CAP,
    )
    write_level_table(table=wide, part=PART_DECEMBER, seeds=seeds, names=names)
    log_time(
        job=f"a2 levels {paths.REFIT:%Y-%m-%d} {PART_DECEMBER}", start=started, end=time.time()
    )


def write_level_table(
    *, table: pl.DataFrame, part: str, seeds: Sequence[int], names: Sequence[str]
) -> None:
    """Write a 13-level table with its stamp, refusing to overwrite another one.

    Args:
        table: The 13-level table.
        part: `pre_december` or `december`.
        seeds: The seeds that were averaged.
        names: The farms that were read out.
    """
    path = paths.safe_output(path=levels_path(refit=paths.REFIT, part=part))
    networks = [state_path(refit=paths.REFIT, seed=s) for s in seeds]
    inputs = [ENS_EXTENDED_DIR / f"{n}.parquet" for n in names]
    if part == PART_DECEMBER:
        inputs = [paths.DECEMBER_DIR / f"{n}.parquet" for n in names]
    stamp = make_stamp(
        options=f"levels part={part} sites={sorted(names)}", files=[*networks, *inputs]
    )
    if not p745.claim(path=path, stamp=stamp):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    p745.write_stamp(path=path, stamp=stamp)
    print(f"wrote {path}: {table.height:,} rows", flush=True)


def main() -> None:
    """Run the chosen mode."""
    args = parse_args()
    if args.levels:
        run_levels(args=args)
    else:
        print(f"device {network.DEVICE}", flush=True)
        run_fits(args=args)


if __name__ == "__main__":
    guarded_main(main=main)
