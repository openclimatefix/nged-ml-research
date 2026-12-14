r"""Fit the V-clean calibrator of the "Solar farm neural net v1" bundle at the refit of 2026-12-01.

The calibrator is experiment 807's arm V-clean: a network of two hidden layers of 32 units that
rescales the 12 quantile offsets of arm A2 and keeps A2's median, trained without the exact-zero
readings taken with the sun at least 5 degrees above the horizon. This script imports experiment
807's code unedited from a read-only checkout pinned to one commit (`PINNED_807_COMMIT`). It reads
experiment 807's 26 stored 13-level A2 tables read-only, builds the calibration rows with experiment
807's own row code, and runs experiment 807's `split_fold` for the fold of 2026-12-01 (experiment
807's own driver accepts no such fold, which is why this wrapper exists). Every output goes under
`e00812_common.CALIBRATOR_DIR`, through `e00812_common.safe_output`.

Outputs, one set per seed (`seed` is 8070 to 8074):

- `CALIBRATOR_DIR/models/seed=<seed>.pt`: the network's state dictionary (tensors only);
- `CALIBRATOR_DIR/models/seed=<seed>.standardiser.json`: the input names, the mean and the
  standard deviation (ddof 0) of the training rows that standardise each input;
- `CALIBRATOR_DIR/losses/seed=<seed>.json`: the per-epoch training and stopping loss, the stored
  epoch, the notes of the fold, and the count of exact-zero rows removed
  (`zero_rows_removed`, also in `release_summary.json`);
- `CALIBRATOR_DIR/release_summary.json`: the row counts and the last training valid time and run.

    PYTHONPATH=<folders of experiments 666, 742, 745, 775, 782, 788, 791, 792, 795, 796, and the
        pinned checkout of 807> E00812_DATA_DIR=SCRATCH_FOLDER \
        OMP_NUM_THREADS=1 taskset -c 20-23 .venv/bin/python e00812_calibrator_release.py [--gate]

`--gate` is the plan's calibrator gate: it fits fold 2026-11-01, seed index 0 (seed 8070), and
compares the seed table with experiment 807's stored V-clean seed table by experiment 807's
`judge_gaps` rule. A failure writes a record under `FAILURE_DIR` and exits with code 3; a stop line
exits with code 8.
"""

import argparse
import csv
import importlib
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import e00812_common as common
import numpy as np
import polars as pl

type Fitted807 = Any
"""Experiment 807's `Fitted` calibrator (a dataclass of the network, standardiser, and history)."""

PINNED_807_COMMIT: Final[str] = "cb90043ba8ba93d3efc36e5187969a513562ba9e"
"""The commit of experiment 807's branch that the manifest records as the research commit."""
REPO_DIR: Final[Path] = common.CODE_DIR.parents[1]
PINNED_807_ROOT: Final[Path] = Path(
    os.environ.get("E00812_807_DIR", REPO_DIR / ".claude" / "scratch" / "wt807")
)
"""The root of the read-only checkout of experiment 807 (`E00812_807_DIR` overrides the default)."""
PINNED_807_DIR: Final[Path] = (
    PINNED_807_ROOT / "ml-experiments" / "00807-solar-calibrator-coverage-loss"
)
"""The code folder of experiment 807 inside the checkout root."""
EARLIER_CODE_FOLDERS: Final[tuple[str, ...]] = (
    "00666-one-year-backtest-of-simple-wind-and-solar-networks",
    "00742-solar-backtest-with-interpolated-cloudiness",
    "00745-ens-interpolation-fast-path-for-shipping-models",
    "00775-solar-effective-capacity-part-1",
    "00782-solar-seasonal-bias-calendar-input-and-monthly-refits",
    "00788-solar-autumn-bias-decomposition",
    "00791-solar-network-trained-on-cams-and-era5-autumn-bias",
    "00792-solar-network-extra-ens-weather-inputs",
    "00795-solar-network-trained-on-cams-and-era5-forecast-with-ens",
    "00796-solar-a2-band-recalibration",
)
"""The experiment folders, under `ml-experiments/`, that experiment 807's code imports."""

IMPORTED_ATTRIBUTES: Final[dict[str, tuple[str, ...]]] = {
    "e00807_common": (
        "ALL_REFITS",
        "ARMS",
        "CALIBRATOR_SEED_BASE",
        "CLIP_FACTOR",
        "KEYS",
        "LEVELS",
        "MEDIAN_INDEX",
        "QUANTILES",
        "month_start",
        "seed_path",
    ),
    "e00807_rows": (
        "INPUT_COLUMNS",
        "all_sites",
        "calibration_rows",
        "columns_for",
        "drop_zero_rows",
        "feature_frame",
        "split_fold",
    ),
    "e00807_stats": ("arm_statistics", "clipped"),
    "e00807_fit": ("design", "fold_arrays", "input_spec"),
    "e00807_calibrator": ("FORM_STOP", "FORM_TRAIN", "MAX_EPOCHS", "Calibrator", "Fitted", "fit"),
    "e00807_a2_predict": ("judge_gaps",),
}
"""Every attribute this experiment takes from an experiment 807 module, by module name."""

RELEASE_SEEDS: Final[tuple[int, ...]] = tuple(
    common.CALIBRATOR_SEED_BASE + i for i in range(common.CALIBRATOR_SEEDS)
)
GATE_FOLD: Final[date] = date(2026, 11, 1)
GATE_SEED_INDEX: Final[int] = 0
ARM_NAME: Final[str] = "Vclean"
RELEASE_FOLD: Final[date] = date(common.REFIT.year, common.REFIT.month, common.REFIT.day)
STOP_WINDOW_DAYS: Final[int] = 61
MODEL_DIR: Final[Path] = common.CALIBRATOR_DIR / "models"
LOSS_DIR: Final[Path] = common.CALIBRATOR_DIR / "losses"
GATE_DIR: Final[Path] = common.CALIBRATOR_DIR / "gate"
SUMMARY_PATH: Final[Path] = common.CALIBRATOR_DIR / "release_summary.json"
N_INPUTS: Final[int] = 21
JOB_DEVICE: Final[str] = "CPU"


@dataclass(frozen=True)
class Modules807:
    """The experiment 807 modules, imported from the pinned checkout.

    Attributes:
        common: `e00807_common`.
        rows: `e00807_rows`.
        stats: `e00807_stats`.
        fit: `e00807_fit` (needs `torch`).
        calibrator: `e00807_calibrator` (needs `torch`).
        a2_predict: `e00807_a2_predict` (needs `torch`).
    """

    common: ModuleType
    rows: ModuleType
    stats: ModuleType
    fit: ModuleType
    calibrator: ModuleType
    a2_predict: ModuleType


def ensure_import_paths() -> None:
    """Put experiment 807's pinned checkout and the earlier experiment folders on `sys.path`.

    Folders already on the path (from `PYTHONPATH`) are left where they are.

    Raises:
        FileNotFoundError: If the pinned checkout does not exist.
    """
    if not PINNED_807_DIR.exists():
        msg = f"experiment 807's pinned checkout is missing: {PINNED_807_DIR}"
        raise FileNotFoundError(msg)
    wanted = [PINNED_807_DIR, *(common.CODE_DIR.parent / name for name in EARLIER_CODE_FOLDERS)]
    present = {str(Path(p).resolve()) for p in sys.path if p}
    for folder in wanted:
        if str(folder.resolve()) not in present:
            sys.path.append(str(folder))


def pinned_commit() -> str:
    """Return the commit that the pinned checkout of experiment 807 is at.

    Returns:
        The full commit hash, or an empty string if the checkout is not a git checkout.
    """
    result = subprocess.run(
        ["git", "-C", str(PINNED_807_DIR), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def load_807(*, need_torch: bool = True) -> Modules807:
    """Import experiment 807's modules from the pinned checkout.

    Args:
        need_torch: False skips the three modules that import `torch` (`fit`, `calibrator`, and
            `a2_predict`), which are then empty placeholder modules.

    Returns:
        The imported modules.

    Raises:
        RuntimeError: If an environment variable that redirects experiment 807's data folder is
            set, or the checkout is not at `PINNED_807_COMMIT`.
    """
    for name in ("E00807_DATA_DIR", "E00807_REAL_RUN"):
        if name in os.environ:
            msg = f"{name} must be unset: experiment 812 reads experiment 807's real tables"
            raise RuntimeError(msg)
    ensure_import_paths()
    commit = pinned_commit()
    if commit and commit != PINNED_807_COMMIT:
        msg = f"experiment 807's checkout is at {commit}, not {PINNED_807_COMMIT}"
        raise RuntimeError(msg)
    paths = importlib.import_module("e00807_common")
    paths.assert_environment()
    rows = importlib.import_module("e00807_rows")
    stats = importlib.import_module("e00807_stats")
    if need_torch:
        fit = importlib.import_module("e00807_fit")
        calibrator = importlib.import_module("e00807_calibrator")
        a2_predict = importlib.import_module("e00807_a2_predict")
    else:
        fit = calibrator = a2_predict = ModuleType("torch-free")
    return Modules807(
        common=paths,
        rows=rows,
        stats=stats,
        fit=fit,
        calibrator=calibrator,
        a2_predict=a2_predict,
    )


def torch_module() -> ModuleType:
    """Return the `torch` module, imported on first use so that other functions need none.

    Returns:
        The `torch` module at version 2.15.0.

    Raises:
        RuntimeError: If another torch version is installed.
    """
    torch = importlib.import_module("torch")
    if not torch.__version__.startswith("2.15.0"):
        msg = f"torch {torch.__version__}; 2.15.0 only"
        raise RuntimeError(msg)
    torch.set_num_threads(1)
    return torch


# ---------------------------------------------------------------------------------------------
# Time log, failure record, stop line.
# ---------------------------------------------------------------------------------------------


def log_time(*, job: str, start: float, end: float, status: str = "ok") -> None:
    """Append one line to this experiment's time log (job, device, start, end, seconds, memory)."""
    path = common.safe_output(path=common.TIME_LOG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(
                ["job", "device", "start_utc", "end_utc", "seconds", "status", "peak_rss_mib"]
            )

        def stamp(moment: float) -> str:
            return datetime.fromtimestamp(moment, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

        peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
        writer.writerow(
            [job, JOB_DEVICE, stamp(start), stamp(end), round(end - start, 1), status, peak_mib]
        )


def cpu_seconds_logged() -> float:
    """Return the seconds of every successful CPU job in the time log."""
    path = common.TIME_LOG_PATH
    if not path.exists():
        return 0.0
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    return sum(float(r["seconds"]) for r in rows if r["device"] == "CPU" and r["status"] == "ok")


def write_json(*, payload: object, path: Path) -> None:
    """Write a JSON file through a temporary name, inside this experiment's folder only."""
    target = common.safe_output(path=path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.rename(target)


def guarded_main(main: Callable[[], None]) -> None:
    """Run `main`; on an exception write a failure record and exit with the failure exit code."""
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:  # noqa: BLE001 - every failure gets a record
        now = datetime.now(tz=UTC)
        record = {
            "script": Path(sys.argv[0]).name,
            "argv": sys.argv,
            "time": f"{now}",
            "exception": repr(error),
            "traceback": traceback.format_exc(),
        }
        path = common.FAILURE_DIR / f"{Path(sys.argv[0]).stem}_{now:%Y%m%dT%H%M%S}.json"
        write_json(payload=record, path=path)
        print(f"FAILED: {error!r}; record in {path}", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(common.FAILURE_EXIT_CODE)


# ---------------------------------------------------------------------------------------------
# Rows and splits.
# ---------------------------------------------------------------------------------------------


def assert_no_december(
    *,
    frames: dict[str, pl.DataFrame],
    cutoff: datetime = common.CUTOFF,
    refit: datetime = common.REFIT,
) -> dict[str, str]:
    """Assert that no row of a training or stopping split reaches the cut-off or the refit.

    Every row's valid time (`time`) must be before `cutoff` (2026-11-30 00:00 UTC), and every row's
    run (`init_time`) before `refit` (2026-12-01 00:00 UTC). Hence no December valid time is in
    any split.

    Args:
        frames: The splits by name, each with the columns `time` and `init_time`.
        cutoff: The first valid time that no training or stopping row may have.
        refit: The first run that no training or stopping row may have.

    Returns:
        The last valid time and the last run of each split as text (an empty split gives `none`).

    Raises:
        ValueError: If a row is at or after the cut-off, or its run is at or after the refit.
    """
    december = datetime(refit.year, refit.month, 1, tzinfo=UTC)
    last: dict[str, str] = {}
    for name, frame in frames.items():
        if frame.height == 0:
            last[f"{name}_last_valid_time"] = "none"
            last[f"{name}_last_init_time"] = "none"
            continue
        newest = frame["time"].max()
        newest_run = frame["init_time"].max()
        if not isinstance(newest, datetime) or not isinstance(newest_run, datetime):
            msg = f"the {name} rows have no usable time columns"
            raise TypeError(msg)
        if newest >= cutoff or newest >= december:
            msg = f"a {name} row has valid time {newest}, at or after the cut-off {cutoff}"
            raise ValueError(msg)
        if newest_run >= refit:
            msg = f"a {name} row is from the run {newest_run}, at or after the refit {refit}"
            raise ValueError(msg)
        last[f"{name}_last_valid_time"] = f"{newest}"
        last[f"{name}_last_init_time"] = f"{newest_run}"
    return last


@dataclass(frozen=True)
class FoldRows:
    """The calibration rows of one fold, before the seed's zero-row removal.

    Attributes:
        train: Training rows.
        stop: Stopping rows (the last 61 days of valid time of the pool).
        test: The fold's own rows (empty for the release fold of 2026-12-01).
    """

    train: pl.DataFrame
    stop: pl.DataFrame
    test: pl.DataFrame


def build_rows(
    *, modules: Modules807, last_fold: date, sites: list[str] | None, from_month: date
) -> pl.DataFrame:
    """Build experiment 807's calibration rows with its unedited row code.

    The rows are the R0 rows (sun above the horizon) of every A2 refit month from `from_month` to
    `last_fold` (inclusive) with A2's 13 quantiles, read from experiment 807's stored tables.

    Args:
        modules: The imported experiment 807 modules.
        last_fold: The first day of the last origin month to include.
        sites: The farms (None for all six).
        from_month: The first day of the first origin month to include.

    Returns:
        The rows, sorted by the keys.
    """
    refits = [r for r in modules.common.ALL_REFITS if from_month <= r.date() <= last_fold]
    farms = sites or modules.rows.all_sites()
    return modules.rows.calibration_rows(refits=refits, sites=farms)


def split_release(*, modules: Modules807, rows: pl.DataFrame, fold: date) -> FoldRows:
    """Split the rows with experiment 807's `split_fold` and check the leakage rules.

    Args:
        modules: The imported experiment 807 modules.
        rows: The calibration rows.
        fold: The first day of the fold's month.

    Returns:
        The fold's splits.
    """
    train, stop, test = modules.rows.split_fold(rows=rows, fold_month=fold)
    if fold == RELEASE_FOLD:
        assert_no_december(frames={"train": train, "stop": stop})
        if test.height:
            msg = f"the release fold has {test.height} test rows; its rows must end in November"
            raise ValueError(msg)
    return FoldRows(train=train, stop=stop, test=test)


# ---------------------------------------------------------------------------------------------
# One seed.
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SeedFit:
    """One fitted seed with the notes of its fold.

    Attributes:
        fitted: Experiment 807's `Fitted` calibrator.
        columns: The 21 input names, in order.
        notes: Experiment 807's fold notes (`zero_rows_removed`).
    """

    fitted: Fitted807
    columns: list[str]
    notes: dict[str, object]


def fit_seed(
    *, modules: Modules807, fold_rows: FoldRows, fold: date, index: int, epochs: int
) -> SeedFit:
    """Fit one V-clean seed, as experiment 807's `fit_job` does, with this experiment's seeds.

    Exact-zero rows at 5 degrees or more of sun leave the training and stopping rows only (through
    experiment 807's `fold_arrays`); the test rows are untouched.

    Args:
        modules: The imported experiment 807 modules.
        fold_rows: The fold's splits.
        fold: The first day of the fold's month.
        index: The seed index; the seed is 8070 plus the index.
        epochs: The most epochs to train.

    Returns:
        The fitted calibrator, its input names, and the fold notes.
    """
    spec = modules.common.ARMS[ARM_NAME]
    train, stop, _test, notes = modules.fit.fold_arrays(
        spec=spec,
        train=fold_rows.train,
        stop=fold_rows.stop,
        test=fold_rows.test,
        month=fold,
        seed_index=index,
    )
    if fold == RELEASE_FOLD:
        assert_no_december(frames={"train": train, "stop": stop})
    columns = modules.rows.columns_for(use_month=spec.use_month, cloud=False)
    if len(columns) != N_INPUTS:
        msg = f"V-clean reads {len(columns)} inputs, not {N_INPUTS}"
        raise ValueError(msg)
    clip = modules.common.CLIP_FACTOR
    x_tr, b_tr, y_tr, h_tr = modules.fit.design(frame=train, columns=columns, clip_factor=clip)
    x_st, b_st, y_st, h_st = modules.fit.design(frame=stop, columns=columns, clip_factor=clip)
    form = spec.form
    fitted = modules.calibrator.fit(
        x_train=x_tr,
        base_train=b_tr,
        y_train=y_tr,
        hi_train=h_tr,
        x_stop=x_st,
        base_stop=b_st,
        y_stop=y_st,
        hi_stop=h_st,
        train_spec=modules.calibrator.FORM_TRAIN[form],
        stop_spec=modules.calibrator.FORM_STOP[form],
        seed=common.CALIBRATOR_SEED_BASE + index,
        input_spec=modules.fit.input_spec(columns=columns),
        max_epochs=epochs,
    )
    return SeedFit(fitted=fitted, columns=columns, notes=notes)


def model_path(*, seed: int) -> Path:
    """Return the state file of one seed."""
    return MODEL_DIR / f"seed={seed}.pt"


def standardiser_path(*, seed: int) -> Path:
    """Return the standardiser file of one seed."""
    return MODEL_DIR / f"seed={seed}.standardiser.json"


def loss_path(*, seed: int) -> Path:
    """Return the loss-history file of one seed."""
    return LOSS_DIR / f"seed={seed}.json"


def stored_zero_rows_removed(*, seeds: Sequence[int]) -> dict[str, int] | None:
    """Return the counts of exact-zero rows removed, read from the stored loss files.

    A rerun skips the seeds whose files exist, so the counts are read from every stored file rather
    than from the seeds fitted in this run. Experiment 807's fold notes give the counts as
    `{"train": <rows>, "stop": <rows>}`, the training rows and the stopping rows removed.

    Args:
        seeds: The seeds to read.

    Returns:
        The counts, or None if no seed has a stored loss file with the counts.

    Raises:
        ValueError: If two stored files hold different counts.
    """
    counts = set()
    for seed in seeds:
        if not loss_path(seed=seed).exists():
            continue
        stored = json.loads(loss_path(seed=seed).read_text()).get("zero_rows_removed")
        if stored is not None:
            counts.add(tuple(sorted((str(k), int(v)) for k, v in stored.items())))
    if len(counts) > 1:
        msg = f"the stored loss files disagree on zero_rows_removed: {sorted(counts)}"
        raise ValueError(msg)
    return dict(counts.pop()) if counts else None


def save_seed(*, seed: int, fit: SeedFit, summary: dict[str, object]) -> None:
    """Write one seed's state, standardiser, and loss history under `CALIBRATOR_DIR`.

    Args:
        seed: The seed (8070 to 8074).
        fit: The fitted seed.
        summary: Facts of the fold to store with the loss history.
    """
    torch = torch_module()
    fitted = fit.fitted
    state_file = common.safe_output(path=model_path(seed=seed))
    state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_file.with_suffix(".tmp")
    torch.save(fitted.model.state_dict(), tmp)
    tmp.rename(state_file)
    write_json(
        payload={
            "columns": fit.columns,
            "mean": [float(v) for v in fitted.mean],
            "std": [float(v) for v in fitted.std],
            "ddof": 0,
            "dtype": "float32",
        },
        path=standardiser_path(seed=seed),
    )
    write_json(
        payload={
            **fitted.history,
            **fit.notes,
            **summary,
            "seed": seed,
            "input_columns": fit.columns,
        },
        path=loss_path(seed=seed),
    )


def load_seed(*, modules: Modules807, seed: int) -> Fitted807:
    """Rebuild one stored seed as experiment 807's `Fitted` calibrator (for scoring and checks).

    Args:
        modules: The imported experiment 807 modules.
        seed: The seed (8070 to 8074).

    Returns:
        Experiment 807's `Fitted` with the stored state and standardiser.
    """
    torch = torch_module()
    cal = modules.calibrator
    model = cal.Calibrator(n_inputs=N_INPUTS)
    model.load_state_dict(torch.load(model_path(seed=seed), weights_only=True))
    model.eval()
    spec = json.loads(standardiser_path(seed=seed).read_text())
    history = json.loads(loss_path(seed=seed).read_text())
    return cal.Fitted(
        model=model,
        mean=np.array(spec["mean"], dtype=np.float64),
        std=np.array(spec["std"], dtype=np.float64),
        history=history,
    )


# ---------------------------------------------------------------------------------------------
# The gate.
# ---------------------------------------------------------------------------------------------


def row_gaps(
    *, new: pl.DataFrame, stored: pl.DataFrame, quantiles: tuple[str, ...]
) -> pl.DataFrame:
    """Return, for each row of `stored`, the largest gap over the quantile levels, in `new_mw`.

    Args:
        new: The fresh seed table (keys, `new_mw`, and the quantile columns in MW).
        stored: Experiment 807's stored seed table.
        quantiles: The quantile column names.

    Returns:
        `time_series_id`, `gap` (largest absolute difference over the levels, as a share of the
        row's `new_mw`), and `missing` (True where the fresh table has no such row).
    """
    keys = ["time_series_id", "init_time", "time"]
    joined = stored.select(*keys, "new_mw", *quantiles).join(
        new.select(*keys, *(pl.col(q).alias(f"{q}_new") for q in quantiles)),
        on=keys,
        how="left",
        validate="1:1",
    )
    gap = pl.max_horizontal(*((pl.col(q) - pl.col(f"{q}_new")).abs() for q in quantiles))
    return joined.select(
        "time_series_id",
        gap=gap / pl.col("new_mw"),
        missing=pl.col(f"{quantiles[0]}_new").is_null(),
    )


def run_gate(
    *, modules: Modules807, epochs: int, sites: list[str] | None, from_month: date
) -> bool:
    """Fit fold 2026-11-01, seed index 0, and compare it with experiment 807's stored table.

    The comparison is experiment 807's `judge_gaps` rule applied to the largest gap over the 13
    levels: per farm, the largest gap is at most 1e-3 of `new_mw` and at most
    max(2, 1e-4 of the rows) rows differ by more than 1e-4.

    Args:
        modules: The imported experiment 807 modules.
        epochs: The most epochs to train.
        sites: The farms (None for all six).
        from_month: The first origin month used.

    Returns:
        True if the gate passes.
    """
    start = time.time()
    rows = build_rows(modules=modules, last_fold=GATE_FOLD, sites=sites, from_month=from_month)
    fold_rows = split_release(modules=modules, rows=rows, fold=GATE_FOLD)
    seed_fit = fit_seed(
        modules=modules, fold_rows=fold_rows, fold=GATE_FOLD, index=GATE_SEED_INDEX, epochs=epochs
    )
    test = fold_rows.test
    clip = modules.common.CLIP_FACTOR
    columns = seed_fit.columns
    x_te, b_te, _y, h_te = modules.fit.design(frame=test, columns=columns, clip_factor=clip)
    quantiles, _crossing, _scale = modules.calibrator.predict(
        fitted=seed_fit.fitted, x=x_te, base=b_te, hi=h_te
    )
    nm = test["new_mw"].to_numpy().astype(np.float64)
    mw = np.minimum(quantiles * nm[:, None], (clip * nm)[:, None])
    names = tuple(modules.common.QUANTILES)
    table = test.select(*modules.common.KEYS, "new_mw").with_columns(
        **{q: pl.Series(mw[:, i]) for i, q in enumerate(names)}
    )
    stored_path = modules.common.seed_path(arm=ARM_NAME, month=GATE_FOLD, index=GATE_SEED_INDEX)
    stored = pl.read_parquet(stored_path)
    gaps = row_gaps(new=table, stored=stored, quantiles=names)
    missing = int(gaps["missing"].sum())
    verdict = modules.a2_predict.judge_gaps(
        row_gaps=gaps["gap"].fill_null(np.inf).to_numpy(),
        farms=gaps["time_series_id"].to_numpy(),
    )
    passed = bool(verdict["passed"]) and missing == 0 and stored.height == table.height
    record = {
        "gate": "calibrator_gate",
        "fold": f"{GATE_FOLD}",
        "seed": common.CALIBRATOR_SEED_BASE + GATE_SEED_INDEX,
        "stored_table": f"experiment 807 seed table, arm {ARM_NAME}",
        "rows_stored": stored.height,
        "rows_new": table.height,
        "rows_missing_in_new": missing,
        "largest_gap_share_of_new_mw": float(np.nanmax(gaps["gap"].to_numpy())),
        "judge_gaps": verdict,
        "passed": passed,
        "research_commit_807": PINNED_807_COMMIT,
    }
    write_json(payload=record, path=GATE_DIR / "calibrator_gate.json")
    table.write_parquet(_gate_table_path())
    log_time(job="calibrator gate", start=start, end=time.time())
    print(json.dumps(record, indent=2, default=str), flush=True)
    return passed


def _gate_table_path() -> Path:
    """Return the path of the gate's fresh seed table, creating its folder."""
    path = common.safe_output(path=GATE_DIR / "gate_fold=2026-11-01_seed=8070.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------------------------
# The release fit.
# ---------------------------------------------------------------------------------------------


def fit_release(
    *,
    modules: Modules807,
    seeds: int,
    epochs: int,
    sites: list[str] | None,
    from_month: date,
    force: bool,
) -> None:
    """Fit the release calibrator seeds for the fold of 2026-12-01 and write every output.

    Args:
        modules: The imported experiment 807 modules.
        seeds: The number of seeds (5 for the release).
        epochs: The most epochs to train.
        sites: The farms (None for all six).
        from_month: The first origin month used.
        force: True refits a seed whose state file exists.
    """
    start = time.time()
    rows = build_rows(modules=modules, last_fold=GATE_FOLD, sites=sites, from_month=from_month)
    log_time(job="build rows", start=start, end=time.time())
    fold_rows = split_release(modules=modules, rows=rows, fold=RELEASE_FOLD)
    leakage = assert_no_december(frames={"train": fold_rows.train, "stop": fold_rows.stop})
    summary: dict[str, object] = {
        "fold": f"{RELEASE_FOLD}",
        "rows_total": rows.height,
        "train_rows_before_zero_removal": fold_rows.train.height,
        "stop_rows_before_zero_removal": fold_rows.stop.height,
        "cutoff": f"{common.CUTOFF}",
        "refit": f"{common.REFIT}",
        "research_commit_807": PINNED_807_COMMIT,
        **leakage,
    }
    for index in range(seeds):
        seed = common.CALIBRATOR_SEED_BASE + index
        if model_path(seed=seed).exists() and loss_path(seed=seed).exists() and not force:
            print(f"seed {seed}: stored, skipping", flush=True)
            continue
        spent = cpu_seconds_logged()
        if spent >= common.CPU_HOURS_STOP * 3600.0:
            print("the CPU stop line is reached; stopping before the next fit", flush=True)
            sys.exit(common.CPU_STOP_EXIT_CODE)
        job_start = time.time()
        seed_fit = fit_seed(
            modules=modules, fold_rows=fold_rows, fold=RELEASE_FOLD, index=index, epochs=epochs
        )
        save_seed(seed=seed, fit=seed_fit, summary=summary)
        log_time(job=f"fit calibrator {seed}", start=job_start, end=time.time())
        print(
            f"seed {seed}: best epoch {seed_fit.fitted.history['best_epoch']}, "
            f"{time.time() - job_start:.0f} s, notes {seed_fit.notes}",
            flush=True,
        )
    removed = stored_zero_rows_removed(
        seeds=[common.CALIBRATOR_SEED_BASE + i for i in range(seeds)]
    )
    if removed is not None:
        summary["zero_rows_removed"] = removed
    write_json(payload=summary, path=SUMMARY_PATH)
    print(json.dumps(summary, indent=2, default=str), flush=True)


def parse_args() -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--gate", action="store_true", help="Run the calibrator gate only.")
    parser.add_argument("--seeds", type=int, default=common.CALIBRATOR_SEEDS)
    parser.add_argument("--epochs", type=int, default=None, help="Default: 807's maximum.")
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    parser.add_argument("--from-month", default="2024-10", help="First origin month, YYYY-MM.")
    parser.add_argument("--force", action="store_true", help="Refit seeds whose state exists.")
    return parser.parse_args()


def main() -> None:
    """Run the gate or the release fit."""
    args = parse_args()
    modules = load_807()
    epochs = args.epochs if args.epochs is not None else modules.calibrator.MAX_EPOCHS
    from_month = date.fromisoformat(f"{args.from_month}-01")
    if args.gate:
        if not run_gate(modules=modules, epochs=epochs, sites=args.sites, from_month=from_month):
            msg = "the calibrator gate failed: the fresh seed table differs from experiment 807's"
            raise RuntimeError(msg)
        return
    fit_release(
        modules=modules,
        seeds=args.seeds,
        epochs=epochs,
        sites=args.sites,
        from_month=from_month,
        force=args.force,
    )


if __name__ == "__main__":
    guarded_main(main)
