# ruff: noqa: E501, PLR0915, PT018
"""Experiment 752: score the arms R1, TH, and THP and map the readings to a verdict.

The scorer also runs the two-level bootstrap.

README. The scorer reads each arm's stored forecasts (`arms/k1_<ARM>_sp1/work/fits/P5/<month>_d0_s<seed>.parquet`,
keyed by the network's 09:00 origin), relabels them to the 12:00 contract through
`e00667_export.contract_rows`, and scores them against the cleaned power in points of capacity, as
experiment 735's scorer does. It relies on `e00667_export`, `e00668_score_lib` (the grid, the cleaned
power, the quantile levels), `e00668_slices_primaries` (the load-shift scenarios), `studies.pv_physics`
(the sun's elevation), and `studies.eval_protocol.slices` (the cold-night and winter constants).
PYTHONPATH: source `ml-experiments/00524*/env.sh`. Run under a memory cap on the experiment's cores.
Usage: `--stage cells|contrasts|curtail|corr|all`, `--smoke`, `--gate`, `--replicate`.

**One fit is scored at a time.** The `cells` stage reads one fit and writes the sums of the 11-quantile
CRPS (twice the mean pinball loss, in points of capacity), the absolute error of the median, the signed
error of the median (median minus actual), the pinball loss and the coverage at q01, q05, q95, and
q99, the median minus the forecast mean, and the mean absolute half-hour change of the median, per
Primary, local valid date, lead day, and cold-night flag, to `scores/cells/<arm>/<month>_s<seed>.parquet`.
A second file under `scores/scn/` holds the sums of the load-shift scenarios. Every slice and
bootstrap reading afterwards works on those sums. A cell file is current when its stamp (the sha256
of the fits file and `CELLS_VERSION`) equals the fit's.

**Slices.** Cold nights are the demand-v2 slice: the sun more than 5 degrees below the horizon (at
the middle of the half-hour) and the ERA5 temperature at 3 degrees C or below. Winter is a local
valid date in December to February. The day flags come from each Primary's ERA5 daily mean (`tmean`)
by local date: a cold day has `tmean` at or below 3 degrees C; cold-snap onset is the first 3 days
of a run of at least 3 cold days; a long cold snap is every day of a run of at least 5 cold days; an
unusually cold day has `tmean` at least 3 K below the mean of the climatology `C` over the same
half-hours.

**The unit of the interval is the fit.** The two-level bootstrap draws refit months with
replacement, then each drawn month's seeds with replacement among the seeds that month has (9 or 3),
then the 7-day blocks of valid dates with replacement inside each drawn month (the same blocks for
every seed). A reading is the paired difference of CRPS, arm minus reference, pooled over all draws
as a ratio of sums, days 1 to 10, valid times before 2026-07-01, 20,000 draws.

**Rules fixed by the plan.** The family has 6 readings at 99.17% (C1, C2, C3 at each metering
group). A gain needs an interval wholly below zero, an estimate of at most -0.02, a negative
seed-mean difference in at least two thirds of the refit months that hold the slice, and a negative
difference in at least two thirds of the fits. The placebo reading is THP minus R1 on cold nights at
95%. The no-harm condition is TH minus R1 on all rows, a 95% interval not wholly above zero.
`verdict` applies rules 1 to 6 of the plan. The winter 2024-25 replicate (`--replicate`) is
descriptive and has no verdict.

The replay gate (`--gate`) compares the R1 forecast of `<root>/gate` at 2026-02, seed 0, with
experiment 704's stored `drop` forecast, quantile by quantile in fractions of capacity, at 1e-5.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00752_arms as arms_table
import e00752_features as f
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

NAME: Final = f.SLUG
ROOT: Final[Path] = Path(
    os.environ.get("R752") or os.environ.get("E00677_ROOT") or ML_EXPERIMENTS_DATA_DIR / NAME
)
assert "00752" in str(ROOT) and "00677" not in str(ROOT), ROOT
SMOKE_ROOT: Final[Path] = (
    Path(__file__).resolve().parents[2] / ".claude" / "scratch" / "e752_smoke" / "00752-smoke"
)
STORED_704: Final[Path] = (
    next(ML_EXPERIMENTS_DATA_DIR.glob("00704-*"))
    / "arms"
    / "drop"
    / "arms"
    / "k1_5w_sp1"
    / "work"
    / "fits"
    / "P5"
)
ARMS: Final = arms_table.ARMS
MONTHS: Final = arms_table.PRIMARY_MONTHS
REPLICATE: Final = arms_table.REPLICATE_MONTHS
GATE_TOLERANCE: Final = 1e-5
GATE_EXIT_CODE: Final = 22
CELLS_VERSION: Final = "3"
N_BOOT: Final = 20_000
CHUNK: Final = 2_000
FAMILY_LEVEL: Final = 1.0 - 0.05 / 6
"""99.17%: 95% with a Bonferroni correction over the 6 readings of the family."""
PLAIN_LEVEL: Final = 0.95
MIN_GAIN: Final = 0.02
NOT_SUPPORTED_BAND: Final = 0.09
TWO_THIRDS: Final = 2.0 / 3.0
LEAD_FIRST_DAY, LEAD_LAST_DAY, LEAD_DAY_MAX = 1, 10, 14
BLOCK_DAYS: Final = 7
THIN_DATES: Final = 20
HOLDOUT_US: Final = int(arms_table.HOLDOUT_FIRST_DAY.timestamp() * 1e6)
SUM_COLUMNS: Final = (
    "crps", "mae", "signed", "pin01", "pin05", "pin95", "pin99", "cov01", "cov05", "cov95", "cov99",
    "gap", "smooth", "tsmooth", "edge", "edge2", "away2", "twcrps",
)  # fmt: skip
STEP_COLUMNS: Final = ("smooth", "tsmooth", "edge", "edge2", "away2", "twcrps")
"""Sum columns whose mean divides by their own count (`nsm`, `nsm`, `nedge`, `nedge`, `naway`, `ntw`), not by the rows."""
CORRELATION_MAX: Final = 0.999
"""The smoke test fails when any column of TH correlates with its THP placebo above this."""
EDGE_MAX_LEAD_H: Final = 135.0
"""The window-edge statistics count edges at leads up to this many hours, inside the range where the ENS windows are 3 hours wide."""
KEY_COLUMNS: Final = ("m", "seed", "primary", "vday", "lead_day", "night")
GROUPS_OF_LABELS: Final = {"six signed-MW": f.SIX_SIGNED, "eight MVA-only": f.EIGHT_MVA}
SHORT_HISTORY_LABELS: Final = ("D15", "D18")
CUT_START_US: Final = int(datetime(2025, 3, 1, tzinfo=UTC).timestamp() * 1e6)
SCENARIO_SETS: Final = ("event table, over 7 days, 2 units or more", "verified transfer")
EPOCH_ORDINAL: Final = datetime(1970, 1, 1, tzinfo=UTC).toordinal()


# ----------------------------------------------------------------------------- context


@dataclass
class Context:
    """The cleaned power, capacities, day flags, and sun elevation that every fit's scoring reads."""

    ids: list[int]
    cap: np.ndarray
    primary_of_row: np.ndarray
    row_of_tsid: np.ndarray
    grid: np.ndarray
    labels: list[str]
    cold_night: np.ndarray
    """(Primaries, feature grid) bool: sun below -5 degrees and ERA5 at or below 3 degrees C."""
    day: pl.DataFrame
    """One row per Primary and local date: `tmean`, `tmin`, `anom`, `cold`, `onset`, `long`, `unusual`."""
    tw_threshold: np.ndarray
    """Each Primary row's twCRPS threshold in points of capacity (NaN where it has under 12 months of readings)."""

    def padded_grid(self, *, last: int) -> np.ndarray:
        """Return the cleaned grid, padded with NaN to at least `last + 1` half-hours."""
        if last < self.grid.shape[1]:
            return self.grid
        return np.pad(
            self.grid, ((0, 0), (0, last + 1 - self.grid.shape[1])), constant_values=np.nan
        )


def sun_elevation(*, lat_lon: list[tuple[float, float]]) -> np.ndarray:
    """Return the sun's elevation in degrees at the middle of each grid half-hour, per Primary."""
    from studies.pv_physics import solar_position

    stamps = f.grid_times() - timedelta(minutes=15)
    out = np.empty((len(lat_lon), len(stamps)), dtype=np.float32)
    for k, (lat, lon) in enumerate(lat_lon):
        zenith, _ = solar_position(stamps=stamps, latitude=lat, longitude=lon)
        out[k] = 90.0 - zenith
    return out


def day_table(*, era5: np.ndarray, clim: np.ndarray, cal: f.Calendar) -> pl.DataFrame:
    """Return the per-Primary, per-local-date temperature summary and the cold-snap flags."""
    from studies.eval_protocol.slices import COLD_NIGHT_MAX_TEMPERATURE_C

    codes = cal.day_code
    parts = []
    for k in range(era5.shape[0]):
        frame = pl.DataFrame({"vday": codes.astype(np.int32), "t": era5[k], "c": clim[k]}).group_by("vday", maintain_order=True).agg(
            tmean=pl.col("t").mean(), tmin=pl.col("t").min(), cmean=pl.col("c").mean(), n=pl.len(),
        )  # fmt: skip
        frame = frame.filter(pl.col("n") >= 40).with_columns(primary=pl.lit(k, pl.Int8))
        cold = (frame["tmean"].to_numpy() <= COLD_NIGHT_MAX_TEMPERATURE_C) & np.isfinite(
            frame["tmean"].to_numpy()
        )
        v = frame["vday"].to_numpy()
        run_start = np.r_[True, (~cold[1:]) | (~cold[:-1]) | (np.diff(v) != 1)]
        run_id = np.cumsum(run_start)
        onset = np.zeros(len(v), dtype=bool)
        long = np.zeros(len(v), dtype=bool)
        for rid in np.unique(run_id[cold]):
            idx = np.flatnonzero((run_id == rid) & cold)
            if len(idx) >= 3:
                onset[idx[:3]] = True
            if len(idx) >= 5:
                long[idx] = True
        parts.append(
            frame.with_columns(
                anom=pl.col("tmean") - pl.col("cmean"),
                cold=pl.Series(cold),
                onset=pl.Series(onset),
                long=pl.Series(long),
            ).with_columns(unusual=pl.col("anom") <= -3.0)
        )
    return pl.concat(parts).drop("n")


def tw_thresholds(*, grid: np.ndarray, cap: np.ndarray, before: datetime) -> np.ndarray:
    """Return each row's twCRPS threshold (`studies.eval_protocol.metrics`), in points.

    The threshold is the 95th percentile of the row's power before `before`. It is NaN where the
    first reading is under `MIN_HISTORY_MONTHS` months before `before`, as in
    `metrics.twcrps_thresholds`.
    """
    import e00668_score_lib as lib  # ty: ignore[unresolved-import]
    from studies.eval_protocol import metrics

    total = before.year * 12 + before.month - 1 - metrics.MIN_HISTORY_MONTHS
    needed = datetime(total // 12, total % 12 + 1, 1, tzinfo=UTC)
    cut = int(lib.grid_index(times=pl.Series([before]))[0])
    needed_idx = int(lib.grid_index(times=pl.Series([needed]))[0])
    out = np.full(grid.shape[0], np.nan)
    for i in range(grid.shape[0]):
        seen = grid[i, :cut]
        finite = np.flatnonzero(np.isfinite(seen))
        if len(finite) and finite[0] <= needed_idx:
            out[i] = np.quantile(seen[finite] / cap[i] * 100.0, metrics.TW_THRESHOLD_QUANTILE)
    return out


FIRST_REFIT: Final = arms_table.month_start(month=arms_table.PRIMARY_MONTHS[0])


def make_context(*, before: datetime = FIRST_REFIT) -> Context:
    """Load the cleaned power, the capacities, the day flags, and the cold-night grid once.

    Args:
        before: The twCRPS thresholds use only power before this time (the first refit month).

    Returns:
        The context that the scoring functions share.
    """
    import e00668_score_lib as lib  # ty: ignore[unresolved-import]
    from studies.eval_protocol.slices import COLD_NIGHT_MAX_TEMPERATURE_C, NIGHT_ELEVATION_DEG

    table = f.primaries()
    tsids = table["time_series_id"].to_list()
    labels = table["d_label"].to_list()
    ids = sorted(tsids)
    capacity = pl.read_parquet(lib.FOLDER / "series_capacity.parquet")
    cap = (
        capacity.filter(pl.col("time_series_id").is_in(ids))
        .sort("time_series_id")["capacity"]
        .to_numpy()
        .astype(np.float64)
    )
    primary_of = dict(zip(tsids, table["primary_index"].to_list(), strict=True))
    row_of = np.full(256, -1, dtype=np.int64)
    for i, t in enumerate(ids):
        row_of[t] = i
    grid = lib.cleaned_grid(ids=ids)
    cut = int(lib.grid_index(times=pl.Series([datetime(2025, 3, 1, tzinfo=UTC)]))[0])
    for i, t in enumerate(ids):
        if (
            labels[tsids.index(t)] in SHORT_HISTORY_LABELS
        ):  # D15 and D18: the cleaned power is not trusted before 2025-03-01
            grid[i, :cut] = np.nan
    import json as _json

    payload = _json.loads(f.PRIMARIES_JSON.read_text())["primaries"]
    by_index = sorted(payload, key=lambda p: p["primary_index"])
    elevation = sun_elevation(lat_lon=[(p["latitude"], p["longitude"]) for p in by_index])
    era5 = f.load_era5()
    cold_night = (elevation < NIGHT_ELEVATION_DEG) & (
        np.nan_to_num(era5, nan=np.inf) <= COLD_NIGHT_MAX_TEMPERATURE_C
    )
    cal = f.calendar()
    clim = f.climatology_on_grid(table=f.load_climatology())
    return Context(
        ids=ids, cap=cap, primary_of_row=np.asarray([primary_of[t] for t in ids], dtype=np.int64), row_of_tsid=row_of,
        grid=grid, labels=labels, cold_night=cold_night, day=day_table(era5=era5, clim=clim, cal=cal),
        tw_threshold=tw_thresholds(grid=grid, cap=cap, before=before),
    )  # fmt: skip


def times_of_grid(*, n: int) -> pl.Series:
    """Return the UTC half-hour stamps of the first `n` points of the scoring grid."""
    return pl.datetime_range(
        f.GRID_START,
        f.GRID_START + timedelta(minutes=30 * (n - 1)),
        interval="30m",
        time_zone="UTC",
        eager=True,
    )


_DROPPED: dict[str, pl.DataFrame] = {}


def substation_zero_half_hours() -> pl.DataFrame:
    """Return the (`time_series_id`, `valid_time`) pairs that the backtest's ground-truth file drops as `substation_zero`."""
    import e00668_score_lib as lib  # ty: ignore[unresolved-import]

    if "gt" not in _DROPPED:
        _DROPPED["gt"] = (
            pl.read_parquet(lib.FOLDER / "ground_truth_primaries.parquet")
            .filter(pl.col("drop_reason") == "substation_zero")
            .select(pl.col("time_series_id").cast(pl.Int64), "valid_time")
            .unique()
        )
    return _DROPPED["gt"]


def mean_weights() -> np.ndarray:
    """Return the midpoint-rule weights that turn the 11 quantiles into the forecast mean."""
    import e00668_score_lib as lib  # ty: ignore[unresolved-import]

    taus = np.asarray(lib.TAUS)
    edges = np.concatenate([[0.0], (taus[1:] + taus[:-1]) / 2, [1.0]])
    return np.diff(edges)


def contract_from_fit(*, path: Path) -> pl.DataFrame:
    """Read one fits file and return its contract rows (12:00 origins, MW)."""
    import e00667_export as x667  # ty: ignore[unresolved-import]

    raw = pl.read_parquet(path, columns=[*x667.KEYS, *x667.QCOLS])
    assert raw.height == raw.unique(list(x667.KEYS)).height, ("duplicate keys", path)
    try:
        return x667.contract_rows(mean=raw.sort(list(x667.KEYS)))
    except AssertionError:
        return _contract_rows_complete_only(x667=x667, raw=raw)


def _contract_rows_complete_only(*, x667: Any, raw: pl.DataFrame) -> pl.DataFrame:
    """Return the contract rows, dropping the origins that lack a full 14-day horizon.

    The winter 2024-25 replicate rows come from experiment 707's back-fill, whose runs end before the
    14 days are complete for some origins (the days around a missing run). Experiment 667's
    `contract_rows` asserts every origin has all half-hours; this copy of its source replaces that
    assertion with a filter that keeps the complete origins, and prints how many origins it dropped.
    The primary months never reach this function, because their forecasts all pass the assertion.
    """
    import inspect

    source = inspect.getsource(x667.contract_rows)
    marker = "    assert per == [HALF_HOURS], per\n"
    assert marker in source
    keep = (
        "    keys = ['time_series_id', 'power_fcst_init_time']\n"
        "    full = out.group_by(keys).len().filter(pl.col('len') == HALF_HOURS).select(keys)\n"
        "    n_drop = out.select(keys).unique().height - full.height\n"
        "    print('replicate: origins dropped for an incomplete 14-day horizon:', n_drop)\n"
        "    out = out.join(full, on=keys, how='semi')\n"
    )
    source = source.replace(marker, keep)
    source16 = 'assert out["time_series_id"].n_unique() == 16\n'
    assert source16 in source
    source = source.replace(
        source16,
        'assert out["time_series_id"].n_unique() >= 14  # D15 and D18 are cut before 2025-03-01\n',
    )
    namespace = dict(vars(x667))
    exec(compile(source, "contract_rows_complete_only", "exec"), namespace)  # noqa: S102
    return namespace["contract_rows"](mean=raw.sort(list(x667.KEYS)))


def fit_path(*, root: Path, arm: str, month: str, seed: int) -> Path:
    """Return the fits file of one arm, refit month, and seed."""
    return root / "arms" / f"k1_{arm}_sp1" / "work" / "fits" / "P5" / f"{month}_d0_s{seed}.parquet"


def cell_path(*, arm: str, month: str, seed: int, kind: str = "cells") -> Path:
    """Return the cells file of one fit (`cells` or `scn`)."""
    return ROOT / "scores" / kind / arm / f"{month}_s{seed}.parquet"


def sha256_file(*, path: Path) -> str:
    """Return the sha256 of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def stamp_of(*, arm: str, month: str, seed: int) -> dict[str, str] | None:
    """Return what a cell file must record to be current, or None if the fit does not exist."""
    path = fit_path(root=ROOT, arm=arm, month=month, seed=seed)
    if not path.exists():
        return None
    return {"input": sha256_file(path=path), "version": CELLS_VERSION}


def cell_is_current(*, out: Path, stamp: dict[str, str]) -> bool:
    """Return True when the cell file and its stamp exist and the stamp equals the current one."""
    sp = out.with_suffix(".stamp.json")
    return out.exists() and sp.exists() and json.loads(sp.read_text()) == stamp


def write_cells(*, cells: pl.DataFrame, out: Path, stamp: dict[str, str]) -> None:
    """Write a cell file and then its stamp, each through a temporary file and a rename."""
    out.parent.mkdir(parents=True, exist_ok=True)
    sp = out.with_suffix(".stamp.json")
    sp.unlink(missing_ok=True)
    tmp = out.with_suffix(".tmp")
    cells.write_parquet(tmp)
    tmp.rename(out)
    stmp = sp.with_suffix(".tmp")
    stmp.write_text(json.dumps(stamp))
    stmp.rename(sp)


# ----------------------------------------------------------------------------- cells


def write_text_atomic(*, path: Path, text: str) -> None:
    """Write a text file through a temporary file and a rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.rename(path)


def write_csv_atomic(*, frame: pl.DataFrame, path: Path) -> None:
    """Write a CSV file through a temporary file and a rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    frame.write_csv(tmp)
    tmp.rename(path)


def cells_from_contract(*, rows: pl.DataFrame, ctx: Context, month_index: int, scenarios: dict[str, pl.DataFrame] | None) -> tuple[pl.DataFrame, pl.DataFrame, dict]:  # fmt: skip
    """Return the sums per Primary, local date, lead day, and cold-night flag.

    Also return the scenario sums and the row counts.
    """
    import e00668_score_lib as lib  # ty: ignore[unresolved-import]

    taus = np.asarray(lib.TAUS)
    rows = rows.filter(pl.col("valid_time").dt.epoch("us") < HOLDOUT_US)
    row = ctx.row_of_tsid[rows["time_series_id"].to_numpy().astype(np.int64)]
    assert (row >= 0).all()
    vidx = lib.grid_index(times=rows["valid_time"])
    oidx = lib.grid_index(times=rows["power_fcst_init_time"])
    grid = ctx.padded_grid(last=int(vidx.max()))
    lead_h = (vidx - oidx) / 2.0
    scale = 100.0 / ctx.cap[row]
    q = rows.select(lib.QCOLS).to_numpy().astype(np.float64) * scale[:, None]
    y = grid[row, vidx] * scale
    ok = np.isfinite(y) & np.isfinite(q).all(axis=1)
    counts = {"rows": len(y), "scored": int(ok.sum()), "no_truth": int((~np.isfinite(y)).sum())}
    no_truth = (
        pl.DataFrame(
            {
                "time_series_id": rows["time_series_id"].cast(pl.Int64),
                "valid_time": rows["valid_time"],
            }
        )
        .filter(pl.Series(~np.isfinite(y)))
        .unique()
    )
    counts["no_truth_half_hours"] = no_truth.height
    counts["substation_zero_half_hours"] = no_truth.join(
        substation_zero_half_hours(), on=["time_series_id", "valid_time"], how="semi"
    ).height
    # (the dropped half-hours of this fold: unique series and valid times without a reading, and those the ground-truth file drops as `substation_zero`)
    sel = np.flatnonzero(ok)
    q, y, lead_h, row, vidx, oidx = q[sel], y[sel], lead_h[sel], row[sel], vidx[sel], oidx[sel]
    stamp_us = rows["valid_time"].dt.epoch("us").to_numpy()[sel]
    fgrid = ((stamp_us - f.GRID_US) // f.STEP_US).astype(np.int64)
    primary = ctx.primary_of_row[row]
    cal = f.calendar()
    d = y[:, None] - q
    pin = np.maximum(taus * d, (taus - 1.0) * d)
    signed = q[:, 5] - y
    # mean absolute half-hour change of the median inside a forecast: rows are sorted by series, origin, valid time
    step = np.r_[np.nan, np.abs(np.diff(q[:, 5]))]
    same = np.r_[
        False, (row[1:] == row[:-1]) & (oidx[1:] == oidx[:-1]) & (vidx[1:] - vidx[:-1] == 1)
    ]
    smooth = np.where(same, step, 0.0)
    tstep = np.r_[np.nan, np.abs(np.diff(y))]
    tsmooth = np.where(same, tstep, 0.0)
    # window-edge step: the excess jump of the median across an ENS window edge over the mean jump across the two neighbouring half-hours.
    # An edge lies between the stamps at hh:00 with hh a multiple of 3 and the next half-hour (period-end stamps), at leads up to `EDGE_MAX_LEAD_H` hours.
    into = np.where(same, step, np.nan)
    before_step = np.r_[np.nan, into[:-1]]
    after_step = np.r_[into[1:], np.nan]
    earlier_us = np.r_[0, stamp_us[:-1]]
    at_edge = (
        same
        & ((earlier_us // 3_600_000_000) % 3 == 0)
        & ((earlier_us // 60_000_000) % 60 == 0)
        & (lead_h <= EDGE_MAX_LEAD_H)
    )
    excess = into - 0.5 * (before_step + after_step)
    edge_ok = at_edge & np.isfinite(excess)
    # second difference: |step into this stamp - step into the previous stamp|, at edges and, as the comparison, at steps away from edges
    second = np.abs(into - before_step)
    away_ok = same & ~at_edge & (lead_h <= EDGE_MAX_LEAD_H) & np.isfinite(second)
    # twCRPS: the quantile score after max(x, threshold), the threshold being each Primary's 95th percentile of earlier power
    from studies.eval_protocol import metrics

    threshold = ctx.tw_threshold[row]
    tw_ok = np.isfinite(threshold)
    tw = np.where(
        tw_ok,
        metrics.tail_weighted_score(actual=y, quantiles=q, threshold=np.nan_to_num(threshold)),
        0.0,
    )
    frame = pl.DataFrame(
        {
            "primary": primary.astype(np.int8),
            "vday": cal.day_code[fgrid].astype(np.int32),
            "lead_day": np.clip(np.ceil(lead_h / 24.0), 0, LEAD_DAY_MAX).astype(np.int8),
            "night": ctx.cold_night[primary, fgrid].astype(np.int8),
            "crps": 2.0 * pin.mean(axis=1),
            "mae": np.abs(y - q[:, 5]),
            "signed": signed,
            "pin01": pin[:, 0], "pin05": pin[:, 1], "pin95": pin[:, 9], "pin99": pin[:, 10],
            "cov01": (y <= q[:, 0]).astype(np.float64), "cov05": (y <= q[:, 1]).astype(np.float64),
            "cov95": (y <= q[:, 9]).astype(np.float64), "cov99": (y <= q[:, 10]).astype(np.float64),
            "gap": q[:, 5] - q @ mean_weights(),
            "smooth": smooth,
            "tsmooth": tsmooth,
            "edge": np.where(edge_ok, excess, 0.0),
            "edge2": np.where(edge_ok, second, 0.0),
            "away2": np.where(away_ok, second, 0.0),
            "naway": away_ok.astype(np.int32),
            "twcrps": tw,
            "nsm": same.astype(np.int32),
            "nedge": edge_ok.astype(np.int32),
            "ntw": tw_ok.astype(np.int32),
            "chk": (oidx + 7 * vidx).astype(np.int64),
        }
    )  # fmt: skip
    cells = (
        frame.group_by("primary", "vday", "lead_day", "night")
        .agg(
            pl.len().cast(pl.Int32).alias("n"),
            pl.col("nsm").sum(),
            pl.col("nedge").sum(),
            pl.col("naway").sum(),
            pl.col("ntw").sum(),
            pl.col("chk").sum(),
            *[pl.col(c).sum() for c in SUM_COLUMNS],
        )
        .sort("primary", "vday", "lead_day", "night")
        .with_columns(m=pl.lit(month_index, pl.Int8))
    )
    scn_cells = pl.DataFrame()
    if scenarios:
        import e00668_slices_primaries as s668  # ty: ignore[unresolved-import]

        labels = np.asarray(ctx.labels)[primary]
        small = pl.DataFrame({"label": labels, "valid_idx": vidx})
        parts = []
        for set_name in SCENARIO_SETS:
            for part, mask in s668.masks(rows=small, events=scenarios[set_name]).items():
                sub = frame.filter(
                    pl.Series(mask)
                    & (pl.col("lead_day") >= LEAD_FIRST_DAY)
                    & (pl.col("lead_day") <= LEAD_LAST_DAY)
                )
                parts.append(
                    sub.group_by("primary", "vday", "lead_day")
                    .agg(
                        pl.len().cast(pl.Int32).alias("n"),
                        pl.col("chk").sum(),
                        pl.col("crps").sum(),
                        pl.col("mae").sum(),
                    )
                    .with_columns(
                        scn=pl.lit(f"{set_name} | {part}"), m=pl.lit(month_index, pl.Int8)
                    )
                )
        scn_cells = pl.concat(parts).sort("scn", "primary", "vday", "lead_day")
    return cells, scn_cells, counts


def load_scenarios() -> dict[str, pl.DataFrame] | None:
    """Return experiment 668's event sets for the load-shift scenarios, or None if its tables are absent."""
    try:
        import e00668_slices_primaries as s668  # ty: ignore[unresolved-import]

        site = pl.read_csv(next(s668.R.glob("00521-*/site_map.csv"))).sort("primary")
        sets = s668.event_sets(site=site)
        return {k: sets[k] for k in SCENARIO_SETS if k in sets}
    except (StopIteration, ImportError, FileNotFoundError) as error:
        print("load-shift scenarios unavailable:", error, flush=True)
        return None


def stage_cells(*, arms: list[str], months: tuple[str, ...]) -> None:
    """Write the cells of every fit that exists and has no current cell file, one fit at a time."""
    ctx = make_context(before=arms_table.month_start(month=months[0]))
    scenarios = load_scenarios()
    count_rows = []
    for arm in arms:
        for mi, month in enumerate(months):
            for seed in arms_table.seeds_for(month=month):
                out = cell_path(arm=arm, month=month, seed=seed)
                stamp = stamp_of(arm=arm, month=month, seed=seed)
                if stamp is None or cell_is_current(out=out, stamp=stamp):
                    continue
                rows = contract_from_fit(path=fit_path(root=ROOT, arm=arm, month=month, seed=seed))
                cells, scn, counts = cells_from_contract(
                    rows=rows, ctx=ctx, month_index=mi, scenarios=scenarios
                )
                write_cells(cells=cells, out=out, stamp=stamp)
                if scn.height:
                    write_cells(
                        cells=scn,
                        out=cell_path(arm=arm, month=month, seed=seed, kind="scn"),
                        stamp=stamp,
                    )
                count_rows.append({"arm": arm, "month": month, "seed": seed, **counts})
                print("cells", arm, month, seed, counts, flush=True)
    if count_rows:
        path = ROOT / "scores" / "row_counts.csv"
        new = pl.DataFrame(count_rows)
        if path.exists():
            new = pl.concat([pl.read_csv(path), new], how="diagonal_relaxed").unique(
                ["arm", "month", "seed"], keep="last"
            )
        write_csv_atomic(frame=new.sort("arm", "month", "seed"), path=path)


def load_arm(*, arm: str, months: tuple[str, ...], kind: str = "cells") -> pl.DataFrame | None:
    """Return an arm's cells for the months, or None if any fit lacks a current cell file (the names are printed)."""
    parts, missing = [], []
    for mi, month in enumerate(months):
        for seed in arms_table.seeds_for(month=month):
            path = cell_path(arm=arm, month=month, seed=seed, kind=kind)
            stamp = stamp_of(arm=arm, month=month, seed=seed) if path.exists() else None
            if stamp is None or not cell_is_current(out=path, stamp=stamp):
                missing.append(f"{month}_s{seed}")
                continue
            parts.append(
                pl.read_parquet(path).with_columns(
                    seed=pl.lit(seed, pl.Int8), m=pl.lit(mi, pl.Int8)
                )
            )
    if missing:
        print(f"arm {arm}: no current {kind} for {len(missing)} fits: {missing[:6]}...", flush=True)
        return None
    return pl.concat(parts)


# ----------------------------------------------------------------------------- pairs and the bootstrap


@dataclass
class Pair:
    """Two arms' cells joined on their keys, with the sum differences, the day flags, and the seed table."""

    frame: pl.DataFrame
    name: str
    reference: str
    months: tuple[str, ...]
    seeds: np.ndarray
    """Seeds of each month (the count)."""


def make_pair(*, a: pl.DataFrame, b: pl.DataFrame, name: str, reference: str, ctx: Context, months: tuple[str, ...], keys: tuple[str, ...] = KEY_COLUMNS) -> Pair:  # fmt: skip
    """Join two arms' cells on their keys and keep the cells that hold the same rows in both arms."""
    joined = a.join(b, on=list(keys), how="inner", suffix="_ref", validate="1:1")
    same = (joined["n"] == joined["n_ref"]) & (joined["chk"] == joined["chk_ref"])
    joined = joined.filter(same)
    rows_a, rows_b, rows_p = int(a["n"].sum()), int(b["n"].sum()), int(joined["n"].sum())
    print(
        f"pair {name} - {reference}: {joined.height} cells paired, unpaired rows {rows_a - rows_p} and {rows_b - rows_p}",
        flush=True,
    )
    assert (
        joined.height and rows_a - rows_p <= 0.02 * rows_a and rows_b - rows_p <= 0.02 * rows_b
    ), "too many rows differ between the arms"
    value_cols = [c for c in SUM_COLUMNS if c in a.columns]
    frame = joined.select(
        *keys, "n", *[(pl.col(c) - pl.col(f"{c}_ref")).alias(f"d_{c}") for c in value_cols],
        *[pl.col(c).alias(f"a_{c}") for c in value_cols], *[pl.col(f"{c}_ref").alias(f"b_{c}") for c in value_cols],
    ).join(ctx.day, on=["primary", "vday"], how="left", validate="m:1").sort(*keys)  # fmt: skip
    return Pair(
        frame=frame,
        name=name,
        reference=reference,
        months=months,
        seeds=np.asarray([len(arms_table.seeds_for(month=m)) for m in months]),
    )


def slice_masks(*, pair: Pair, ctx: Context) -> dict[str, np.ndarray]:
    """Return the boolean mask of each slice over the pair's cells (days 1 to 10 only)."""
    fr = pair.frame
    lead = fr["lead_day"].to_numpy()
    base = (lead >= LEAD_FIRST_DAY) & (lead <= LEAD_LAST_DAY)
    vday = fr["vday"].to_numpy()
    dates = [datetime.fromordinal(int(v) + EPOCH_ORDINAL) for v in np.unique(vday)]
    month_of = dict(zip(np.unique(vday).tolist(), [d.month for d in dates], strict=True))
    month = np.asarray([month_of[int(v)] for v in vday])
    flag = lambda c: np.nan_to_num(fr[c].to_numpy().astype(np.float64), nan=0.0) > 0  # noqa: E731
    night = fr["night"].to_numpy() == 1
    primary = fr["primary"].to_numpy()
    out = {
        "all rows": base,
        "cold nights": base & night,
        "winter": base & np.isin(month, (12, 1, 2)),
        "cold-snap onset": base & flag("onset"),
        "long cold snaps": base & flag("long"),
        "unusually cold days": base & flag("unusual"),
        "cold days": base & flag("cold"),
    }
    out["_primary"] = primary  # type: ignore[assignment]
    return out


def gather(
    *, pair: Pair, mask: np.ndarray, column: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (D, N, n_blocks): sums of `column` and of the row counts per (month, seed, 7-day block)."""
    fr = pair.frame
    m_all = fr["m"].to_numpy().astype(np.int64)
    v_all = fr["vday"].to_numpy().astype(np.int64)
    n_months = len(pair.months)
    n_seed = int(pair.seeds.max())
    block_all = np.zeros(len(m_all), dtype=np.int64)
    n_blocks = np.zeros(n_months, dtype=np.int64)
    for mm in np.unique(m_all[mask]):
        sel = mask & (m_all == mm)
        _, inv = np.unique(v_all[sel] // BLOCK_DAYS, return_inverse=True)
        block_all[sel] = inv
        n_blocks[mm] = inv.max() + 1
    width = int(max(n_blocks.max(), 1))
    index = (
        m_all[mask] * n_seed + fr["seed"].to_numpy().astype(np.int64)[mask]
    ) * width + block_all[mask]
    size = n_months * n_seed * width
    d = np.bincount(index, weights=fr[column].to_numpy()[mask], minlength=size).reshape(
        n_months, n_seed, width
    )
    n = np.bincount(
        index, weights=fr["n"].to_numpy().astype(np.float64)[mask], minlength=size
    ).reshape(n_months, n_seed, width)
    return d, n, n_blocks


def bootstrap_draws(*, d: np.ndarray, n: np.ndarray, n_blocks: np.ndarray, pair: Pair, rng: np.random.Generator, month_ok: np.ndarray) -> np.ndarray:  # fmt: skip
    """Return the bootstrap draws of the pooled difference (months, then seeds inside a month, then blocks)."""
    months = np.flatnonzero(month_ok)
    n_m, n_s, width = len(months), d.shape[1], d.shape[2]
    seeds_per = pair.seeds
    sums_d, sums_n = np.zeros(N_BOOT), np.zeros(N_BOOT)
    for start in range(0, N_BOOT, CHUNK):
        k = min(CHUNK, N_BOOT - start)
        mk = months[rng.integers(0, n_m, size=(k, n_m))]
        sk = rng.integers(0, np.maximum(seeds_per[mk], 1)[:, :, None], size=(k, n_m, n_s))
        use_s = np.arange(n_s)[None, None, :] < seeds_per[mk][:, :, None]
        nb = n_blocks[mk]
        bk = np.minimum(
            (rng.random((k, n_m, width)) * np.maximum(nb, 1)[:, :, None]).astype(np.int64),
            width - 1,
        )
        use_b = np.arange(width)[None, None, :] < nb[:, :, None]
        idx = (mk[:, :, None, None], sk[:, :, :, None], bk[:, :, None, :])
        mask = use_s[:, :, :, None] & use_b[:, :, None, :]
        sums_d[start : start + k] = (d[idx] * mask).sum(axis=(1, 2, 3))
        sums_n[start : start + k] = (n[idx] * mask).sum(axis=(1, 2, 3))
    return sums_d[sums_n > 0] / sums_n[sums_n > 0]


def rng_for(*, name: str) -> np.random.Generator:
    """Return a generator seeded by 752 and the reading's name, so no reading depends on another."""
    return np.random.default_rng([752, zlib.crc32(name.encode())])


def reading(*, pair: Pair, mask: np.ndarray, name: str, level: float, column: str = "d_crps", one_sided: bool = False) -> dict[str, Any]:  # fmt: skip
    """Return one reading: the pooled paired difference of a column, its interval, and the sign counts."""
    d, n, n_blocks = gather(pair=pair, mask=mask, column=column)
    month_n = n.sum(axis=(1, 2))
    out: dict[str, Any] = {
        "name": name, "level": level, "rows": int(n.sum()), "n_months": 0, "months_negative": 0, "n_fits": 0,
        "fits_negative": 0, "estimate": math.nan, "lower": math.nan, "upper": math.nan,
    }  # fmt: skip
    if n.sum() == 0:
        return out
    out["estimate"] = float(d.sum() / n.sum())
    by_fit = d.sum(axis=2) / np.where(n.sum(axis=2) > 0, n.sum(axis=2), np.nan)
    out["n_fits"] = int(np.isfinite(by_fit).sum())
    out["fits_negative"] = int((by_fit < 0).sum())
    by_month = d.sum(axis=(1, 2)) / np.where(month_n > 0, month_n, np.nan)
    out["n_months"] = int(np.isfinite(by_month).sum())
    out["months_negative"] = int((by_month < 0).sum())
    draws = bootstrap_draws(
        d=d, n=n, n_blocks=n_blocks, pair=pair, rng=rng_for(name=name), month_ok=month_n > 0
    )
    if one_sided:
        out["upper"] = float(np.quantile(draws, level))
    else:
        tail = (1.0 - level) / 2.0
        out["lower"], out["upper"] = (float(v) for v in np.quantile(draws, [tail, 1.0 - tail]))
    return out


def is_gain(*, r: dict) -> bool:
    """Return True when a family reading meets the plan's four gain conditions."""
    return bool(
        r["rows"] > 0 and r["upper"] < 0 and r["estimate"] <= -MIN_GAIN
        and r["months_negative"] >= TWO_THIRDS * r["n_months"] and r["fits_negative"] >= TWO_THIRDS * r["n_fits"]
    )  # fmt: skip


def is_harm(*, r: dict) -> bool:
    """Return True when a reading's interval is wholly above zero."""
    return bool(r["rows"] > 0 and r["lower"] > 0)


def placebo_failed(*, r: dict) -> bool:
    """Return True when the placebo reading's interval is wholly below zero."""
    return bool(r["rows"] > 0 and r["upper"] < 0)


def no_harm_holds(*, r: dict) -> bool:
    """Return True when the no-harm interval is not wholly above zero."""
    return bool(r["rows"] > 0 and not r["lower"] > 0)


def verdict(*, r: dict[str, dict]) -> dict[str, Any]:
    """Map the readings to the plan's verdict (the first rule that applies).

    `r` holds `C1`, `C2`, `C3`, `placebo`, `placebo_winter`, `noharm` per group as `r[f"{name} {group}"]`.
    """
    groups = tuple(GROUPS_OF_LABELS)
    claim = {
        g: is_gain(r=r[f"C1 {g}"]) and is_gain(r=r[f"C2 {g}"]) and no_harm_holds(r=r[f"noharm {g}"]) and not placebo_failed(r=r[f"placebo {g}"])
        for g in groups
    }  # fmt: skip
    c3_part = {
        g: is_gain(r=r[f"C3 {g}"]) and no_harm_holds(r=r[f"noharm {g}"]) and not is_harm(r=r[f"C3 {g}"]) and not is_gain(r=r[f"placebo_winter {g}"])
        for g in groups
    }  # fmt: skip
    small = any(
        r[f"{c} {g}"]["rows"] > 0 and r[f"{c} {g}"]["upper"] < 0 and -MIN_GAIN < r[f"{c} {g}"]["estimate"] < 0
        for c in ("C1", "C3") for g in groups
    )  # fmt: skip
    band = all(
        r[f"{c} {g}"]["rows"] > 0 and r[f"{c} {g}"]["lower"] <= 0 <= r[f"{c} {g}"]["upper"]
        and r[f"{c} {g}"]["lower"] > -NOT_SUPPORTED_BAND and r[f"{c} {g}"]["upper"] < NOT_SUPPORTED_BAND
        for c in ("C1", "C3") for g in groups
    )  # fmt: skip
    if any(is_harm(r=r[f"C1 {g}"]) for g in groups) or all(is_harm(r=r[f"C3 {g}"]) for g in groups):
        word, rule = "refuted", 1
    elif all(claim.values()):
        word, rule = "supported", 2
    elif any(claim.values()) or any(c3_part.values()):
        word, rule = "partly supported", 3
    elif small:
        word, rule = "small gain", 4
    elif band:
        word, rule = "not supported", 5
    else:
        word, rule = "inconclusive", 6
    return {
        "verdict": word,
        "rule": rule,
        "cold_night_claim": claim,
        "c3_part": c3_part,
        "small_gain": small,
        "inside_band": band,
    }


def group_mask(*, pair: Pair, labels: list[str], wanted: tuple[str, ...]) -> np.ndarray:
    """Return the cells of the Primaries whose D labels are in `wanted`."""
    idx = [i for i, lab in enumerate(labels) if lab in wanted]
    return np.isin(pair.frame["primary"].to_numpy(), idx)


# ----------------------------------------------------------------------------- the contrasts stage


def pooled(*, frame: pl.DataFrame, mask: np.ndarray) -> dict[str, float]:
    """Return the ratio-of-sums mean of every metric on the selected cells (points of capacity)."""
    sel = frame.filter(pl.Series(mask))
    n = float(sel["n"].sum())
    if n == 0:
        return {"rows": 0}
    out: dict[str, float] = {
        "rows": int(n),
        "dates": int(sel.select(pl.col("vday").n_unique()).item()),
    }
    for c in SUM_COLUMNS:
        if c in STEP_COLUMNS:
            continue
        out[c] = float(sel[c].sum()) / n
    out["cov_q05_q95"] = (
        out["cov95"] - out["cov05"]
    )  # share of rows between the forecast q05 and q95 (nominal 0.90)
    for c, count, name in (
        ("smooth", "nsm", "median_step"), ("tsmooth", "nsm", "readings_step"),
        ("edge", "nedge", "window_edge_excess"), ("edge2", "nedge", "window_edge_second_difference"),
        ("away2", "naway", "away_from_edge_second_difference"), ("twcrps", "ntw", "twcrps"),
    ):  # fmt: skip
        k = float(sel[count].sum())
        out[name] = float(sel[c].sum()) / k if k else float("nan")
    return out


def stage_contrasts(*, months: tuple[str, ...], replicate: bool) -> dict[str, Any]:
    """Compute the readings (primary months) or the descriptive replicate readings and write the tables."""
    ctx = make_context()
    arms = {a: load_arm(arm=a, months=months) for a in ARMS}
    if any(v is None for v in arms.values()):
        print("not every arm has every fit: no contrasts yet")
        return {}
    out_dir = ROOT / "scores" / ("replicate" if replicate else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    pair_th = make_pair(
        a=arms["TH"],  # ty: ignore[invalid-argument-type]
        b=arms["R1"],  # ty: ignore[invalid-argument-type]
        name="TH",
        reference="R1",
        ctx=ctx,
        months=months,  # ty: ignore[invalid-argument-type]
    )
    pair_pl = make_pair(
        a=arms["THP"],  # ty: ignore[invalid-argument-type]
        b=arms["R1"],  # ty: ignore[invalid-argument-type]
        name="THP",
        reference="R1",
        ctx=ctx,
        months=months,  # ty: ignore[invalid-argument-type]
    )
    pair_tp = make_pair(
        a=arms["TH"],  # ty: ignore[invalid-argument-type]
        b=arms["THP"],  # ty: ignore[invalid-argument-type]
        name="TH",
        reference="THP",
        ctx=ctx,
        months=months,  # ty: ignore[invalid-argument-type]
    )
    masks = slice_masks(pair=pair_th, ctx=ctx)
    masks.pop("_primary")
    results: dict[str, dict] = {}
    rows_out: list[dict] = []
    level_family = PLAIN_LEVEL if replicate else FAMILY_LEVEL

    def add(*, key: str, r: dict) -> None:
        results[key] = r
        rows_out.append({"reading": key, **r})
        print(f"{key}: estimate {r['estimate']:+.3f} [{r['lower']:+.3f}, {r['upper']:+.3f}] at {r['level']:.4f}, rows {r['rows']}, months negative {r['months_negative']}/{r['n_months']}, fits negative {r['fits_negative']}/{r['n_fits']}", flush=True)  # fmt: skip

    mask_tp = slice_masks(pair=pair_tp, ctx=ctx)
    mask_tp.pop("_primary")
    mask_pl = slice_masks(pair=pair_pl, ctx=ctx)
    mask_pl.pop("_primary")
    for g, wanted in GROUPS_OF_LABELS.items():
        gm = group_mask(pair=pair_th, labels=ctx.labels, wanted=wanted)
        gm_p = group_mask(pair=pair_pl, labels=ctx.labels, wanted=wanted)
        gm_t = group_mask(pair=pair_tp, labels=ctx.labels, wanted=wanted)
        add(
            key=f"C1 {g}",
            r=reading(
                pair=pair_th, mask=masks["cold nights"] & gm, name=f"C1 {g}", level=level_family
            ),
        )
        add(
            key=f"C2 {g}",
            r=reading(
                pair=pair_tp, mask=mask_tp["cold nights"] & gm_t, name=f"C2 {g}", level=level_family
            ),
        )
        add(
            key=f"C3 {g}",
            r=reading(pair=pair_th, mask=masks["winter"] & gm, name=f"C3 {g}", level=level_family),
        )
        add(
            key=f"noharm {g}",
            r=reading(
                pair=pair_th, mask=masks["all rows"] & gm, name=f"noharm {g}", level=PLAIN_LEVEL
            ),
        )
        add(
            key=f"placebo {g}",
            r=reading(
                pair=pair_pl,
                mask=mask_pl["cold nights"] & gm_p,
                name=f"placebo {g}",
                level=PLAIN_LEVEL,
            ),
        )
        add(
            key=f"placebo_winter {g}",
            r=reading(
                pair=pair_pl,
                mask=mask_pl["winter"] & gm_p,
                name=f"placebo_winter {g}",
                level=level_family,
            ),
        )
        # descriptive readings
        for sname in (
            "cold-snap onset",
            "long cold snaps",
            "unusually cold days",
            "cold days",
            "all rows",
        ):
            add(
                key=f"desc TH-R1 {sname} {g}",
                r=reading(
                    pair=pair_th,
                    mask=masks[sname] & gm,
                    name=f"desc TH-R1 {sname} {g}",
                    level=PLAIN_LEVEL,
                ),
            )
            add(
                key=f"desc THP-R1 {sname} {g}",
                r=reading(
                    pair=pair_pl,
                    mask=mask_pl[sname] & gm_p,
                    name=f"desc THP-R1 {sname} {g}",
                    level=PLAIN_LEVEL,
                ),
            )
        for sname in ("cold nights", "winter"):
            add(
                key=f"desc TH-THP {sname} {g}",
                r=reading(
                    pair=pair_tp,
                    mask=mask_tp[sname] & gm_t,
                    name=f"desc TH-THP {sname} {g}",
                    level=PLAIN_LEVEL,
                ),
            )
        for col, tag in (("d_mae", "MAE of the median"),):
            add(
                key=f"desc {tag} TH-R1 cold nights {g}",
                r=reading(
                    pair=pair_th,
                    mask=masks["cold nights"] & gm,
                    name=f"desc mae TH-R1 cn {g}",
                    level=PLAIN_LEVEL,
                    column=col,
                ),
            )
        # leave one Primary out of the cold-night C1 reading, per group
        for lab in wanted:
            sub = group_mask(
                pair=pair_th, labels=ctx.labels, wanted=tuple(x for x in wanted if x != lab)
            )
            add(
                key=f"loo TH-R1 cold nights {g} without {lab}",
                r=reading(
                    pair=pair_th,
                    mask=masks["cold nights"] & sub,
                    name=f"loo {g} {lab}",
                    level=PLAIN_LEVEL,
                ),
            )
    for lab in ctx.labels:
        one = group_mask(pair=pair_th, labels=ctx.labels, wanted=(lab,))
        add(
            key=f"Primary {lab} TH-R1 cold nights",
            r=reading(
                pair=pair_th,
                mask=masks["cold nights"] & one,
                name=f"P {lab} TH-R1 cn",
                level=PLAIN_LEVEL,
            ),
        )
        add(
            key=f"Primary {lab} TH-R1 all rows",
            r=reading(
                pair=pair_th,
                mask=masks["all rows"] & one,
                name=f"P {lab} TH-R1 all",
                level=PLAIN_LEVEL,
            ),
        )
    write_csv_atomic(frame=pl.DataFrame(rows_out), path=out_dir / "readings.csv")
    verdict_out: dict[str, Any] = {}
    if not replicate:
        verdict_out = verdict(r=results)
        write_text_atomic(
            path=out_dir / "verdict.json", text=json.dumps(verdict_out, indent=1, default=str)
        )
        print("VERDICT", verdict_out["verdict"], "by rule", verdict_out["rule"], flush=True)
    metric_tables(arms=arms, ctx=ctx, out_dir=out_dir)  # ty: ignore[invalid-argument-type]
    scenario_tables(months=months, ctx=ctx, out_dir=out_dir)
    return verdict_out


def metric_tables(*, arms: dict[str, pl.DataFrame], ctx: Context, out_dir: Path) -> None:
    """Write the metric of every arm by group and slice, and by lead day (all metrics are in points of capacity)."""
    parts = []
    for arm, frame in arms.items():
        probe = Pair(
            frame=frame.join(ctx.day, on=["primary", "vday"], how="left"),
            name=arm,
            reference="",
            months=(),
            seeds=np.asarray([]),
        )
        masks = slice_masks(pair=probe, ctx=ctx)
        masks.pop("_primary")
        for g, wanted in GROUPS_OF_LABELS.items():
            gm = group_mask(pair=probe, labels=ctx.labels, wanted=wanted)
            for sname, sm in masks.items():
                stats = pooled(frame=probe.frame, mask=sm & gm)
                parts.append({"arm": arm, "group": g, "slice": sname, **stats})
        for lead in range(1, LEAD_DAY_MAX + 1):
            lm = probe.frame["lead_day"].to_numpy() == lead
            for g, wanted in GROUPS_OF_LABELS.items():
                gm = group_mask(pair=probe, labels=ctx.labels, wanted=wanted)
                for sname, extra in (
                    ("all rows", np.ones(len(lm), dtype=bool)),
                    ("cold nights", probe.frame["night"].to_numpy() == 1),
                ):
                    parts.append(
                        {
                            "arm": arm,
                            "group": g,
                            "slice": f"lead day {lead} {sname}",
                            **pooled(frame=probe.frame, mask=lm & gm & extra),
                        }
                    )
    table = pl.DataFrame(parts, infer_schema_length=None)
    table = table.with_columns(thin=pl.col("dates").fill_null(0) < THIN_DATES)
    write_csv_atomic(frame=table, path=out_dir / "metrics_by_group_slice.csv")
    smooth = []
    for arm, frame in arms.items():
        s = frame.filter(
            (pl.col("lead_day") >= LEAD_FIRST_DAY) & (pl.col("lead_day") <= LEAD_LAST_DAY)
        )
        smooth.append(
            {
                "arm": arm,
                "mean_abs_half_hour_change_of_median": float(s["smooth"].sum())
                / float(s["nsm"].sum()),
                "mean_abs_half_hour_change_of_readings": float(s["tsmooth"].sum())
                / float(s["nsm"].sum()),
                "window_edge_excess_of_median": float(s["edge"].sum())
                / max(float(s["nedge"].sum()), 1.0),
                "window_edge_steps": int(s["nedge"].sum()),
                "second_difference_at_edges": float(s["edge2"].sum())
                / max(float(s["nedge"].sum()), 1.0),
                "second_difference_away_from_edges": float(s["away2"].sum())
                / max(float(s["naway"].sum()), 1.0),
            }
        )
        per = (
            s.group_by("primary")
            .agg(gap=pl.col("gap").sum() / pl.col("n").sum())
            .sort("primary")
            .with_columns(arm=pl.lit(arm))
        )
        write_csv_atomic(frame=per, path=out_dir / f"median_minus_mean_{arm}.csv")
    write_csv_atomic(frame=pl.DataFrame(smooth), path=out_dir / "smoothness.csv")
    with pl.Config(tbl_rows=60, tbl_cols=14, float_precision=3):
        print(
            table.filter(
                (pl.col("slice") == "cold nights")
                | (pl.col("slice") == "winter")
                | (pl.col("slice") == "all rows")
            ).select(
                "arm",
                "group",
                "slice",
                "rows",
                "crps",
                "mae",
                "pin01",
                "pin99",
                "twcrps",
                "cov05",
                "cov95",
                "cov_q05_q95",
                "gap",
            )
        )
        print(pl.DataFrame(smooth))


def scenario_tables(*, months: tuple[str, ...], ctx: Context, out_dir: Path) -> None:
    """Write the load-shift scenario contrasts (TH and THP minus R1), descriptive, at 95%."""
    arms = {a: load_arm(arm=a, months=months, kind="scn") for a in ARMS}
    if any(v is None for v in arms.values()):
        print("no scenario cells")
        return
    rows = []
    keys = ("m", "seed", "primary", "vday", "lead_day", "scn")
    for name in ("TH", "THP"):
        pair = make_pair(
            a=arms[name],  # ty: ignore[invalid-argument-type]
            b=arms["R1"],  # ty: ignore[invalid-argument-type]
            name=name,
            reference="R1",
            ctx=ctx,
            months=months,
            keys=keys,  # ty: ignore[invalid-argument-type]
        )
        fr = pair.frame
        for scn in sorted(fr["scn"].unique().to_list()):
            for g, wanted in GROUPS_OF_LABELS.items():
                mask = (fr["scn"].to_numpy() == scn) & group_mask(
                    pair=pair, labels=ctx.labels, wanted=wanted
                )
                r = reading(pair=pair, mask=mask, name=f"scn {name} {scn} {g}", level=PLAIN_LEVEL)
                rows.append({"arm": name, "scenario": scn, "group": g, **r})
    write_csv_atomic(frame=pl.DataFrame(rows), path=out_dir / "scenarios.csv")
    print(
        pl.DataFrame(rows).select("arm", "scenario", "group", "rows", "estimate", "lower", "upper")
    )


# ----------------------------------------------------------------------------- curtailment


def stage_curtail(*, months: tuple[str, ...]) -> None:
    """Write the avoidable curtailment cost of every arm at the six signed-MW Primaries (pounds).

    The function handles one fit at a time.
    """
    import e00668_score_lib as lib  # ty: ignore[unresolved-import]
    from studies.eval_protocol import metrics

    ctx = make_context()
    table = f.primaries().filter(pl.col("d_label").is_in(list(f.SIX_SIGNED)))
    series = pl.DataFrame(
        {"time_series_id": table["time_series_id"].cast(pl.Int64), "label": table["d_label"]}
    )
    ids = ctx.ids
    scored_start = arms_table.month_start(month=months[0])
    flows = []
    assert lib.GRID_START == f.GRID_START
    stamps = times_of_grid(n=ctx.grid.shape[1])
    for i, t in enumerate(ids):
        flows.append(
            pl.DataFrame(
                {
                    "time_series_id": pl.Series([t] * ctx.grid.shape[1], dtype=pl.Int64),
                    "valid_time": stamps,
                    "flow_mw": ctx.grid[i],
                }
            ).drop_nulls("flow_mw")
        )
    flows = pl.concat(flows)
    out = []
    for arm in ARMS:
        for month in months:
            for seed in arms_table.seeds_for(month=month):
                path = fit_path(root=ROOT, arm=arm, month=month, seed=seed)
                if not path.exists():
                    continue
                rows = contract_from_fit(path=path).filter(
                    pl.col("time_series_id").is_in(series["time_series_id"].cast(pl.Int8))
                )
                rows = rows.with_columns(pl.col("time_series_id").cast(pl.Int64)).join(
                    flows.rename({"flow_mw": "actual"}).select(
                        "time_series_id", "valid_time", "actual"
                    ),
                    on=["time_series_id", "valid_time"],
                )
                rows = rows.filter(pl.col("valid_time") < arms_table.HOLDOUT_FIRST_DAY)
                try:
                    cost = metrics.avoidable_curtailment_cost(
                        forecasts={arm: rows},
                        series=series,
                        flows=flows,
                        scored_start=scored_start,
                    )
                except ValueError as error:
                    print(arm, month, seed, "undefined:", error)
                    continue
                out.append(cost.with_columns(month=pl.lit(month), seed=pl.lit(seed)))
                print("curtailment", arm, month, seed, flush=True)
    if out:
        result = pl.concat(out)
        (ROOT / "scores").mkdir(parents=True, exist_ok=True)
        write_csv_atomic(frame=result, path=ROOT / "scores" / "curtailment_cost.csv")
        per_fit = result.group_by("arm", "month", "seed").agg(
            avoidable_cost_gbp=pl.col("avoidable_cost_gbp").sum(),
            n_null=pl.col("avoidable_cost_gbp").is_null().sum(),
            n_series=pl.len(),
        )  # the sum over the Primaries of one fit; a null cost adds nothing, and is counted
        n_null = int(per_fit["n_null"].sum())
        print("Primaries with a null avoidable cost, summed over fits:", n_null, "of", int(per_fit["n_series"].sum()))  # fmt: skip
        per_month = per_fit.group_by("arm", "month").agg(
            pl.col("avoidable_cost_gbp").mean(), seeds=pl.col("seed").n_unique()
        )  # then the mean over a month's seeds, so that 9-seed and 3-seed months weigh alike
        print(per_month.group_by("arm").agg(pl.col("avoidable_cost_gbp").sum()).sort("arm"))
        print(
            "avoidable cost (pounds): summed over the Primaries, mean over the seeds, summed over the months"
        )


# ----------------------------------------------------------------------------- correlation, gate, smoke


def stage_corr(*, out: Path | None = None) -> pl.DataFrame:
    """Print and write the TH-THP correlation of each of the 16 columns on 2026-01 rows.

    Args:
        out: The folder of `th_thp_correlation.csv`; defaults to `<root>/scores`.

    Returns:
        The table of correlations.
    """
    import e00752_rows as rows

    refit = arms_table.month_start(month=arms_table.SMOKE_MONTH)
    th, thp = rows.ThSource(arm="TH", refit=refit), rows.ThSource(arm="THP", refit=refit)
    rng = np.random.default_rng(752)
    n = 200_000
    first = int((datetime(2023, 10, 1, tzinfo=UTC) - f.GRID_START).total_seconds() // 1800)
    last = int((refit - f.GRID_START).total_seconds() // 1800) - 48 * 8
    primary = rng.integers(0, 16, n)
    target = rng.integers(first, last, n)
    a = th.stage1_raw(primary=primary, target_idx=target)
    b = thp.stage1_raw(primary=primary, target_idx=target)
    both = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    table = pl.DataFrame(
        {
            "column": list(f.TH_COLUMNS),
            "correlation_stage1": [
                float(np.corrcoef(a[both, j], b[both, j])[0, 1]) for j in range(f.N_TH)
            ],
        }
    )
    origins = th.origins[(th.origins > first + 48 * 40) & (th.origins < last)]
    o = rng.choice(origins, size=n)
    v = o + rng.integers(18, 18 + 48 * 10, n)
    a2 = th.ens_raw(primary=primary, origin_idx=o, valid_idx=v)
    b2 = thp.ens_raw(primary=primary, origin_idx=o, valid_idx=v)
    ok = np.isfinite(a2).all(axis=1) & np.isfinite(b2).all(axis=1)
    table = table.with_columns(
        correlation_ens=pl.Series(
            [float(np.corrcoef(a2[ok, j], b2[ok, j])[0, 1]) for j in range(f.N_TH)]
        )
    )
    out = out or ROOT / "scores"
    write_csv_atomic(frame=table, path=out / "th_thp_correlation.csv")
    print(
        "TH against THP, correlation per column (random rows; 1 means the placebo equals the real column)"
    )
    with pl.Config(tbl_rows=20, float_precision=3):
        print(table)
    print("THP unfilled rows", thp.unfilled)
    too_close = table.filter(
        (pl.col("correlation_stage1") > CORRELATION_MAX)
        | (pl.col("correlation_ens") > CORRELATION_MAX)
    )
    assert too_close.is_empty(), ("TH and THP correlate above the limit: the placebo equals the real column", too_close)  # fmt: skip
    return table


def stage_gate() -> int:
    """Compare R1 in the gate month with experiment 704's stored forecast, by quantile."""
    import e00667_export as x667  # ty: ignore[unresolved-import]

    gate_root = ROOT / "gate" if (ROOT / "gate").exists() else ROOT
    a = contract_from_fit(
        path=fit_path(root=gate_root, arm="R1", month=arms_table.GATE_MONTH, seed=0)
    )
    b = contract_from_fit(path=STORED_704 / f"{arms_table.GATE_MONTH}_d0_s0.parquet")
    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    cap = x667.capacity_mw().select(pl.col("time_series_id").cast(pl.Int8), "capacity_mw")
    j = a.join(b, on=keys, how="full", suffix="_stored", coalesce=True)
    both = j.filter(pl.col("q50").is_not_null() & pl.col("q50_stored").is_not_null()).join(
        cap, on="time_series_id"
    )
    only_r1, only_stored = (
        j.filter(pl.col("q50_stored").is_null()).height,
        j.filter(pl.col("q50").is_null()).height,
    )
    worst = max(
        float(((both[q] - both[f"{q}_stored"]).abs() / both["capacity_mw"]).max())
        for q in x667.QCOLS
    )
    passed = worst <= GATE_TOLERANCE and only_r1 == 0 and only_stored == 0
    print(
        f"gate: rows common {both.height}, only R1 {only_r1}, only stored {only_stored}, worst quantile difference {worst:.2e} of capacity"
    )
    print(f"GATE {'PASSED' if passed else 'FAILED'} (tolerance {GATE_TOLERANCE:.0e})")
    (ROOT / "scores").mkdir(parents=True, exist_ok=True)
    write_text_atomic(
        path=ROOT / "scores" / "gate.json",
        text=json.dumps(
            {
                "worst": worst,
                "tolerance": GATE_TOLERANCE,
                "passed": passed,
                "rows_only_r1": only_r1,
                "rows_only_stored": only_stored,
            }
        ),
    )
    return 0 if passed else GATE_EXIT_CODE


def smoke_feature_checks(*, folder: Path) -> list[str]:
    """Check the stored temperature-history columns on the smoke month and return the failures.

    Checks that `t_anom` falls below -3 K at some Primary in January 2026, that `season_cold_days`
    is 0 on the first cold day (ERA5 daily mean at or below 3 degrees C) of the 2025-26 heating
    season, and prints one stage-1 row and one ENS row (the rows stages 2 and 3 read) of the TH and
    THP arms, with the TH row's standardised values where the smoke run wrote its statistics.
    """
    import e00752_rows as rows

    failures: list[str] = []
    table = np.load(f.table_dir() / "era5_grid_table.npy", mmap_mode="r")
    cal = f.calendar()
    jan_a = int((datetime(2026, 1, 1, tzinfo=UTC) - f.GRID_START).total_seconds() // 1800)
    jan_b = int((datetime(2026, 2, 1, tzinfo=UTC) - f.GRID_START).total_seconds() // 1800)
    anom_min = np.nanmin(np.asarray(table[:, jan_a:jan_b, f.TH_COLUMNS.index("t_anom")]), axis=1)
    print("t_anom, January 2026, minimum per Primary (K):", np.round(anom_min, 1).tolist())
    if not (anom_min < -3.0).any():
        failures.append("t_anom never falls below -3 K in January 2026")
    era5 = f.load_era5()
    season_first = int((datetime(2025, 9, 1, tzinfo=UTC) - f.GRID_START).total_seconds() // 1800)
    col = f.TH_COLUMNS.index("season_cold_days")
    for k in range(era5.shape[0]):
        days = cal.day_code[season_first:jan_b]
        daily = (
            pl.DataFrame({"d": days, "t": era5[k, season_first:jan_b]})
            .group_by("d", maintain_order=True)
            .agg(pl.col("t").mean())
        )
        cold = daily.filter(pl.col("t") <= f.COLD_DAY_C)
        if not cold.height:
            print(f"Primary {k}: no cold day before 2026-02-01")
            continue
        first_day = int(cold["d"][0])
        values = np.asarray(table[k, season_first:jan_b, col])[days == first_day]
        print(
            f"Primary {k}: first cold day code {first_day}, season_cold_days on it: max {np.nanmax(values):.0f}"
        )
        if np.nanmax(values) != 0:
            failures.append(f"Primary {k}: season_cold_days is not 0 on the first cold day")
    refit = arms_table.month_start(month=arms_table.SMOKE_MONTH)
    target = int((datetime(2025, 12, 20, 12, tzinfo=UTC) - f.GRID_START).total_seconds() // 1800)
    for arm in ("TH", "THP"):
        src = rows.ThSource(arm=arm, refit=refit)
        stats = (
            folder
            / "arms"
            / "k1_TH_sp1"
            / "work"
            / "stats"
            / "TH"
            / f"{arms_table.SMOKE_MONTH}.npz"
        )
        if arm == "TH" and stats.exists():
            src.load_stats(path=stats)
        raw1 = src.stage1_raw(primary=np.array([0]), target_idx=np.array([target]))
        origin = int(src.origins[np.searchsorted(src.origins, target - 48 * 3)])
        raw2 = src.ens_raw(
            primary=np.array([0]), origin_idx=np.array([origin]), valid_idx=np.array([origin + 30])
        )
        for stage, raw in (("stage 1 (ERA5 row)", raw1), ("stages 2 and 3 (ENS row)", raw2)):
            print(
                f"example {arm} {stage}:",
                dict(zip(f.TH_COLUMNS, np.round(raw[0], 3).tolist(), strict=True)),
            )
            if src.mean is not None:
                print(f"  standardised: {np.round(src.scale(raw=raw)[0], 3).tolist()}")
    stage_corr(out=folder / "scores")
    return failures


def stage_smoke() -> int:
    """Score each smoke arm's stage-3 validation rows and check its quantiles and columns.

    Returns:
        0, or 1 when an arm has no forecast file, when its quantiles are not finite and sorted, or
        when a feature check fails.
    """
    taus = np.asarray([0.01, 0.05, 0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 0.95, 0.99])
    base: np.ndarray | None = None
    missing: list[str] = []
    for arm in ARMS:
        path = next(
            iter((SMOKE_ROOT / "arms" / f"k1_{arm}_sp1" / "work" / "valpred").glob("*_s0.parquet")),
            None,
        )
        if path is None:
            print(arm, "no valpred file")
            missing.append(arm)
            continue
        fr = pl.read_parquet(path)
        q = (
            fr.select([f"q{i:02d}" for i in (1, 5, 10, 25, 40, 50, 60, 75, 90, 95, 99)])
            .to_numpy()
            .astype(np.float64)
        )
        y = fr["y"].to_numpy().astype(np.float64)
        assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all(), (
            f"{arm}: quantiles not finite and sorted"
        )
        d = y[:, None] - q
        crps = float((2.0 * np.maximum(taus * d, (taus - 1) * d).mean(axis=1)).mean() * 100.0)
        base = q[:, 5] if arm == "R1" else base
        diff = (
            f"{float(np.abs(q[:, 5] - base).max()):.2e}"
            if base is not None and arm != "R1" and len(base) == len(q)
            else "n/a"
        )
        print(
            f"smoke {arm}: rows {fr.height}, CRPS {crps:.3f} (points of capacity, stage-3 validation rows), max |median - R1 median| {diff}"
        )
    times = SMOKE_ROOT / "logs" / "phase_times.csv"
    if times.exists():
        t = pl.read_csv(times).with_columns(
            minutes=(
                pl.col("end_utc").str.to_datetime(format="%Y-%m-%dT%H:%M:%SZ")
                - pl.col("start_utc").str.to_datetime(format="%Y-%m-%dT%H:%M:%SZ")
            ).dt.total_seconds()
            / 60.0
        )
        print(t.group_by("arm", "phase").agg(pl.col("minutes").sum()).sort("arm", "phase"))
    failures = smoke_feature_checks(folder=SMOKE_ROOT)
    if missing:
        failures.append(f"no valpred file for the arms {missing}")
    for line in failures:
        print("SMOKE FAILURE:", line)
    print("SMOKE", "FAILED" if failures else "PASSED")
    return 1 if failures else 0


def main() -> int:
    """Run the requested stage."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("cells", "contrasts", "curtail", "corr", "all"), default="all"
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument(
        "--replicate", action="store_true", help="score the winter 2024-25 replicate (descriptive)"
    )
    args = parser.parse_args()
    if args.smoke:
        return stage_smoke()
    if args.gate:
        return stage_gate()
    months = REPLICATE if args.replicate else MONTHS
    if args.stage in {"cells", "all"}:
        stage_cells(arms=list(ARMS), months=months)
    if args.stage in {"contrasts", "all"}:
        stage_contrasts(months=months, replicate=args.replicate)
    if args.stage in {"curtail", "all"}:
        stage_curtail(months=months)
    if args.stage == "corr" or (args.stage == "all" and not args.replicate):
        stage_corr()
    return 0


if __name__ == "__main__":
    sys.exit(main())
