"""Feature builder of experiment 805: trailing-error statistics and forecast-for-target columns.

For every (farm, 00 UTC run) the builder reads E0's stored forecasts of all earlier runs and the
observed power, over windows that end one day before the origin (the run time plus 12 hours), as
experiment 795's E0B does, and returns the 25 features of the combiner (`e00805_common.FEATURES`).
No observation after the cutoff and no forecast from a run after the row's run can enter a window,
and `window_checks` asserts both for every run.

- **Ratios** are ratios of sums over the window's daylight half-hours (observed power over E0's
  median, summed over every stored forecast row), clipped to [0.5, 2.0], as
  `e00795_score.trailing_ratios` computes them. A window needs at least 50 distinct farm-and-valid-
  time half-hours; below that the feature takes 0, and a row whose 28-day window is too short is
  marked `valid28 = False` and is served as E0 unchanged.
- **Units.** Differences and errors are fractions of the farm's stored effective capacity.
"""

from datetime import timedelta
from typing import Final

import e00666_common as common
import e00788_decompose as e788
import e00795_common as p795
import e00805_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]
N_CELLS: Final[int] = (len(paths.LEAD_BAND_EDGES_HOURS) + 1) * (len(paths.HOUR_BUCKET_EDGES) + 1)
ROW_COLUMNS: Final[tuple[str, ...]] = ("sq", "sa", "n", "e", "e2", "ae", "w", "hi", "lo")
CELL_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"{name}_{c}" for name in ("sq", "sa", "ct") for c in range(N_CELLS)
)
AGG_COLUMNS: Final[tuple[str, ...]] = (*ROW_COLUMNS, *CELL_COLUMNS)
DAY_US: Final[int] = int(timedelta(days=1) / timedelta(microseconds=1))
RUN_TO_ORIGIN_US: Final[int] = paths.RUN_TO_ORIGIN_HOURS * 3_600_000_000


def lead_band_of(*, lead_hours: np.ndarray) -> np.ndarray:
    """Return the lead band 0 to 3 of each lead (under 2 d, 2 to 5 d, 5 to 10 d, 10 d and over)."""
    return np.searchsorted(np.asarray(paths.LEAD_BAND_EDGES_HOURS), lead_hours, side="right")


def hour_bucket_of(*, hour: np.ndarray) -> np.ndarray:
    """Return the hour-of-day bucket 0 to 2 (before 09, 09 to 15, from 15 UTC) of each hour."""
    return np.searchsorted(np.asarray(paths.HOUR_BUCKET_EDGES), hour, side="right")


def cell_of(*, lead_hours: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """Return the cell index 0 to 11 of each (lead band, hour bucket)."""
    buckets = len(paths.HOUR_BUCKET_EDGES) + 1
    return lead_band_of(lead_hours=lead_hours) * buckets + hour_bucket_of(hour=hour)


def stored_with_truth(*, tables: list[pl.DataFrame]) -> pl.DataFrame:
    """Return every stored forecast row with daylight, observed power, and per-row quantities.

    Args:
        tables: The seed-averaged E0 tables of every refit (`e00795_score.served` output).

    Returns:
        Rows with the keys, `cap_mw`, `obs_mw`, `q50`, the error and width as fractions of
        capacity, the above-q95 and below-q05 indicators, `lead_hours`, and `cell`.

    Raises:
        AssertionError: If a stored row has a lead under 12 hours.
    """
    capacity = pv_sites().select(
        pl.col("time_series_id").cast(pl.Int8), cap_mw="effective_capacity_mw"
    )
    observed = e788.observed_power().rename({"valid_time": "time"})
    elevation = pl.concat(
        [
            pl.read_parquet(
                p795.ens_input_path(site=site),
                columns=["time_series_id", "time", "elevation_deg"],
            )
            .with_columns(pl.col("time_series_id").cast(pl.Int8))
            .unique(subset=["time_series_id", "time"])
            for site in pv_sites()["site"].to_list()
        ]
    )
    stored = pl.concat(tables).select(*KEYS, "q05", "q50", "q95")
    leads = (stored["time"] - stored["init_time"]).dt.total_minutes() / 60.0
    assert float(leads.to_numpy().min()) >= 12.0, "a stored forecast has a lead under 12 h"
    joined = (
        stored.join(elevation, on=["time_series_id", "time"], how="inner")
        .filter(pl.col("elevation_deg") >= paths.MIN_ELEVATION_DEG)
        .join(observed, on=["time_series_id", "time"], how="inner")
        .join(capacity, on="time_series_id")
    )
    lead = (joined["time"] - joined["init_time"]).dt.total_minutes().to_numpy() / 60.0
    cell = cell_of(lead_hours=lead, hour=joined["time"].dt.hour().to_numpy())
    return joined.with_columns(
        obs_mw=pl.col("actual") * pl.col("cap_mw"),
        lead_hours=pl.Series(lead),
        cell=pl.Series(cell, dtype=pl.Int64),
    ).with_columns(
        err=(pl.col("obs_mw") - pl.col("q50")) / pl.col("cap_mw"),
        width=(pl.col("q95") - pl.col("q05")) / pl.col("cap_mw"),
        above=(pl.col("obs_mw") > pl.col("q95")).cast(pl.Float64),
        below=(pl.col("obs_mw") < pl.col("q05")).cast(pl.Float64),
    )


def per_time_sums(*, stored: pl.DataFrame) -> pl.DataFrame:
    """Return the sums over all stored rows of each (farm, valid time), pooled and by cell."""
    cells = []
    for c in range(N_CELLS):
        in_cell = pl.col("cell") == c
        cells += [
            pl.when(in_cell).then(pl.col("q50")).otherwise(0.0).sum().alias(f"sq_{c}"),
            pl.when(in_cell).then(pl.col("obs_mw")).otherwise(0.0).sum().alias(f"sa_{c}"),
            in_cell.any().cast(pl.Float64).alias(f"ct_{c}"),
        ]
    return (
        stored.group_by("time_series_id", "time")
        .agg(
            *cells,
            sq=pl.col("q50").sum(),
            sa=pl.col("obs_mw").sum(),
            n=pl.len().cast(pl.Float64),
            e=pl.col("err").sum(),
            e2=(pl.col("err") ** 2).sum(),
            ae=pl.col("err").abs().sum(),
            w=pl.col("width").sum(),
            hi=pl.col("above").sum(),
            lo=pl.col("below").sum(),
            max_init=pl.col("init_time").max(),
        )
        .sort("time_series_id", "time")
    )


class Windows:
    """Cumulative sums of one farm's per-time sums, with window queries by valid time."""

    def __init__(self, *, series: pl.DataFrame) -> None:
        """Build the cumulative sums of `AGG_COLUMNS` for one farm, sorted by valid time."""
        self.times = series["time"].dt.epoch("us").to_numpy()
        # Running maximum of the latest run that contributes at each valid time, so the newest
        # forecast run among all rows up to a window's end is `run_cummax[hi - 1]`.
        self.run_cummax = np.maximum.accumulate(series["max_init"].dt.epoch("us").to_numpy())
        matrix = series.select(list(AGG_COLUMNS)).to_numpy()
        self.cum = np.vstack([np.zeros((1, matrix.shape[1])), np.cumsum(matrix, axis=0)])
        self.col = {c: i for i, c in enumerate(AGG_COLUMNS)}

    def latest_run(self, *, end: np.ndarray) -> np.ndarray:
        """Return the newest forecast run among all rows with valid time at most `end` (or -1)."""
        hi = np.searchsorted(self.times, end, side="right")
        return np.where(hi > 0, self.run_cummax[np.maximum(hi - 1, 0)], -1)

    def query(self, *, start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, ...]:
        """Return the sums, the distinct-time count, and the latest valid time in each window.

        Args:
            start: The window starts in epoch microseconds, inclusive.
            end: The window ends in epoch microseconds, inclusive.

        Returns:
            The (windows, columns) sums, the count of distinct valid times, and the latest valid
            time in the window (or -1 for an empty window), all as arrays.
        """
        lo = np.searchsorted(self.times, start, side="left")
        hi = np.searchsorted(self.times, end, side="right")
        latest = np.where(hi > lo, self.times[np.maximum(hi - 1, 0)], -1)
        return self.cum[hi] - self.cum[lo], hi - lo, latest

    def column(self, *, sums: np.ndarray, name: str) -> np.ndarray:
        """Return one column of a window-sum matrix."""
        return sums[:, self.col[name]]


def log_ratio(*, sa: np.ndarray, sq: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Return the log of the clipped ratio of sums, or 0 where the window is too short."""
    ok = (count >= paths.MIN_WINDOW_TIMES) & (sq > 0)
    ratio = np.clip(sa / np.where(sq > 0, sq, 1.0), *paths.RATIO_CLIP)
    return np.where(ok, np.log(ratio), 0.0)


def farm_features(*, windows: Windows, init: np.ndarray, cap_mw: float) -> dict[str, np.ndarray]:
    """Return the past-error features of every run of one farm.

    Args:
        windows: The farm's cumulative sums.
        init: The runs' times in epoch microseconds.
        cap_mw: The farm's stored effective capacity.

    Returns:
        A dictionary of arrays: `valid28`, the 20 past features that do not depend on the row, the
        12 `cell_<c>` log ratios, `window_latest_valid`, and `origin` (all epoch microseconds).
    """
    origin = init + RUN_TO_ORIGIN_US
    end = origin - paths.LAG_DAYS * DAY_US
    out: dict[str, np.ndarray] = {"origin": origin}
    sums = {}
    for days in paths.WINDOW_DAYS:
        s, count, latest = windows.query(start=origin - days * DAY_US, end=end)
        sums[days] = (s, count)
        c = windows.column
        out[f"lr{days}"] = log_ratio(sa=c(sums=s, name="sa"), sq=c(sums=s, name="sq"), count=count)
        n = np.maximum(c(sums=s, name="n"), 1.0)
        ok = count >= paths.MIN_WINDOW_TIMES
        out[f"d{days}"] = np.where(
            ok, (c(sums=s, name="sa") - c(sums=s, name="sq")) / n / cap_mw, 0
        )
        if days == 28:
            stale = (end - latest) > paths.STALE_DAYS * DAY_US
            out["valid28"] = (count >= paths.MIN_WINDOW_TIMES) & (c(sums=s, name="sq") > 0) & ~stale
            out["window_latest_valid"] = latest
            out["window_latest_run"] = windows.latest_run(end=end)
            out["window_count28"] = count
    s28, count28 = sums[28]
    c = windows.column
    n28 = np.maximum(c(sums=s28, name="n"), 1.0)
    for days in (7, 28):
        s, count = sums[days]
        n = np.maximum(c(sums=s, name="n"), 1.0)
        ok = count >= paths.MIN_WINDOW_TIMES
        out[f"hi{days}"] = np.where(ok, c(sums=s, name="hi") / n - 0.05, 0.0)
        out[f"lo{days}"] = np.where(ok, c(sums=s, name="lo") / n - 0.05, 0.0)
    ok28 = count28 >= paths.MIN_WINDOW_TIMES
    mean_err = c(sums=s28, name="e") / n28
    variance = np.maximum(c(sums=s28, name="e2") / n28 - mean_err**2, 1e-12)
    mean_width = np.maximum(c(sums=s28, name="w") / n28, 1e-9)
    out["sd_ratio28"] = np.where(
        ok28, np.log(np.sqrt(variance) / (mean_width / paths.NORMAL_WIDTH)), 0.0
    )
    out["mae_ratio28"] = np.where(
        ok28,
        np.log(
            np.maximum(c(sums=s28, name="ae") / n28, 1e-9)
            / (paths.NORMAL_MAE_OVER_WIDTH * mean_width)
        ),
        0.0,
    )
    previous, count_prev, latest_prev = windows.query(
        start=origin - 56 * DAY_US, end=origin - (paths.LAG_DAYS + 28) * DAY_US
    )
    out["lr_prev"] = log_ratio(
        sa=c(sums=previous, name="sa"), sq=c(sums=previous, name="sq"), count=count_prev
    )
    out["lr28_x_prev"] = out["lr28"] * out["lr_prev"]
    out["window_latest_valid_prev"] = latest_prev
    for cell in range(N_CELLS):
        sq = c(sums=s28, name=f"sq_{cell}")
        sa = c(sums=s28, name=f"sa_{cell}")
        count = c(sums=s28, name=f"ct_{cell}")
        ok = (count >= paths.MIN_CELL_TIMES) & (sq > 0)
        ratio = np.clip(sa / np.where(sq > 0, sq, 1.0), *paths.RATIO_CLIP)
        out[f"cell_{cell}"] = np.where(ok, np.log(ratio), out["lr28"])
    return out


def run_features(*, tables: list[pl.DataFrame]) -> pl.DataFrame:
    """Return the past-error features of every (farm, run) in the stored E0 tables.

    Args:
        tables: The seed-averaged E0 tables of every refit, 2024-12 to 2026-11.

    Returns:
        One row per (farm, run) with `time_series_id`, `init_time`, the past features, and the
        window diagnostics `window_latest_valid`, `window_latest_run`, and `origin`.

    Raises:
        AssertionError: If a window ends after the day before its origin, or reads a forecast from
            a run that is not before the row's run.
    """
    stored = stored_with_truth(tables=tables)
    sums = per_time_sums(stored=stored)
    capacity = {
        int(r["time_series_id"]): float(r["effective_capacity_mw"])
        for r in pv_sites().iter_rows(named=True)
    }
    runs = (
        pl.concat(tables)
        .select(pl.col("time_series_id").cast(pl.Int8), "init_time")
        .unique()
        .sort("time_series_id", "init_time")
    )
    pieces = []
    for farm in runs["time_series_id"].unique().sort().to_list():
        series = sums.filter(pl.col("time_series_id") == farm)
        farm_runs = runs.filter(pl.col("time_series_id") == farm)
        features = farm_features(
            windows=Windows(series=series),
            init=farm_runs["init_time"].dt.epoch("us").to_numpy(),
            cap_mw=capacity[int(farm)],
        )
        latest = features["window_latest_valid"]
        origin = features["origin"]
        assert (latest <= origin - paths.LAG_DAYS * DAY_US).all(), (
            "a window ends after the day before its origin"
        )
        assert (
            features["window_latest_run"] < farm_runs["init_time"].dt.epoch("us").to_numpy()
        ).all(), "a window reads a forecast from a run that is not before the row's run"
        frame = pl.DataFrame(
            {
                "time_series_id": pl.Series([farm] * farm_runs.height, dtype=pl.Int8),
                "init_time": farm_runs["init_time"],
                **features,
            }
        )
        pieces.append(frame)
    return pl.concat(pieces)


def row_features(*, rows: pl.DataFrame, runs: pl.DataFrame, served: pl.DataFrame) -> pl.DataFrame:
    """Return the scored or training rows with E0's quantiles and all 25 features.

    Args:
        rows: Experiment 792's `base_rows` output for the wanted months.
        runs: The output of `run_features`.
        served: The seed-averaged E0 tables of the same months, with `new_mw`, `mean_mw`, and the
            11 quantiles in MW.

    Returns:
        The rows with the 11 quantiles, `new_mw`, `mean_mw`, `valid28`, the window diagnostics, and
        every feature of `e00805_common.FEATURES` (unscaled).
    """
    joined = (
        rows.select(
            *KEYS, "month_start", "block", "cap_mw", "actual", "elevation_deg", "lead_hours"
        )
        .join(served, on=KEYS, how="inner", validate="1:1")
        .join(runs, on=["time_series_id", "init_time"], how="left", validate="m:1")
    )
    if joined.height != rows.height:
        msg = f"{rows.height - joined.height} scored rows lack a stored E0 forecast"
        raise ValueError(msg)
    if joined["valid28"].null_count():
        msg = "a scored run has no window features"
        raise ValueError(msg)
    lead = joined["lead_hours"].to_numpy()
    cell = cell_of(lead_hours=lead, hour=joined["time"].dt.hour().to_numpy())
    cell_values = joined.select([f"cell_{c}" for c in range(N_CELLS)]).to_numpy()
    lead_scaled = (pl.col("lead_hours") / 24.0 - 7.0) / 7.0
    return joined.with_columns(
        lr28_cell=pl.Series(cell_values[np.arange(joined.height), cell]),
        lead=lead_scaled,
    ).with_columns(
        lead_sq=pl.col("lead") ** 2,
        lr28_x_lead=pl.col("lr28") * pl.col("lead"),
        lr7_x_lead=pl.col("lr7") * pl.col("lead"),
        d28_x_lead=pl.col("d28") * pl.col("lead"),
        q50_cap=pl.col("q50") / pl.col("cap_mw"),
        width_cap=(pl.col("q95") - pl.col("q05")) / pl.col("cap_mw"),
        sin_elevation=pl.col("elevation_deg").radians().sin(),
        month_sin=(2.0 * np.pi * pl.col("time").dt.month() / 12.0).sin(),
        month_cos=(2.0 * np.pi * pl.col("time").dt.month() / 12.0).cos(),
    )


def quantile_columns() -> list[str]:
    """Return the 11 quantile column names in order."""
    return list(common.QUANTILES)
